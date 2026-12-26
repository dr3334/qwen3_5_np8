"""用板测的同一份输入计时 WSL CPU FP32。与板卡分别报告，不推算同平台加速比。"""
import argparse
import csv
import math
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from bench_context import package, summarize
from bench_stream import write_rows
from build_context import DEFAULT_MODEL, Experiment, MODEL, check, digest, dump, existing, read


def measure(folder, rounds):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    prompt = list(map(int, (folder/'story128.ids').read_text().split()))
    check(len(prompt) == 128 and all(0 <= x < 64402 for x in prompt), '输入不是 128 个有效 token')
    start = perf_counter_ns()
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL, local_files_only=True, dtype=torch.float32, attn_implementation='eager').eval()
    load_ms = (perf_counter_ns() - start) / 1e6
    cpu = next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
               if s.startswith('model name'))
    dump(folder/'env.json', dict(cpu=cpu, threads=torch.get_num_threads(), torch=torch.__version__,
                                 transformers=transformers.__version__, load_ms=load_ms, dtype='float32'))
    rows = []
    with torch.inference_mode(), (folder/'tokens.jsonl').open('x') as out:
        for i in range(rounds + 1):
            # 每轮重新建立缓存。读入产生首个预测，后续 128 步逐次追加一个真实 token。
            x = torch.tensor([prompt])
            start = perf_counter_ns()
            y = model(input_ids=x, use_cache=True, logits_to_keep=1)
            ready = perf_counter_ns()
            seq = [y.logits[0, -1, :64402].argmax().item()]
            first = perf_counter_ns()
            first_step = None
            for _ in range(128):
                if seq[-1] == 7:
                    break
                y = model(input_ids=torch.tensor([[seq[-1]]]), past_key_values=y.past_key_values,
                          use_cache=True, logits_to_keep=1)
                seq.append(y.logits[0, -1, :64402].argmax().item())
                if first_step is None:
                    first_step = (perf_counter_ns() - first) / 1e6
            end = perf_counter_ns()
            check(len(seq) > 1, '首词已结束，无法测量生成速度')
            name = f'timed-{i:02}' if i else 'warm'
            if not i:
                reference = seq
            check(seq == reference, '同一输入多轮输出不同')
            print(json.dumps(dict(run=name, ids=seq)), file=out, flush=True)
            pf, dec = (ready-start)/1e6, (end-first)/1e6
            rows.append(dict(run=name, prompt_tokens=len(prompt), prefill_ms=pf,
                             prefill_tps=len(prompt)*1000/pf, first_id_ms=(first-start)/1e6,
                             first_step_ms=first_step, decode_steps=len(seq)-1, decode_ms=dec,
                             decode_tps=(len(seq)-1)*1000/dec))
            print(name, rows[-1], flush=True)
            del y
    write_rows(folder/'samples.csv', rows)
    dump(folder/'summary.json', summarize(rows))


def replay(folder,meta,build):
    """只从已归档的逐轮毫秒数和输出 ID 重算。首个 ID 属于读入，预热不计入均值。"""
    env=read(folder/'env.json')
    prompt=list(map(int,(folder/'story128.ids').read_text().split()))
    check(meta['kind']=='lfm-fp32-timing' and meta['backend']=='WSL CPU' and meta['precision']=='FP32'
          and env['dtype']=='float32' and env['threads']>0 and math.isfinite(env['load_ms']) and env['load_ms']>0
          and meta['build_run']==build['run'] and meta['registered_weights']==build['registered_weights']
          and meta['input_sha256']==digest(folder/'story128.ids')==build['artifacts']['device/story128.ids']
          and len(prompt)==128 and all(0<=x<64402 for x in prompt),'FP32 硬件、构建、权重或输入不符')
    outputs=[json.loads(s) for s in (folder/'tokens.jsonl').read_text().splitlines()]
    with (folder/'samples.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    names=['warm']+[f'timed-{i:02}' for i in range(1,meta['rounds']+1)]
    check(meta['rounds']>0 and [r['run'] for r in rows]==[s['run'] for s in outputs]==names,
          'FP32 预热、轮数或顺序不符')
    for r,out in zip(rows,outputs):
        for k in ('prompt_tokens','decode_steps'):
            r[k]=int(r[k])
        for k in ('prefill_ms','prefill_tps','decode_ms','decode_tps','first_id_ms','first_step_ms'):
            r[k]=float(r[k])
            check(math.isfinite(r[k]) and r[k]>0,'FP32 计时无效 '+k)
        seq=out['ids']
        check(seq==outputs[0]['ids'] and all(type(t) is int and 0<=t<64402 for t in seq)
              and r['prompt_tokens']==len(prompt) and 0<r['decode_steps']==len(seq)-1<=128
              and 7 not in seq[:-1] and (len(seq)==129 or seq[-1]==7),'FP32 生成长度、结束符或逐轮序列不符')
        check(r['prefill_ms']<=r['first_id_ms'] and r['first_step_ms']<=r['decode_ms']
              and all(math.isclose(r[k+'_tps'],1000*r[n]/r[k+'_ms'],rel_tol=1e-10)
                      for k,n in [('prefill','prompt_tokens'),('decode','decode_steps')]),
              'FP32 分段时长或吞吐不符')
    timing=summarize(rows)
    check(timing==read(folder/'summary.json'),'FP32 重算结果与原记录不同')
    return dict(timing=timing,environment=env,run=folder.name),rows


def run(a):
    pkg, build = package(a.build)
    _, source = existing(a.build, 'lfm-context')
    check(a.rounds > 0 and build['cache'] == 2048, '需要 2048c 构建和正轮数')
    with Experiment(MODEL, 'lfm-fp32-timing', ['fp32'], heavy=True) as job:
        weights = job.data['registered_weights']
        check(weights == source['registered_weights'] and
              digest(DEFAULT_MODEL/'model.safetensors') == weights['models/LFM2.5-230M/model.safetensors'],
              'FP32 权重不匹配')
        job.data.update(precision='FP32', backend='WSL CPU', build_run=a.build, argv=sys.argv,
                        rounds=a.rounds, input_sha256=build['files']['story128.ids'])
        (job.out/'story128.ids').write_bytes((pkg/'story128.ids').read_bytes())
        job.command('fp32', [sys.executable, '-Bu', Path(__file__).resolve(), a.build, '--worker', job.out,
                            '--rounds', str(a.rounds)], dict(OMP_NUM_THREADS='5', MKL_NUM_THREADS='5',
                            HF_HUB_OFFLINE='1', OPENBLAS_NUM_THREADS='1'), in_work=True)
        stats = read(job.out/'summary.json')
        check(stats['rounds'] == a.rounds and stats['tokens'] == 128*a.rounds, '计时记录不全')
        print('FP32 CPU', stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',nargs='?')
    p.add_argument('--replay',metavar='RUN',help='从归档复算，不加载浮点模型')
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--worker', type=Path)
    args = p.parse_args()
    if args.replay:
        if args.build or args.worker:
            p.error('--replay 不能与构建编号或 --worker 同用')
        root,meta=existing(args.replay,'lfm-fp32-timing')
        _,build=existing(meta['build_run'],'lfm-context')
        print(json.dumps(replay(root,meta,build)[0],ensure_ascii=False,indent=2))
    elif not args.build:
        p.error('缺少构建编号')
    elif args.worker:
        measure(args.worker, args.rounds)
    else:
        run(args)
