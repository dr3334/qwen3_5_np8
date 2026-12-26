"""CLI 1.9.2 实测指定窗口和校准来源。首个 ID 属于 Prefill，Decode 按实际步数计。"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from bench_stream import Board, write_rows
from bench_shared import win
from report_shared import ids
from shared_np8 import ROOT, SUMS, STORY, check, digest, dump
from stream_job import Experiment, MODEL, STREAM, existing, inventory, read


def package(name):
    if name in ('stream','short'):
        p=(STREAM if name=='stream' else ROOT/'outputs/LFM816-512')/'device'
        meta=dict(inventory(MODEL,name),cache=1024 if name=='stream' else 512,source='original')
    else:
        root,src=existing(name,'lfm-context')
        p=root/'device'
        meta=read(root/'build.json')
        check(meta['run']==name and src['package_sha256']==meta['manifest_sha256'],'构建不匹配')
    check(digest(p/SUMS)==meta['manifest_sha256'] and
          all(digest(p/n)==h for n,h in meta['files'].items()),'设备包发生变化')
    return p,meta


def install(board,p,meta):
    board.adb('push',*[win(p)+chr(92)+n for n in [*meta['files'],SUMS]],board.remote+'/')
    out=board.shell(f'cd {board.remote} && chmod u+x main && sha256sum {SUMS} && sha256sum -c {SUMS}',
                    log='verify.log')
    check(out.split()[0]==meta['manifest_sha256'] and out.count(': OK')==len(meta['files']),'板端文件不符')
    board.shell('cat /proc/meminfo | head; df -k /data/local/tmp; dumpsys battery | grep temperature',
                log='status.log')


def parse(log,name,lengths,budget,c):
    handles=re.findall(r'LFM_HAL handle=(\d+) ms=30000',log)
    released=re.findall(r'LFM_RELEASE handle=(\d+) ok=[01]',log)
    check(len(handles)>0 and handles==released and log.count('PowerHAL Enable')==log.count('PowerHAL Free')==len(handles)
          and len(handles)==log.count('LFM_WINDOW renew=1') and
          not any(x in log for x in ('NeuroPilot API error','ERROR ','FATAL ')),name+' 运行异常')
    init_times=re.findall(r'Done model init\. \(Time taken: ([\d.]+)s',log)
    check(len(init_times)==1,name+' 初始化时间缺失或重复')
    init=float(init_times[0])*1000
    parts=re.split(r'=+ Processing the \d+-th input\. =+',log)[1:]
    check(len(parts)==len(lengths),name+' 请求数错误')
    rows=[]
    for i,(p,length) in enumerate(zip(parts,lengths)):
        def get(pattern):
            found=re.findall(pattern,p)
            check(len(found)==1,f'{name}/{i} 计时缺失或重复 {pattern}')
            return found[0]
        n=int(get(r'Num prompt tokens: (\d+)'))
        pf=float(get(r'Done analyzing prompt in ([\d.]+)s'))*1000
        st,ms,step=map(float,get(r'LFM_DECODE steps=(\d+) total_ms=([\d.]+) first_ms=([\d.]+)'))
        ready,out=map(int,get(r'LFM_FIRST id_us=(\d+) print_us=(\d+)'))
        switch=float(get(r'LFM_SWITCH target=1 total_ms=([\d.]+)'))
        seq,=ids(p)
        check(n==length and st==len(seq)-1 and st<=min(budget,c-n) and
              (st==min(budget,c-n) or seq[-1]==7) and all(0<=t<64402 for t in seq),
              f'{name}/{i} 长度或停止异常 {n}/{length} {int(st)} {len(seq)} {seq[-2:]}')
        check(all(math.isfinite(x) for x in (pf,ms,step,init,switch)) and init>0 and switch>=0 and
              pf>0 and 0<ready<=out and (ms>=step>0 if st else ms==step==0),'计时错误')
        rows.append(dict(run=name,index=i,init_ms=init,prompt_tokens=n,prefill_ms=pf,prefill_tps=n*1000/pf,
                         first_id_ms=ready/1000,first_output_ms=out/1000,switch_ms=switch,first_step_ms=step,
                         decode_steps=int(st),decode_ms=ms,decode_tps=st*1000/ms if ms else None,
                         first_id=seq[0],last_id=seq[-1],power_windows=len(handles)))
    return rows


def summarize(rows):
    formal=[x for x in rows if x['run'].startswith('timed-')]
    if not formal:
        return {}
    steps=sum(x['decode_steps'] for x in formal)
    millis=sum(x['decode_ms'] for x in formal)
    tokens=sum(x['prompt_tokens'] for x in formal)
    return dict(rounds=len(formal),tokens=tokens,steps=steps,
                prefill_tps=tokens*1000/sum(x['prefill_ms'] for x in formal),
                decode_tps=steps*1000/millis if millis else None,
                **{k:statistics.mean(x[k] for x in formal) for k in formal[0] if k.endswith('_ms')})


def replay(root,meta):
    rows=[]
    for name,spec in meta['tests'].items():
        check(re.fullmatch(r'(warm|timed-\d+|cases|boundary|evaluation|near|full)',name),'未知测试名')
        raw=(root/(name+'.log')).read_text(errors='replace')
        rows.extend(parse(raw,name,spec['lengths'],spec['budget'],meta['cache']))
    if meta['full']:
        check(f"expected 1..{meta['cache']} input tokens" in (root/'overflow.log').read_text(errors='replace'),
              '未正确拒绝超窗')
    return rows,dict(summary=summarize(rows),cache=meta['cache'],tests=len(rows),full=meta['full'],
                     lengths=[r for r in rows if r['run'] in ('boundary','full','near')])


def run(a):
    pkg,meta=package(a.build)
    c=meta['cache']
    check(a.rounds>0 and a.steps>=0 and (not a.prompts or a.prompts.is_file()),'轮数、步数或输入错误')
    with Experiment(MODEL,'lfm-board-context',[a.build]) as job:
        root=job.out
        job.data.update(argv=sys.argv,cache=c,build_run=a.build,source_run=meta['source'],
                        package_sha256=digest(pkg/SUMS),full=a.full,tests={},rounds=a.rounds)
        job.acquire_board()
        with Board(job,a.serial) as b:
            job.save()
            install(b,pkg,meta)
            def test(name,path,budget=31):
                lengths=[len(s.split()) for s in path.read_text().splitlines()]
                check(all(0<n<=c for n in lengths),'提示越界')
                if path.parent!=pkg:
                    b.push(path,path.name)
                job.data['tests'][name]=dict(lengths=lengths,budget=budget,file=path.name,sha256=digest(path))
                job.save()
                # 成品包中的流式入口已命名为 main，沿用 Board 的 ./main 直接启动逻辑。
                text=b.infer('fast',name,f'-i {path.name} --one-prompt-per-line --read-tokens -m {budget}',
                             timeout=max(300,sum(lengths)//8))
                data=parse(text,name,lengths,budget,c)
                print(name,len(data),data[0],flush=True)
                return ids(text)
            def story(name,lengths):
                base=STORY.read_text().split()
                target=root/(name+'.ids')
                target.write_text(''.join(' '.join((base*((n+127)//128))[:n])+'\n' for n in lengths))
                return target
            if not a.eval_only:
                warm=test('warm',pkg/'story128.ids',128)
                for i in range(1,a.rounds+1):
                    check(test(f'timed-{i:02}',pkg/'story128.ids',128)==warm,'同一请求不稳定')
                test('cases',pkg/'cases.txt')
                test('boundary',story('boundary',[1,127,128,129,255,256,257]),3)
            if a.prompts:
                check(a.prompts.is_file(),'缺少评估输入')
                path=root/'evaluation.ids'
                path.write_bytes(a.prompts.read_bytes())
                test('evaluation',path,a.steps)
            if a.full:
                test('near',story('near',[c-1]),2)
                test('full',story('full',[c]),1)
                excess=story('overflow',[c+1])
                b.push(excess,excess.name)
                b.infer('fast','overflow',f'-i {excess.name} --read-tokens -m 1',code=2)
        rows,summary=replay(root,job.data)
        write_rows(root/'samples.csv',rows)
        dump(root/'summary.json',summary)
        job.checkpoint('analyzed',requests=len(rows))
        print('PASS',job.run,summary['summary'],flush=True)
    return job.run


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--prompts',type=Path)
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.replay:
        root,meta=existing(a.build,'lfm-board-context')
        rows,summary=replay(root,meta)
        check(summary==read(root/'summary.json') and meta['device_cleaned'],'复算失败')
        print('PASS',summary['summary'])
    else:
        check(not a.eval_only or a.prompts,'缺少评估输入')
        run(a)
