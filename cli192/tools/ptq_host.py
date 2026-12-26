"""用 Converter 8.16 在主机执行实际送入 NCC 的 LFM 量化图。没有设备计时。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import ctypes
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

from board_np8 import check, digest


def rows(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def rotary(length):
    # 对齐 CLI 1.9.2 rotary_embedding.cpp 的 float 运算和半值远离零取整。
    lib = ctypes.CDLL('libm.so.6')
    for f, n in ((lib.powf, 2), (lib.cosf, 1), (lib.sinf, 1), (lib.roundf, 1)):
        f.argtypes = [ctypes.c_float] * n
        f.restype = ctypes.c_float
    scale = 0.000030518509447574615
    table = np.empty((length, 2, 32), dtype=np.int16)
    for d in range(32):
        div = lib.powf(1e6, d / 32)
        for pos in range(length):
            freq = pos / div
            table[pos, 0, d] = int(lib.roundf(lib.cosf(freq) / scale))
            table[pos, 1, d] = int(lib.roundf(lib.sinf(freq) / scale))
    return np.tile(table, (1, 1, 2))


class HostGraphs:
    def __init__(self, graph, build):
        from mtk_converter import TFLiteExecutor, __version__
        check(__version__ == '8.16.0', '转换器版本变化')
        self.capacity = build['cache']
        check(self.capacity == 2048, '此对照只适用于 2048c')
        self.rope = rotary(self.capacity)
        self.emb = np.memmap(build['embedding'], dtype=np.int16, mode='r').reshape(65536, 1024)
        self.models = {}
        self.past = ['past_' + k + '_' + str(i) for i in range(14) for k in ('keys', 'values')]
        for tag, t in (('prefill', 128), ('decode', 1)):
            path = graph / (tag + '.tflite')
            meta = build['graphs'][tag]
            check(meta['output_sha256'] == digest(path) and meta['method'] == 'group'
                  and meta['compact'] and meta['select'] and meta['tokens'] == t, '图来源或接口变化')
            model = TFLiteExecutor(str(path), simulate_fp16=True)
            prefix = ['input_embeds', 'mask', 'split_mask', 'cos_selector' if t == 128 else 'cos', 'sin']
            check(list(model.model_inputs) == prefix + self.past, '量化图输入名称或顺序改变')
            expected = ['winner'] + [k.replace('past_', 'curr_') for k in self.past]
            check(list(model.model_outputs) == expected, '量化图输出名称或顺序改变')
            shapes = [meta['shape'][k] for k in self.past]
            if t == 128:
                self.shapes = shapes
            check(self.shapes == shapes, '两阶段缓存布局不一致')
            self.models[t] = model

    def step(self, cache, seen, ids, t):
        n = len(ids)
        check(0 < n <= t and seen + n <= self.capacity and all(0 <= v < 64402 for v in ids),
              '分词或有效长度越界')
        x = np.zeros((1, t, 1024), dtype=np.int16)
        x[0, :n] = self.emb[ids]
        mask = np.triu(np.full((1, 1, t, t), -32768, np.int16), 1)
        mask[:, :, n:, :] = -32768
        history = np.zeros((1, 1, 1, self.capacity), np.int16)
        history[..., :self.capacity-seen] = -32768
        cos = np.zeros((1, 1, t + (2 if t == 128 else 0), 64), np.int16)
        sin = np.zeros((1, 1, t, 64), np.int16)
        cos[0, 0, :n] = self.rope[seen:seen+n, 0]
        sin[0, 0, :n] = self.rope[seen:seen+n, 1]
        if t == 128:
            cos.reshape(-1)[128*64 + n-1] = 32767
        result = self.models[t].run([x, mask, history, cos, sin, *cache])
        check(len(result) == 29 and result[0].shape == (1, 27), '选词或缓存输出缺失')
        pick = result[0].reshape(-1)
        group = int(pick[0])
        check(0 <= group < 26 and 0 <= pick[1+group] < 2477, '组内索引越界')
        # 仅追加有效位置。卷积只保留最后两帧，六层注意力的有效历史靠右放置。
        for state, delta in zip(cache, result[1:]):
            check(delta.dtype == np.int16 and delta.shape == (*state.shape[:2], t, state.shape[3]),
                  '输出缓存形状或类型变化')
            width = state.shape[2]
            keep = min(n, width)
            old = min(seen, width-keep)
            if old:
                state[:, :, -old-keep:-keep] = state[:, :, -old:].copy()
            state[:, :, -keep:] = delta[:, :, n-keep:n]
        return group * 2477 + int(pick[1+group])

    def predict(self, ids, target, limit):
        cache = [np.zeros(s, np.int16) for s in self.shapes]
        check(ids and len(ids) + limit - 1 <= self.capacity, '没有足够的上下文')
        start = time.monotonic()
        for p in range(0, len(ids), 128):
            first = self.step(cache, p, ids[p:p+128], 128)
        prefill = time.monotonic() - start
        free = [first]
        forced = [first] if target else []
        teacher = cache
        # 两条路径共享前缀，第一次需要喂入不同 token 时才分离状态。
        for j in range(1, max(limit, len(target))):
            generate = j < limit and free[-1] != 7
            compare = j < len(target)
            if not generate and not compare:
                break
            pos = len(ids) + j - 1
            if generate and compare and teacher is cache and free[-1] != target[j-1]:
                teacher = [c.copy() for c in cache]
            if compare:
                forced.append(self.step(teacher, pos, [target[j-1]], 1))
            if generate:
                free.append(forced[-1] if compare and teacher is cache else
                            self.step(cache, pos, [free[-1]], 1))
        return dict(ids=free, forced=forced, host_prefill_s=prefill, host_total_s=time.monotonic()-start)


def predict_one(question):
    return _model.predict(question['prompt'], question['target'], question['limit'])


def worker(out):
    # WSL 只加载一次解释器。fork 共享只读权重，每道题独立创建缓存。
    global _model
    config = json.loads((out/'inputs.json').read_text())
    _model = HostGraphs(Path(config['graph']), config)
    n = config.get('workers', 1)
    print('host graphs ready', n, 'workers', flush=True)
    with (ProcessPoolExecutor(n, mp_context=multiprocessing.get_context('fork'))
          if n > 1 else nullcontext()) as pool:
        for name in ('qa', 'retrieval'):
            data = config[name]
            if not data:
                continue
            with (out/(name+'.jsonl')).open('x') as log:
                # 即使各题先后完成顺序不同，档案仍以原题顺序保存。
                results = (pool.map if pool else map)(predict_one, data)
                for i, result in enumerate(results):
                    print(json.dumps(dict(index=i, **result), allow_nan=False), file=log, flush=True)
                    print(name, i+1, len(data), 'host_seconds', round(result['host_total_s'], 3),
                          'tokens', len(result['ids']), flush=True)


def score(out, short, long, probe):
    from tokenizers import Tokenizer
    from bench_stream import write_rows
    from build_context import DEFAULT_MODEL
    from ptq_longcheck import assess
    from score_ptq import free_rows, group
    from shared_np8 import dump
    tok = Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    ev, ref, wide = rows(short/'eval.jsonl'), rows(short/'eval-fp32.jsonl'), rows(long/'eval-fp32.jsonl')
    host = rows(out/'qa.jsonl')
    check(len(host) == len(ref) == len(wide) == len(ev) == 200, '问答数量变化')
    table = []
    for i, (item, target, baseline) in enumerate(zip(host, ref, wide)):
        check(i == item['index'] == target['index'] == baseline['index']
              and len(item['forced']) == len(target['ids']) and target['ids'] == baseline['ids'][:16],
              'FP32 参考或预测缺失')
        same = True
        for j, token in enumerate(item['forced']):
            check(not same or token == item['ids'][j], '相同前缀的两条预测路径不一致')
            ok = token == target['ids'][j]
            table.append(dict(index=i, step=j, fp32_id=target['ids'][j], host_id=token, top1=int(ok),
                              top5=int(token in target['top5'][j]['ids']), margin=target['top5'][j]['margin']))
            same = same and ok
    def totals(rr):
        return dict(n=len(rr), top1=sum(r['top1'] for r in rr), top5=sum(r['top5'] for r in rr))
    metrics = {}
    for name, outputs in [('fp32', wide), ('host_w4a16', host)]:
        seq = [r['ids'] for r in outputs]
        answers = free_rows(ev, wide, seq, tok, 64)
        for r in answers:
            r['host_first'] = r.pop('board_first')
        write_rows(out/(name+'-long.csv'), answers)
        metrics[name] = dict(long=group(answers))
    write_rows(out/'positions.csv', table)
    metrics['host_w4a16']['fixed'] = dict(all=totals(table), prefill=totals([r for r in table if not r['step']]),
                                         decode=totals([r for r in table if r['step']]))
    if probe:
        test, ref = rows(probe/'eval.jsonl'), rows(probe/'eval-fp32.jsonl')
        data = []
        for tag, src in [('fp32', ref), ('host_w4a16', rows(out/'retrieval.jsonl'))]:
            check(all(i == r['index'] for i, r in enumerate(src)), '长文顺序变化')
            part, metrics[tag]['retrieval'] = assess(tag, [r['ids'] for r in src], test, ref, tok)
            data.extend(part)
        write_rows(out/'retrieval.csv', data)
    dump(out/'summary.json', dict(backend='Converter 8.16.0 CPU TFLiteExecutor', metrics=metrics))
    print('HOST', metrics['host_w4a16']['fixed'], flush=True)


def run(a):
    from build_context import PY, MODEL, DEFAULT_MODEL, Experiment, setup, dump, existing, read, export_graphs
    from experiment import locations, work_lock
    pkg, build = existing(a.build, 'lfm-context')
    source, ptq = existing(build['source_run'], 'lfm-ptq')
    ref, rf = existing(a.reference, 'lfm-reference')
    long, w = existing(a.long_reference, 'lfm-reference')
    probe = existing(a.probe, 'lfm-long-probe')[0] if a.probe else None
    check(rf.get('eval_limit', 16) == 16 and w['eval_limit'] == 64 and build['cache'] == 2048,
          '需要 2048c 和两种长度的 FP32 参考')
    for file in ('eval.jsonl', 'eval.ids'):
        check(digest(ref/file) == digest(long/file) == digest(source/file), '提示或分词不一致')
    check(rf['registered_weights'] == w['registered_weights'] == ptq['registered_weights']
          and digest(DEFAULT_MODEL/'tokenizer.json') == ptq['tokenizer_sha256'], '权重或分词器版本不同')
    root = locations(MODEL, a.build)[1]
    reuse = (root/'graph').is_dir()
    with (work_lock(root) if reuse else nullcontext()), Experiment(
            MODEL, 'lfm-host-smoke' if a.smoke else 'lfm-ptq-host', [a.build], heavy=True) as job:
        job.data.update(build_run=a.build, source_run=build['source_run'], reference=a.reference,
                        long_reference=a.long_reference, long_probe=a.probe, cache=2048,
                        argv=sys.argv, backend='CPU TFLiteExecutor', simulate_fp16=True, workers=a.workers,
                        reused_graphs=reuse)
        env = setup(job)
        graph = root/'graph' if reuse else export_graphs(job, env, source/'quant', build['cache'])
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        batch = [dict(prompt=r['ids'], target=g['ids'], limit=64)
                 for r, g in zip(rows(ref/'eval.jsonl'), rows(ref/'eval-fp32.jsonl'))]
        extra = [dict(prompt=r['ids'], target=[], limit=16) for r in rows(probe/'eval.jsonl')] if probe else []
        check(len(batch) == 200 and (not probe or len(extra) == 24), '输入不完整')
        if a.smoke:
            batch, extra = [dict(prompt=r['prompt'],target=r['target'][:3],limit=3)
                            for r in batch[:max(2,a.workers)]], []
        info = read(pkg/'build.json')
        info.update(graph=str(graph), embedding=str(pkg/'device/embedding_int16.bin'),
                    qa=batch, retrieval=extra, workers=a.workers)
        dump(job.out/'inputs.json', info)
        job.command('host', [PY, '-Bu', Path(__file__).resolve(), '--worker', job.out], env, in_work=True)
        if not a.smoke:
            score(job.out, ref, long, probe)
        print('HOST_RUN', job.run, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('build')
        parser.add_argument('reference')
        parser.add_argument('long_reference')
        parser.add_argument('--probe')
        parser.add_argument('--workers', type=int, default=1, help='WSL 内共享只读模型的进程数')
        parser.add_argument('--smoke', action='store_true')
        opts = parser.parse_args()
        check(opts.workers > 0, '至少需要一个执行进程')
        run(opts)
