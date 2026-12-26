"""读取 NP8 历史编译证据、发布清单和 CLI 原始回归。没有编译或部署副作用。"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from archive import sha, audit
from study import ROOT, encode, read, require

U = Path('/qwen3_5_np8')
Q = ROOT / 'branches/qwen3.5-dense'
L = ROOT / 'branches/lfm2.5'
BASE = ROOT / 'outputs/PrefillRecheck192'
TAG = {'prefill': 'l0p18_128', 'decode': 'l0r18_1'}
REJECTED = 'e3153950810c1e8837a048a389c1c83484b79027b6f6fc039f9baba86be33906'


def graph(name):
    tag = TAG[name]
    stem = BASE / 'logs/build' / tag
    meta = read(stem.with_suffix('.json'))
    prefill = name == 'prefill'
    plan = stem.with_suffix('.compile') if prefill else U / 'work/q35-p0p4/outer_tile/logs/l0r18_1.compile'
    raw = plan.read_text()
    steps = [int(x) for x in re.findall(r'has (\d+) Execution Step\(s\)', raw)]
    targets = sorted(set(re.findall(r'Target:\s*(\w+)', raw)))
    require(steps == [1] and targets == ['MDLA_5_0'], '执行计划出现预期之外的步骤或 Target ' + tag)
    require(meta['w4'] == 124 and meta['tag'] == tag and all(meta[x] > 0 for x in ('si', 'so')), '图元数据错误 ' + tag)
    ins, outs = meta['inputs'], meta['outputs']
    require((len(ins), len(outs)) == (55 if prefill else 53, 53), '图端口计数错误 ' + tag)
    require(meta['sha256'] != REJECTED, '发现禁用旧工件')
    if prefill:
        require(meta['solver'] == 'block_triangular' and ins[53]['dims'] == [1, 128, 1], 'Prefill 求解器或掩码错误')
    else:
        require(meta['kernel'] == 'tile' and meta['count'] == 18, 'Decode 递归布局错误')
    bundle = BASE / 'artifacts' / ('prefill' if prefill else 'recurrent/tile/d1')
    fixed = U / ('work/q35-recheck-1225-1328' if prefill else 'work/q35-p0p4/outer_tile') / 'fixed'
    return dict(stage=name, tag=tag, w4=meta['w4'], inputs=ins, outputs=outs, steps=steps[0], target=targets[0],
                solver=meta['solver'] if prefill else meta['kernel'], op_counts=dict(Counter(meta['ops'])),
                si=meta['si'], so=meta['so'], bytes=meta['bytes'], compile_seconds=meta['seconds'],
                dla_sha256=meta['sha256'], tflite_sha256=meta['tflite_sha256'],
                plan_sha256=sha(plan), bundle=bundle, fixed=fixed)


def verify_qwen():
    p, d = graph('prefill'), graph('decode')
    require(p['si'] == d['si'] and p['so'] == d['so'], '128t/1t 语言图尺度不匹配')
    require(p['inputs'][18:53] == d['inputs'][18:53] and p['outputs'][13:31] == d['outputs'][13:31]
            and p['outputs'][49:] == d['outputs'][49:], '跨形状状态、卷积历史和词表不匹配')
    for x, t in ((p, 128), (d, 1)):
        ins, outs = x['inputs'], x['outputs']
        require(all(r['dims'] == [16, 128, 128] and r['type'] == 2 for r in ins[18:36] + outs[13:31]),
                '18 层 FP16 递归状态不匹配')
        require(all(r['dims'] == [1, 3, 6144] and r['type'] == 6 for r in ins[2:3] + ins[36:53])
                and all(r['dims'] == [1, t, 8224] for r in outs[31:49]), '卷积历史不匹配')
        require(all(r['dims'] == [2, 1024-t, 256] for r in ins[3:5] + ins[8:18])
                and all(r['dims'] == [2, t, 256] for r in outs[1:13]), '6 层 K/V 长度不匹配')
        require(sum(r['dims'][-1] for r in outs[49:]) == 248320, '词表分片错误')
    require(all(r['type'] in (2, 6) for x in (p, d) for r in x['inputs'] + x['outputs']), '端口类型')
    for x in (p, d):
        name, package = x['tag'], x['bundle']
        dla = package / (name + '.dla')
        require(dla.stat().st_size == x['bytes'] and sha(dla) == x['dla_sha256'], 'DLA 指纹错误 ' + name)
        require(sha(x['fixed'] / (name + '.tflite')) == x['tflite_sha256'], 'TFLite 指纹错误 ' + name)
        manifest = read(package / ('block.json' if x is p else 'changes.json'))
        if x is not p:
            manifest = manifest['sha256']
        for file, stamp in manifest.items():
            require(len(Path(file).parts) == 1 and sha(package / file) == stamp, '增量包文件错误 ' + file)
    rows = [line.split() for line in (p['bundle'] / 'graphs').read_text().splitlines()]
    require([r[0] for r in rows] == [p['tag'], d['tag']], '1+1 运行时图清单错误')
    for r, x in zip(rows, (p, d)):
        expected_sizes = [math.prod(y['dims']) * 2 for y in x['inputs'] + x['outputs']]
        if x is p:
            expected_sizes[53] = 1024
        require(list(map(int, r[7:9])) == [len(x['inputs']), len(x['outputs'])]
                and list(map(float, r[4:6])) == [x['si'], x['so']]
                and list(map(int, r[9:])) == expected_sizes, '运行时实际端口布局有误 ' + x['tag'])
    require(REJECTED in (Q / 'vision/src/bench_delta.py').read_text(encoding='utf-8')
            and (ROOT / 'outputs/PrefillVision192/artifacts/prefill/REJECTED.txt').is_file(), '旧溢出工件隔离检查')
    print('[PASS] 两张历史 NP8 图、执行目标、量化尺度、端口和 SHA-256')
    audit('qwen3.5-dense')


def replay_lfm():
    stamp = read(L / 'cli192/evidence/titan1.json')
    base = ROOT / 'outputs/LFM25'
    raw = base / 'runs' / stamp['run']
    path = raw / 'cases.log'
    require(sha(path) == stamp['log'] and read(raw / 'result.json') == stamp, 'LFM 回归日志或版本与归档不同')
    sources = {'main': 'main', 'library': 'libmtk_llm.so', 'package': 'SHA256SUMS.txt'}
    for field, file in sources.items():
        require(sha(base / 'device' / file) == stamp[field], 'LFM 回归运行包不同 ' + file)
    log = path.read_text(encoding='utf-8')
    require('NeuroPilot API error' not in log and 'PowerHAL Free' in log, '运行没有完整结束')
    chunks = re.split(r'=+ Processing the (\d+)-th input\. =+', log)[1:]
    require(len(chunks) == 10, '预期五个回归输入')
    previous = read(ROOT / 'artifacts/lfm2.5/results.json')['NP8']['cases']
    for i, row in enumerate(stamp['rows']):
        n, body = chunks[2*i:2*i+2]
        ids = [int(k) for k in re.search(r'Generated Tokens: \{([^}]+)\}', body)[1].split(',')]
        tokens = int(re.search(r'Num prompt tokens: (\d+)', body)[1])
        answer = body.split('[Full Response]')[-1].split('Generated Tokens:')[0].strip()
        require(int(n) == i and row == {'index': i+1, 'prompt': tokens, 'generated': ids, 'output': answer}
                and ids == previous[i]['generated_ids'], 'LFM 逐 ID 回归发生变化')
    print('[PASS] LFM2.5 五组 CLI 1.9.2 逐 ID 复算，保留原有错答，非新板测')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['graph', 'verify-qwen', 'verify-lfm', 'replay-lfm'])
    p.add_argument('tag', nargs='?', choices=TAG)
    p.add_argument('--json', action='store_true')
    p.add_argument('--ports', action='store_true', help='包含详细形状。默认只返回计数和主要算子')
    a = p.parse_args()
    if a.action == 'verify-qwen':
        verify_qwen()
    elif a.action == 'verify-lfm':
        audit('lfm2.5')
    elif a.action == 'replay-lfm':
        replay_lfm()
    else:
        require(a.tag, '图名称参数为 prefill 或 decode')
        x = graph(a.tag)
        n, m = len(x['inputs']), len(x['outputs'])
        x.update(input_ports=n, output_ports=m, matmul=x['op_counts'].get('MatMul', 0))
        if not a.ports:
            for k in ('inputs', 'outputs', 'op_counts'):
                del x[k]
        for k in ('bundle', 'fixed'):
            x[k] = str(x[k])
        if a.json or a.ports:
            print(encode(x), end='')
        else:
            print(f"{x['tag']} / {x['solver']} / W4 投影 {x['w4']} / {n} 入 {m} 出 / "
                  f"MatMul {x['matmul']} / {x['target']} {x['steps']} 步")
            print(f"历史 NCC {x['compile_seconds']:.3f} s / DLA {x['bytes']:,} B / SHA-256 {x['dla_sha256']}")


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f'ERROR {e}')
