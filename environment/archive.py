"""只读复核 2026-12-24/25 的历史证据。从原始文件提取精简表，拒绝覆盖已入库的证据。"""
import argparse
import csv
import errno
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

from study import ROOT, MODELS, read, encode, require

WSL = Path('/qwen3_5_np8')
POWER = ROOT / 'outputs/PowerDelta192'
DIAG = POWER / 'diag'
VAR = WSL / 'work/q35-p0p4/variants'
RUNS = ['20261225_104539_088808', '20261225_104653_629372']
ART = ROOT / 'artifacts/qwen3.5-dense'


def sha(p):
    # WSL 读取 D 盘时出现过 ENOMEM。只重试只读操作，每次从头重新计算。
    for attempt, size in enumerate((1 << 20, 256 << 10, 64 << 10)):
        h = hashlib.sha256()
        try:
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(size), b''):
                    h.update(chunk)
            return h.hexdigest()
        except OSError as exc:
            if exc.errno != errno.ENOMEM or attempt == 2:
                raise OSError(exc.errno, str(exc), str(p)) from exc
            print(f'[RETRY] 归档读取内存分配失败 {p}，第 {attempt+1} 次重试', file=sys.stderr)
            time.sleep(0.2 * (attempt+1))


def variants():
    rows = []
    for family, numbers in [('make', [1, 2, 3, 4, 7, 12, 15, 16, 17]),
                            ('outer', range(20, 38)), ('standard', range(40, 46))]:
        src = VAR / (family + '.py')
        log = (VAR / 'logs' / (family + '.log')).read_text()
        for n in numbers:
            v = f'v{n}'
            plan = VAR / 'logs' / (v + '.compile')
            raw = plan.read_text()
            row = dict(name=v, script=src.name, source_sha256=sha(src),
                       plan_sha256=sha(plan), compiler='NP8 / NCC 8.2.31')
            dla = VAR / 'stage' / (v + '.dla')
            if dla.exists():
                require('COMPILE ' + v + ' ' in log and 'Target: MDLA_5_0' in raw, '计划缺失 ' + v)
                row.update(result='MDLA_5_0', steps=int(re.search(r'has (\d+) Execution Step', raw)[1]),
                           bytes=dla.stat().st_size, sha256=sha(dla))
            else:
                msg = next(line for line in log.splitlines() if 'CalledProcessError:' in line
                           and 'fixed/' + v + '.tflite' in line)
                if 'SIGSEGV' in msg:
                    row.update(result='SIGSEGV', diagnostic='NCC 进程收到信号 11')
                else:
                    detail = next(s for s in raw.splitlines() if 'MDLA: Dimensions' in s)
                    row.update(result='no plan', diagnostic=detail.split('MDLA: ')[1])
            rows.append(row)
    return rows


def probes():
    import numpy as np
    rows = []
    ref = DIAG / 'var2/trace.l0r1_1'
    data = np.fromfile(ref, '<f2')
    n = 1024 + 1024 + 18432 + 262144 + 18432
    for run in RUNS:
        folder = DIAG / run
        raw = (folder / 'probe.log').read_text()
        for r in read(folder / 'results.json'):
            v = r['name']
            require(r['sha256'] == sha(folder / (v + '.dla')) == sha(VAR / 'stage' / (v + '.dla')),
                    'DLA 与原编译产物不同 ' + v)
            m = re.search(rf'Q35_PROBE {v} median_ms=([\d.]+) p95_ms=([\d.]+)', raw)
            require(m and [float(i) for i in m.groups()] == [r['median_ms'], r['p95_ms']], '计时有误 ' + v)
            trace = folder / (v + '.trace')
            val = np.fromfile(trace, '<f2')
            require(len(val) == len(data) and val[:n].tobytes() == data[:n].tobytes(), '输入不一致 ' + v)
            for k, start, size in [('residual_cos', n, 1024), ('state_cos', n + 1024, 262144)]:
                x, y = (t[start:start + size].astype(np.float64) for t in (data, val))
                require(abs(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)) - r[k]) < 1e-10,
                        '余弦不能复现 ' + v + ' ' + k)
            rows.append(dict(run=run, **r, trace_sha256=sha(trace), reference_sha256=sha(ref)))
    require(len(rows) == 22 and len({r['name'] for r in rows}) == 21, '旧回放数量不一致')
    return rows


def project_csv(p, fields=None):
    with p.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        buf = io.StringIO()
        out = csv.DictWriter(buf, fieldnames=fields or reader.fieldnames, extrasaction='ignore',
                             lineterminator='\n')
        out.writeheader()
        out.writerows(reader)
        return buf.getvalue()


def extract_qwen():
    yield 'variants.json', encode(variants())
    yield 'probes.json', encode(probes())
    yield 'broadcast.csv', project_csv(POWER / 'results/broadcast_ablation.csv')
    for file, name in [('alignment', 'initial'), ('W4/delta_ab', 'neon'), ('W4/mixed', 'mixed'),
                       ('W4/w8_vs_w4', 'w4'), ('W4/bench_median', 'w4_bench'),
                       ('Attention/summary', 'attention'), ('CLI192/summary', 'cli'),
                       ('Fusion/threads', 'threads')]:
        yield name + '.csv', project_csv(ART / (file + '.csv'))
    # 固定历史中的每一步保留在原目录，索引仅保存分组结果。
    with (ART / 'Fusion/teacher/agreement.csv').open(encoding='utf-8-sig') as f:
        history = {}
        for r in csv.DictReader(f):
            key = r['baseline'], r['variant'], r['suite']
            history.setdefault(key, []).append(r)
    rows = []
    for (baseline, variant, suite), points in history.items():
        rows.append(dict(baseline=baseline, variant=variant, suite=suite, positions=len(points),
                         matches=sum(int(p['match']) for p in points),
                         mean_kl=sum(float(p['kl']) for p in points) / len(points),
                         min_cosine=min(float(p['cosine']) for p in points)))
    yield 'teacher.json', encode(rows)
    cols = ('case variant samples prompt decode per_step pre_calls dec_calls pre_ms pre_tps '
            'dec_ms dec_tps switch_ms pre_threads dec_threads dec_usdk_per_step_ms first_id_ms').split()
    yield 'fusion.csv', project_csv(ART / 'Fusion/summary.csv', cols)
    bad = ROOT / 'outputs/PrefillVision192'
    reason = (bad / 'artifacts/prefill/REJECTED.txt').read_text().strip()
    unsafe = (bad / 'logs/build/unsafe_state.log').read_text()
    port = (bad / 'logs/port.log').read_text()
    m = re.search(r"AssertionError: \('l0p18_128', (\d+), 2, \(16, 128, 128\), ([\d.\-e+]+), ([\d.\-e+]+)", unsafe)
    a = re.search(r'input(\d+) actual=(\d+) expected=(\d+)', port)
    share = ART / 'Fusion/experimental/shared19/logs'
    shared = {name: next(line for line in (share / ('smoke_' + name + '.log')).read_text().splitlines()
                         if 'error' in line.lower()) for name in ('main', 'runtime')}
    def tokens(tag):
        raw = (DIAG / tag / 'trace.log').read_text()
        return int(re.search(r'Generated Tokens: \{\d+, (\d+)', raw)[1])
    yield 'faults.json', encode(dict(unsafe=dict(port=int(m[1]), low=float(m[2]), high=float(m[3]), reason=reason),
                                     port=dict(zip(('port', 'actual_bytes', 'expected_bytes'), map(int, a.groups()))),
                                     shared=shared, trace=dict(v1_second=tokens('var1'), v2_second=tokens('var2'))))
    config = read(ART / 'config.json')['text_config']
    w = read(ART / 'weights.json')
    yield 'model.json', encode(dict(repo=w['repo'], revision=w['hf_mirror_revision'],
                                    **{k: config[k] for k in ('hidden_size', 'num_hidden_layers',
                                       'linear_key_head_dim', 'linear_value_head_dim', 'linear_conv_kernel_dim')},
                                    linear=config['layer_types'].count('linear_attention'),
                                    full=config['layer_types'].count('full_attention')))


def extract_lfm():
    branch = ROOT / 'branches/lfm2.5'
    conv = (branch / 'evidence/shortconv.tsv').read_text().splitlines()
    values = [dict(layer=int(a), relative_l2=float(b), cosine=float(c)) for a, b, c in
              (line.split() for line in conv if re.match(r'^\d+ ', line))]
    cfg = read(branch / 'sdk342/scripts/lfm25_eval.json')
    require([i for i, t in enumerate(cfg['layer_types']) if t == 'conv'] == [x['layer'] for x in values],
            '卷积层缺失')
    manifest = (branch / 'evidence/SHA256SUMS.txt').read_text().splitlines()
    device = ROOT / 'outputs/LFM25/device'
    files = {}
    for line in manifest:
        h, name = line.split()
        require(sha(device / name) == h, '包文件错误 ' + name)
        files[name] = (device / name).stat().st_size
    yield 'checks.json', encode(dict(layers=cfg['num_hidden_layers'], hidden=cfg['hidden_size'],
                                     conv=len(values), context=cfg['max_position_embeddings'],
                                     max_relative_l2=max(r['relative_l2'] for r in values), tests=values,
                                     package_files=len(files), prefill_bytes=files['prefill.dla'],
                                     decode_bytes=files['decode.dla']))


def audit(model, create=False):
    folder = ROOT / 'branches' / model / 'experiments/evidence'
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, body in (extract_qwen() if model == 'qwen3.5-dense' else extract_lfm()):
        p = folder / name
        if create and not p.exists():
            with p.open('x', encoding='utf-8', newline='\n') as out:
                out.write(body)
        require(p.read_text(encoding='utf-8') == body, f'历史证据有差异，请核实 {p}')
        n += 1
    print(f'[PASS] {model} 历史证据复核 {n} 张表')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--create-missing', action='store_true')
    args = parser.parse_args()
    audit(args.model, args.create_missing)
