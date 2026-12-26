"""从板测原始日志复核 8.16 和同条件 8.13 的速度、生成 ID 与分叉，只读且不连接设备。"""
import argparse
import re
from statistics import median
import sys

from archive import sha
from study import ROOT, MODELS, read, require


def ids(raw):
    require('PowerHAL Free' in raw and 'NeuroPilot API error' not in raw and 'ERROR ' not in raw, 'CLI 日志异常')
    return [list(map(int, s.split(','))) for s in re.findall(r'Generated Tokens: \{([^}]+)\}', raw)]


def lfm_rows(raw):
    generated = ids(raw)
    parts = re.split(r'=+ Processing the \d+-th input\. =+', raw.split('[Average Performance')[0])[1:]
    require(len(parts) == len(generated) == 6, 'LFM 测速轮数变化')
    init = float(re.search(r'Done model init.*?taken: ([\d.e+-]+)s', raw)[1]) * 1000
    for i, (part, sequence) in enumerate(zip(parts, generated)):
        prompt = int(re.search(r'Num prompt tokens: (\d+)', part)[1])
        pm = float(re.search(r'Done analyzing prompt in ([\d.e+-]+)s', part)[1]) * 1000
        rate = float(re.search(r'Generative Mode: ([\d.e+-]+) tok/s', part)[1])
        to_decode, to_prompt = [float(x)*1000 for x in re.findall(r'Done model hot swapping.*?taken: ([\d.e+-]+)s', part)]
        yield dict(warmup=i == 0, prompt=prompt, generated=sequence, init_ms=init, decode=len(sequence)-1,
                   prefill_ms=pm, prefill_tps=prompt*1000/pm, decode_tps=rate, decode_ms_est=(len(sequence)-1)*1000/rate,
                   switch_ms=to_decode, switch_back_ms=to_prompt)


def verify(rows, expected, label):
    require(len(rows) == 6 and [r['warmup'] for r in rows] == [True] + [False]*5, '预热与正式轮数错误 ' + label)
    seq = rows[0]['generated']
    require(len(seq) == 33 and all(r['prompt'] == 128 and r['decode'] == 32 and r['generated'] == seq for r in rows),
            '输入长度或生成序列异常 ' + label)
    for key, value in expected.items():
        require(round(median(r[key] for r in rows[1:]), 6) == value, f'{label} {key} 中位数错误')
    return seq


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), None)


def replay(model):
    evidence = read(ROOT / 'branches' / model / 'experiments/evidence/converter816.json')
    run = ROOT / evidence['evidence']
    require(run.name == evidence['run'] and read(run / 'summary.json')['complete'], '运行编号不符或未完整退出')
    qwen = model == 'qwen3.5-dense'
    prefix = 'q816' if qwen else 'l816'
    files = {name: digest for digest, name in (s.split() for s in (run / (prefix + '.sha256')).read_text().splitlines())}
    require(files['main'] == evidence['main'] and files['libmtk_llm.so'] == evidence['runtime_sha256'] and
            all(files[tag] == m['sha256'] for tag, m in evidence['graphs'].items()), '实测清单和发布版本不一致')
    if qwen:
        sys.path.insert(0, str(ROOT / 'branches' / model / 'vision/src'))
        from metrics import parse
        for mode, field in [('off', 'text'), ('on', 'vision')]:
            outputs = []
            for tag, key in [('q813_', 'old_' + field), ('q816_', field)]:
                name = tag + mode
                rows = parse((run / (name + '_32.log')).read_text(), name, mode, 1, 1, 1, 1)
                outputs.append(verify(rows, evidence[key], name))
            require(outputs[0] == outputs[1], 'Qwen 两版生成 ID 不同 ' + mode)
        for tag in ('q813', 'q816'):
            seq = ids((run / (tag + '_class.log')).read_text())
            require([s[0] for s in seq] == [17907, 8716, 17907] and seq[0] == seq[2], '图像判别或重入失败')
        dumps = [f'{case}.logits.{i}' for case in ('audit', 'image') for i in range(9)] + ['image.vis']
        for name in dumps:
            old, new = [run / (tag + name) for tag in ('q813_', 'q816_')]
            require(old.stat().st_size == (262144 if name.endswith('.vis') else 496640) and sha(old) == sha(new),
                    '两版输出内容不同 ' + name)
        print('[PASS] Qwen 8.13/8.16 原始日志复算，文本与图文各 6 轮，18 份 logits 和视觉特征相同')
    else:
        generated, cases = [], []
        for name, field in [('lfresh', 'old_text'), ('l816', 'text')]:
            generated.append(verify(list(lfm_rows((run / (name + '_32.log')).read_text())), evidence[field], name))
            cases.append(ids((run / (name + '_confirm0.log')).read_text()))
        require(first(*generated) == evidence['benchmark_first_difference'], 'LFM 长文分叉位置变化')
        require(all(len(v) == evidence['cases_total'] for v in cases) and
                [x == y for x, y in zip(*cases)] == [True, True, False, True, True], 'LFM 五题对照变化')
        n = first(cases[0][2], cases[1][2])
        require(n == evidence['math_first_difference'] and [v[2][n-1] for v in cases] == evidence['math_at_difference'],
                'LFM 算术题分叉变化')
        print('[PASS] LFM 8.13/8.16 原始日志复算，各 6 轮，五题 4/5 序列相同，已复现归档的两处分叉')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    replay(p.parse_args().model)
