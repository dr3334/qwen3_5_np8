"""LFM CLI 1.9.2 每轮实测与离线回放共用，计时和提交次数均按原始记录核算。"""
import math
import re
import statistics

from shared_np8 import check

COMMON = {'pick', 'runtime', 'append', 'compute', 'maskrope', 'offset', 'embed'}
PROFILE = {'opt', 'debug', 'audit', 'neon', 'gprof'}


def detail(log, tag, row, *, legacy=False):
    """输入为一次 128t + 128 步请求。仅最早的诊断批次尚未埋点 LFM_CALLS。"""
    steps = row['decode_steps']
    label = row['run']
    check(steps == 128, label + ' 实际 Decode 步数不完整')

    def one(key, pattern, required):
        lines = [s for s in log.splitlines() if s.startswith(key)]
        check(len(lines) == int(required), f'{label} {key} 缺失、重复或意外出现')
        if required:
            hit = re.fullmatch(key + ' ' + pattern, lines[0])
            check(hit, f'{label} {key} 格式错误')
            return hit.groups()

    clock = tag in ('group', 'gprof')
    first = one('LFM_FIRST', r'id_us=(\d+) print_us=(\d+)', clock)
    times = one('LFM_DECODE', r'steps=(\d+) total_ms=(\d+(?:\.\d+)?) first_ms=(\d+(?:\.\d+)?)', clock)
    if clock:
        n, elapsed, first_step = map(float, times)
        ready, printed = map(int, first)
        check(0 < ready <= printed and n == steps and 0 < first_step <= elapsed and
              abs(elapsed - row['decode_ms_est']) < .01, label + ' 首 ID 或解码计时错误')
        row.update(first_id_ms=ready/1000, first_output_ms=printed/1000,
                   decode_total_ms=elapsed, first_step_ms=first_step)
    profile = tag in PROFILE
    calls = one('LFM_CALLS', r'prefill=(\d+) decode=(\d+) bind128=(\d+) bind1=(\d+)',
                profile and not legacy)
    if calls:
        n = 12 if tag == 'gprof' else 28
        check(tuple(map(int, calls)) == (1, steps, n, n*steps), label + ' 计算或绑定次数错误')
        row.update(prefill_calls=1, decode_calls=steps, bind_per_step=n)
    required = (COMMON | {'conv_append'} if tag == 'gprof' else COMMON) if profile else set()
    seen = set()
    for line in log.splitlines():
        if not line.startswith('LFM_PERF'):
            continue
        hit = re.fullmatch(r'LFM_PERF (\w+) (\d+) (\d+)', line)
        check(hit, label + ' 计时行格式错误 ' + line)
        field, count, ns = hit.groups()
        check(field in required and field not in seen, f'{label} 意外或重复计时 {field}')
        check(int(count) == steps and int(ns) > 0, f'{label} 计时次数或时长异常 {field}')
        row[field + '_us'] = int(ns)/steps/1000
        seen.add(field)
    check(seen == required, label + ' 缺少计时 ' + ', '.join(sorted(required - seen)))
    return row


def aggregate(rows, rounds):
    formal = [r for r in rows if not r['warm']]
    check(len(formal) == rounds > 0 and all(r['decode_steps'] == 128 for r in formal), '轮数或步数异常')
    keys = {k for k in formal[0] if k.endswith(('_ms', '_us', '_ms_est'))}
    check(all({k for k in r if k.endswith(('_ms', '_us', '_ms_est'))} == keys for r in formal),
          '轮次间计时集合不同')
    check(all(math.isfinite(r[k]) and r[k] >= 0 for r in formal for k in keys), '计时非有限或为负')
    means = {k: statistics.mean(r[k] for r in formal) for k in formal[0] if k in keys}
    return dict(prefill_tps=128000/means['prefill_ms'], decode_tps=128000/means['decode_ms_est'],
                steps=128*rounds, min_tps=min(r['decode_tps'] for r in formal),
                max_tps=max(r['decode_tps'] for r in formal), **means)
