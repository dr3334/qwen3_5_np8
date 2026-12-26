"""离线复算 128t/1t 交替实测。历史与新包分别统计，首个 ID 归入 Prefill。"""
import argparse
import csv
import hashlib
import json
import re
import statistics as stats

from shared_np8 import EVIDENCE, STORY, LOCK, check, digest, dump


def ids(log):
    return [list(map(int, s.split(','))) for s in re.findall(r'Generated Tokens: \{([^}]+)\}', log)]


def parse(path, wall, *, stream=False):
    log = path.read_text(errors='replace')
    check(log.count('PowerHAL Enable') == log.count('PowerHAL Free') == 1 and
          not any(err in log for err in ('NeuroPilot API error', 'ERROR ', 'FATAL ')), 'CLI 错误 ' + path.name)
    seq = ids(log)
    check(len(seq) == 1 and re.findall(r'Num prompt tokens: (\d+)', log) == ['128']
          and 'Response [Max Length = 128]' in log, path.name)
    seq = seq[0]
    n = len(seq) - 1
    check(0 < n <= 128 and (n == 128 or seq[-1] == 7), 'Decode 长度异常')
    init = float(re.search(r'Done model init\. \(Time taken: ([\d.]+)s', log)[1])
    pf = float(re.search(r'Done analyzing prompt in ([\d.]+)s', log)[1])
    swaps = [1000 * float(x) for x in re.findall(r'Done model hot swapping\. \(Time taken: ([\d.]+)s', log)]
    if stream:
        times = re.findall(r'(?m)^LFM_SWITCH target=1 total_ms=([\d.]+)$', log)
        check(len(times)==1 and not swaps, '单请求流式切换记录错误')
        go, back = float(times[0]), 0.0  # 末次请求直接释放，没有下一轮回切
    else:
        go, back = swaps
    rate = float(re.search(r'Generative Mode:\s+([\d.]+) tok/s', log)[1])
    check(rate > 0 and pf > 0 and go > 0 and (stream or 'Hot swapping to 1t model' in log), '耗时异常')
    return dict(run=path.stem, variant=path.stem[-1], warm=path.stem.startswith('warm'), init_ms=1000*init,
                prompt_tokens=128, prefill_ms=pf*1000, prefill_tps=128/pf, switch_ms=go,
                decode_steps=n, decode_ms_est=n*1000/rate, decode_tps=rate, back_ms=back, wall_ms=wall,
                id_sha256=hashlib.sha256(json.dumps(seq).encode()).hexdigest(), raw_sha256=digest(path))


def aggregate(rows):
    check(len(rows) == 10, '正式轮必须为 10')
    steps = sum(r['decode_steps'] for r in rows)
    duration = sum(r['decode_ms_est'] for r in rows)
    rates = [r['decode_tps'] for r in rows]
    means = {k: stats.mean(r[k] for r in rows) for k in (
        'init_ms', 'prefill_ms', 'switch_ms', 'decode_ms_est', 'back_ms', 'wall_ms')}
    return dict(n=len(rows), prompt_tokens=sum(r['prompt_tokens'] for r in rows), decode_steps=steps,
                prefill_tps=128000/means['prefill_ms'], decode_tps=steps*1000/duration,
                step_ms=duration/steps, median_tps=stats.median(rates), min_tps=min(rates), max_tps=max(rates),
                **means)


def report(folder, history=False, save=True):
    if history:
        check(digest(folder / 'story.txt') == digest(STORY), '历史输入不符')
        cases = ['base-five.log', 'shared-five.log']
    else:
        meta = json.loads((folder / 'meta.json').read_text())
        lock = json.loads(LOCK.read_text())
        check(meta['complete'] and meta['converter'] == '8.16.0' and meta['input_sha256'] == digest(STORY)
              and meta['manifests'] == {'A': lock['source_manifest'], 'B': lock['manifest']}, '板测来源不符')
        for tag in 'AB':
            proof = (folder / (tag + '.verify')).read_text()
            check(proof.split()[0] == meta['manifests'][tag] and
                  proof.count(': OK') == (20 if tag == 'A' else 21), '设备清单校验失败')
        cases = ['cases-A.log', 'cases-B.log']
    cases_a, cases_b = [ids((folder / p).read_text(errors='replace')) for p in cases]
    check(len(cases_a) == len(cases_b) == 5 and all(cases_a) and all(cases_b), '五题缺失')
    wall = json.loads((folder / 'wall.json').read_text())
    rows = [parse(folder / (key + '.log'), wall[key]) for key in wall if re.fullmatch(
        r'(?:warm128-01|single128-(?:0[1-9]|10))-[AB]', key)]
    check(len(rows) == 22, '预热和正式轮共需 22 份原始记录')
    formal = [r for r in rows if not r['warm']]
    a, b = [aggregate([r for r in formal if r['variant'] == v]) for v in 'AB']
    pairs = [(folder / f'single128-{i:02}-{v}.log').read_text(errors='replace')
             for i in range(1, 11) for v in 'AB']
    result = dict(run=folder.name, cpu='auto' if history else meta.get('cpu', 'auto'), converter='8.13.0' if history else '8.16.0', A=a, B=b,
                  paired_ids_equal=sum(ids(x) == ids(y) for x,y in zip(pairs[::2], pairs[1::2])),
                  all_ids_equal=len({r['id_sha256'] for r in rows}) == 1,
                  cases_equal=sum(x == y for x,y in zip(cases_a, cases_b)),
                  full_steps=all(r['decode_steps'] == 128 for r in rows),
                  gain_pct=100*(b['decode_tps']/a['decode_tps']-1),
                  switch_saved_ms=a['switch_ms']-b['switch_ms'])
    if history:
        old = json.loads((folder / 'original-summary.json').read_text())['single128']
        for tag in 'AB':
            check(abs(result[tag]['decode_tps']-old[tag]['decode']) < 1e-6, '历史复算不符')
    result['passed'] = result['cases_equal'] == 5 and result['all_ids_equal'] and result['full_steps']
    if save:
        dump(folder / 'summary.json', result)
        with (folder / 'samples.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    check(result['passed'], '生成 ID 或步数不一致，禁止按完整 128 步验收')
    return result


def series(folder, save=True):
    meta = json.loads((folder / 'meta.json').read_text())
    check(meta['sustained'] and meta['complete'] and meta['input_sha256'] == digest(STORY)
          and meta['manifests']['B'] == json.loads(LOCK.read_text())['manifest'], '连续运行来源异常')
    log = (folder / 'series.log').read_text(errors='replace')
    parts = re.split(r'=+ Processing the \d+-th input\. =+', log.split('[Average Performance')[0])[1:]
    ref = ids((folder / 'warm.log').read_text(errors='replace'))
    check(len(parts) == 48 and len(ref) == 1 and len(ref[0]) == 129, '连续运行长度异常')
    rows = []
    for i, part in enumerate(parts):
        check(ids(part) == ref and 'Num prompt tokens: 128' in part, f'第 {i+1} 个请求不一致')
        go, back = [float(v)*1000 for v in re.findall(r'Done model hot swapping\. \(Time taken: ([\d.]+)s', part)]
        pf = float(re.search(r'Done analyzing prompt in ([\d.]+)s', part)[1])*1000
        rate = float(re.search(r'Generative Mode:\s+([\d.]+) tok/s', part)[1])
        rows.append(dict(request=i+1, prefill_ms=pf, switch_ms=go, decode_tps=rate,
                         decode_ms_est=128000/rate, back_ms=back))
    def rate(rs):
        return 128000*len(rs)/sum(x['decode_ms_est'] for x in rs)
    result = dict(run=folder.name, cpu=meta['cpu'], steps=len(rows)*128, requests=len(rows),
                  wall_ms=json.loads((folder / 'wall.json').read_text())['series'],
                  prefill_tps=128000*len(rows)/sum(x['prefill_ms'] for x in rows),
                  decode_tps=rate(rows), switch_ms=stats.mean(x['switch_ms'] for x in rows),
                  groups_12=[rate(rows[i:i+12]) for i in range(0,len(rows),12)],
                  powerhal_enable=log.count('PowerHAL Enable'), powerhal_free=log.count('PowerHAL Free'),
                  id_sha256=hashlib.sha256(json.dumps(ref[0]).encode()).hexdigest(),
                  raw_sha256=digest(folder / 'series.log'), all_ids_equal=True)
    if save:
        dump(folder / 'summary.json', result)
        with (folder / 'samples.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', help='registered、history 或板测编号')
    a = p.parse_args()
    if a.run == 'registered':
        info = json.loads((LOCK.parents[2]/'experiments/evidence/shared-window.json').read_text())['big']
        folder = EVIDENCE/'runs'/info['run']
        check(digest(folder/'summary.json')==info['summary_sha256'], '共享摘要指纹异常')
        result = report(folder,save=False)
        check(dict(result,summary_sha256=info['summary_sha256'])==info, '登记的共享证据不符')
        print('[PASS] 共享版十对 128t / 128 步，五道短题，离线复算')
        raise SystemExit
    check(a.run == 'history' or re.fullmatch(r'\d{8}_\d{6}_\d{6}', a.run), '运行编号格式错误')
    folder = EVIDENCE / ('history' if a.run == 'history' else 'runs/' + a.run)
    if a.run != 'history' and json.loads((folder / 'meta.json').read_text()).get('sustained'):
        series(folder)
    else:
        report(folder, a.run == 'history')
