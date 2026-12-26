"""仅解析 CLI 1.9.2 完整真机日志。禁止将主机解释器的时间用于板端性能。"""
from pathlib import Path
import csv
import json
import math
import re
import statistics


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def fields(record):
    return {k: float(v) for k, v in re.findall(r'(\w+)=([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)(?=\s|$)', record)}


def parse(raw, label, mode, profile, warmups, decode_calls=19, prefill_calls=19):
    raw = raw.replace('\r', '')
    check('PowerHAL Free' in raw and 'PowerHAL Enable' in raw and
          'NeuroPilot API error' not in raw and 'ERROR ' not in raw, 'CLI 未完整结束或 uSDK 报错')
    head, sep, _ = raw.partition('[Average Performance')
    check(decode_calls in (19,18,6,3,2,1), '未登记的 Decode 图数')
    check(prefill_calls==19 or (prefill_calls==1 and decode_calls==1),'未登记的 Prefill 组合')
    check(sep and f'Q35_CLI version=1.9.2 vision={mode} graphs={prefill_calls+decode_calls} context=1024' in head,
          '版本、模式或语言图数不符')
    loaded = re.findall(r'vision_graphs=(\d+) vision_init_ms=([\d.e+-]+)', head)
    graphs = int(profile) if mode == 'on' else 0
    check(len(loaded) == 1 and int(loaded[0][0]) == graphs, '视觉图加载数不符')
    init = re.findall(r'Done model init.*?taken: ([\d.e+-]+)s', head)
    check(len(init) == 1, '缺少初始化计时')
    data = re.split(r'=+ Processing the \d+-th input\. =+', head)[1:]
    check(len(data) > warmups, '没有正式样本')
    rows = []
    for i, raw_case in enumerate(data):
        def one(expr):
            values = re.findall(expr, raw_case)
            check(len(values) == 1, f'第 {i+1} 轮缺少唯一记录 {expr}')
            return values[0]
        d = fields(one(r'Q35_STATS ([^\n]+)'))
        v = fields(one(r'Q35_VISION ([^\n]+)'))
        # 老日志只有原始计时。几何尺寸来自该固定输入版本，新增日志还需与实际打印值核对。
        geometry = dict(input_width=256,input_height=256,input_pixels=65536,rgb_bytes=196608,
                        patch_count=256,patch_features=1536)
        for key,expected in geometry.items():
            expected = expected if graphs else 0
            check(v.get(key,expected)==expected,'视觉端口尺寸异常 '+key)
            v[key]=expected
        pre=v['rgb_read_ms']+v['patch_ms']
        infer=v['vision_usdk_ms']
        check(abs(v.get('vision_preprocess_ms',pre)-pre)<.000003 and
              abs(v.get('vision_inference_ms',infer)-infer)<.000003 and
              min(v['rgb_read_ms'],v['patch_ms'],infer)>=0 and v['vision_ms']+.000003>=pre+infer and
              (infer>0 if graphs else v['vision_ms']==0),'视觉耗时不一致')
        v.update(vision_preprocess_ms=pre,vision_inference_ms=infer,
                 vision_other_ms=max(0.,v['vision_ms']-pre-infer))
        n = int(one(r'Num prompt tokens: (\d+)'))
        m = int(d['decode'])
        tok = [int(s) for s in one(r'Generated Tokens: \{([^}]+)\}').split(',')]
        check(n == d['prompt'] == v['image_tokens'] + v['text_tokens'] and
              n + m == d['valid'] == v['cache'] <= 1024 and len(tok) == m + 1, '长度不符')
        check(v['image_tokens'] == (64 if graphs else 0) and v['vision_calls'] == graphs and
              v['logical'] == v['cache'] - (56 if graphs else 0), 'MRoPE 或图像计数不符')
        check(d['pre_calls'] == math.ceil(n/128) * prefill_calls and d['dec_calls'] == m * decode_calls and
              d['kv_layers'] == 6 and d['linear_layers'] == 18, '语言图或状态计数不符')
        swaps = [float(s) * 1000 for s in re.findall(r'Done model hot swapping.*?taken: ([\d.e+-]+)s', raw_case)]
        check(len(swaps) == 2, '缺少形状切换计时')
        pm = float(one(r'Done analyzing prompt in ([\d.e+-]+)s')) * 1000
        rate = float(one(r'Generative Mode: ([\d.e+-]+) tok/s')) if m else None
        check(pm > 0 and (m == 0 or rate > 0), '无效计时')
        # main 仅打印 Decode 速率。累计时间由速率反推，另存未含采样的库内计时。
        r = dict(case=label, backend='Titan1/CLI1.9.2/uSDK', trial=i+1, warmup=i < warmups,
                 vision=mode, init_ms=float(init[0])*1000, vision_init_ms=float(loaded[0][1]),
                 prefill_ms=pm, prefill_tps=n*1000/pm, decode_ms_est=m*1000/rate if m else 0,
                 decode_tps=rate, switch_ms=swaps[0], switch_back_ms=swaps[1],
                 steady_engine_ms_per_token=(d['dec_engine_ms']-d['first_dec_ms'])/(m-1) if m>1 else None,
                 decode_delta_ms=d['delta_ms']-d['pre_delta_ms'],
                 generated=tok, **d, **v)
        rows.append(r)
    return rows


def save(rows, out):
    out = Path(out)
    check(rows, '没有记录')
    formal = [r for r in rows if not r['warmup']]
    medians = {}
    for key in ('init_ms', 'vision_init_ms', 'vision_ms', 'vision_usdk_ms', 'rgb_read_ms', 'patch_ms',
                'vision_preprocess_ms','vision_inference_ms','vision_other_ms','prefill_ms',
                'prefill_tps', 'decode_ms_est', 'decode_tps', 'switch_ms', 'switch_back_ms',
                'first_id_ms', 'request_first_ms', 'first_dec_ms', 'steady_engine_ms_per_token'):
        values = [r[key] for r in formal if r[key] is not None]
        medians[key] = statistics.median(values) if values else None
    record = dict(samples=len(formal), median=medians, trials=rows)
    if formal and formal[0]['vision']=='on':
        keys=('source_name','source_width','source_height','source_pixels','source_sha256','input_width',
              'input_height','input_pixels','rgb_bytes','rgb_sha256','resize_filter','patch_count',
              'patch_features','image_tokens','host_decode_rgb_ms','host_resize_ms','host_pack_write_ms',
              'host_image_to_rgb_ms')
        record['preprocessor']=[dict((k,r.get(k)) for k in keys) for r in
                                {r.get('rgb_sha256'):r for r in formal}.values()]
        print('Vision preprocessor',json.dumps(record['preprocessor'],ensure_ascii=False),flush=True)
    out.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    with out.with_suffix('.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    return medians
