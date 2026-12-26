"""按完整 CLI 日志核对尺寸、图像来源、耗时分项和实际图数。排除预热和诊断。"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from bench_delta import inspect
from run import E, check, digest, preprocess_image


def collect(root, names, out=None):
    groups,raw,images=[],[],{}
    for name in names:
        folder=root/'runs'/name
        meta=json.loads((folder/'board.json').read_text())
        check(meta['complete'] and digest(folder/'package.sha256')==meta['package_sha256'],'部署或运行不完整')
        pre=meta.get('prefill',19)
        for test in meta['tests']:
            tag=test['label']
            log=folder/(tag+'.log')
            check(digest(log)==test['sha256'],'原始日志变化')
            parsed=inspect(log.read_text(),tag,test['mode'],1,test['warmups'],meta['calls'],
                           test['duration'],test['renew'],meta['io'],pre)
            data=json.loads((folder/(tag+'.json')).read_text())['trials']
            ids=folder/(tag+'.ids')
            check(len(data)==len(parsed)==len(ids.read_text().splitlines()) and
                  f'{digest(ids)}  {ids.name}' in (folder/(tag+'.sha256')).read_text().splitlines(),
                  '日志轮数或输入文件不匹配')
            measured=[]
            for row,record in zip(parsed,data):
                check(all(record[k]==v for k,v in row.items()),'日志与 CSV/JSON 指标不符')
                if row['warmup'] or test['dump']:
                    continue
                if row['vision']=='on':
                    img=record['source_name']
                    if img not in images:
                        images[img]=preprocess_image(E/'images'/img)
                    ref=images[img]
                    check(all(record[k]==v for k,v in ref.items() if v is not None),'原图或缩放结果错误')
                    check(record['rgb_sha256'] in (folder/(tag+'.sha256')).read_text(),'RGB 未随请求上传')
                measured.append(record)
                raw.append(dict(run=name,log=tag,**record))
            if test['dump']:
                continue
            if tag.endswith('_class'):
                check([r['output'].strip().lower() for r in measured]==['dog','person','dog'],'换图失败')
            if '_multi_' in tag:
                # 边界测试混合不同长度，不把它的中位数当作固定 128t 性能。
                half=len(measured)//2
                check(half>0 and len(measured)==2*half and
                      [(r['prompt'],r['generated']) for r in measured[:half]]==
                      [(r['prompt'],r['generated']) for r in measured[half:]],'边界复测不一致')
                continue
            if tag.endswith(('_text','_run')):
                check(all(r['prompt']==128 and r['decode']==32 and r['generated']==measured[0]['generated']
                          for r in measured),'固定速度样本长度或生成错误')
            row=dict(run=name,log=tag,log_sha256=digest(log),profile=pre,vision=test['mode'],
                     entry='main_power' if test['duration'] else 'main',
                     samples=len(measured),warmups=test['warmups'],package_sha256=meta['package_sha256'])
            for k in ('prompt','text_tokens','image_tokens','decode','pre_calls','dec_calls','init_ms',
                      'vision_init_ms','rgb_read_ms','patch_ms','vision_preprocess_ms','vision_inference_ms',
                      'vision_other_ms','vision_ms','pre_usdk_ms','pre_delta_ms','prefill_ms','prefill_tps',
                      'decode_ms_est','decode_tps','first_id_ms','request_first_ms','switch_ms','switch_back_ms',
                      'host_image_to_rgb_ms','host_decode_rgb_ms','host_resize_ms','host_pack_write_ms'):
                values=[r[k] for r in measured if r.get(k) is not None]
                row[k]=round(median(values),6) if values else None
            row['sources']=list(dict.fromkeys(r['source_name'] for r in measured if 'source_name' in r))
            row['outputs']=[r['output'] for r in measured] if tag.endswith(('_class','_prompt')) else [measured[0]['output']]
            groups.append(row)
    out=out if out is not None else root/'results'
    out.mkdir(parents=True,exist_ok=True)
    for file,rows in [('summary',groups),('trials',raw)]:
        with (out/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    data=dict(device='Titan 1 MT8792',sdk='3.4.2',cli='1.9.2',statistic='median',
              preprocessor=dict(input_width=256,input_height=256,input_pixels=65536,rgb_bytes=196608,
                                patches=256,features=1536,merged_tokens=64,images=images),groups=groups)
    (out/'summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('Verified',len(groups),'summary groups,',len(raw),'non-warmup rows including',
          sum('_multi_' in r['log'] for r in raw),'variable-length requests')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('runs',nargs='+')
    p.add_argument('--out',type=Path,help='复算到新目录，保留原归档')
    a=p.parse_args()
    if a.out is not None:
        a.out.mkdir(parents=True,exist_ok=False)
    collect(a.root,a.runs,a.out)
