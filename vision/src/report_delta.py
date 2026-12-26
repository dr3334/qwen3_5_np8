"""从 CLI 原始日志重建 P0/P4 对照。只汇总登记的完整运行，诊断永不计入速度。"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import numpy as np
from bench_delta import P, inspect
from run import CASES, check, digest

W=Path(os.environ['U'])/'work/q35-p0p4'
RUNS=P/'runs'
PILOT='20261225_102302_698078'
TEACH19='20261225_110136_150043'
TEACH1='20261225_110024_035385'
STOCK='20261225_111542_146974'
SWAP='20261225_111631_096092'
# 依次实测 1、19、19、1，进程间允许自然降温。分开保存各进程和按图数合并的结果。
ABBA=['20261225_111905_860336','20261225_112044_397758','20261225_112230_402220','20261225_112353_767558']
SETS={'wait33':'20261225_104714_437701','bmm':'20261225_104208_754802',
      'copy':'20261225_105034_697326','swap_early':'20261225_105209_168562',
      'link_early':'20261225_105442_371921','early_renew':'20261225_105853_063843',
      'history_copy':'20261225_110730_181925','history_link':'20261225_110959_902009',
      'history_swap':'20261225_111048_833410','readers':'20261225_111408_344129',
      'original_cli':STOCK,'swap_short':SWAP,**{f'abba{i+1}':s for i,s in enumerate(ABBA)}}
EXCLUDED={'20261225_102641_416526':'implicit broadcast, early EOS',
          '20261225_102802_440943':'implicit broadcast, invalid ports',
          '20261225_102821_611074':'implicit broadcast, invalid ports',
          '20261225_103018_053412':'USB interruption, incomplete ABBA',
          '20261225_110640_777482':'overlapping three-frame history'}

def load(p):
    return json.loads(p.read_text())


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def stats(rows):
    n=len(rows)
    check(n>0 and all(r['prompt']==128 and r['decode']==32 and len(r['generated'])==33 for r in rows),'固定长度异常')
    check(len({tuple(r['generated']) for r in rows})==1,'同组输出变化')
    def total(key):
        return sum(r[key] for r in rows)
    def percentile(key,p):
        return sorted(r[key] for r in rows)[math.ceil(p*n)-1]
    d=dict(requests=n,prompt_tokens=int(total('prompt')),decode_tokens=int(total('decode')),
           prefill_ms_total=total('prefill_ms'),decode_ms_est_total=total('decode_ms_est'),
           prefill_weighted_tps=total('prompt')*1000/total('prefill_ms'),
           decode_weighted_tps=total('decode')*1000/total('decode_ms_est'),
           prefill_ms_p95=percentile('prefill_ms',.95),decode_ms_est_p95=percentile('decode_ms_est',.95),
           decode_tps_p05=percentile('decode_tps',.05),
           last6_decode_median=median(r['decode_tps'] for r in rows[-6:]) if n>=6 else None,
           calls_per_decode=rows[0]['dec_calls']/32,
           decode_usdk_ms_per_step=total('dec_usdk_ms')/total('decode'),
           cpu_delta_decode_ms_per_step=total('decode_delta_ms')/total('decode'),
           mean_pre_plus_decode_ms=(total('prefill_ms')+total('decode_ms_est'))/n)
    for k in ['prefill_tps','decode_tps','prefill_ms','decode_ms_est','init_ms','vision_init_ms','vision_ms',
              'text_tokens','image_tokens','first_id_ms','request_first_ms','switch_ms','switch_back_ms',
              'first_dec_ms','steady_engine_ms_per_token','import_ms','feedback_ms','append_ms','read_head_ms',
              'rebind_pairs','copied_bytes','pre_delta_ms','pre_usdk_ms']:
        if k in rows[0]:
            d[k+'_p50']=median(r[k] for r in rows)
    return {k:round(v,6) if isinstance(v,float) else v for k,v in d.items()}


def benchmark(sets):
    results,trials,raw_index,by_group=[],[],[],{}
    checks=[]
    ids={}
    def process(title,run,m,t):
        name=t.get('label',t.get('tag'))
        f=RUNS/run
        log=f/(name+'.log')
        check(digest(log)==t['sha256'],str(log))
        text=log.read_text()
        mode=t.get('mode','off')
        warm=t.get('warmups',1)
        rows=inspect(text,name,mode,1,warm,m['calls'],t['duration'],t['renew'],m['io'])
        check(warm==1 and all(r['vision_calls']==int(mode=='on') for r in rows),'预热或视觉模式错误')
        source=f/('text41.ids' if run==PILOT else name+'.ids')
        prompt=(CASES/('text128.ids' if mode=='off' else 'image128.ids')).read_text().split()
        inputs=source.read_text().splitlines()
        check(len(inputs)==len(rows) and all(s.split()==prompt for s in inputs),'输入 token 未对齐')
        check(all(r['generated']==rows[0]['generated'] for r in rows),'重入结果不一致')
        check('Q35_TEACHER' not in text and not t.get('dump',False),'不允许将诊断计入测速')
        if m['calls'] in (1,19) and title!='bmm':
            key=str(m['calls'])+'_'+mode
            check(ids.setdefault(key,rows[0]['generated'])==rows[0]['generated'],'跨进程输出不一致 '+title)
        win=re.findall(r'Q35_POWER ([^\n]+)',text)
        data=dict(series=title,run=run,log=name,mode=mode,io=m['io'],threads=t.get('copy_threads',1),
                  power_ms=t['duration'] or 30000,renew_ms=t['renew'],input_delay_s=t.get('delay',0),
                  entry='main_power' if t['duration'] else 'main',locks=len(win) if win else None)
        for end in ['start','end']:
            thermal=t.get(end,{}).get('thermal',{})
            for sensor in ('SKIN','NPU','SOC'):
                if sensor in thermal:
                    data[end+'_'+sensor+'_c'],data[end+'_'+sensor+'_status']=thermal[sensor]
        raw_index.append(dict(**data,sha256=digest(log),package_sha256=digest(f/'package.sha256'),windows=win))
        group=rows[warm:]
        if win:
            # 只按请求开始时刻分组，避免将续期后的锁龄误当作整个进程的经过时间。
            for period,after in [('lt30',False),('ge30',True)]:
                part=[r for r in group if (r['elapsed_ms']>=30000)==after]
                data[period+'_n']=len(part)
                if part:
                    data[period+'_decode_tps']=round(sum(r['decode'] for r in part)*1000/
                                                    sum(r['decode_ms_est'] for r in part),6)
            data['last_request_start_ms']=group[-1]['elapsed_ms']
        results.append(dict(**data,**stats(group)))
        if title.startswith('abba') or title=='wait33':
            k='calls'+str(m['calls']) if title.startswith('abba') else 'wait'+str(t['duration'])
            by_group.setdefault(k,[]).extend(group)
        for r in rows:
            trials.append({**data,**{k:v for k,v in r.items() if k!='generated'}})
    for t in load(RUNS/PILOT/'pilot.json'):
        process('power',PILOT,dict(calls=19,io='copy'),t)
    for name,num in sets.items():
        m=load(RUNS/num/'board.json')
        check(m['complete'] and m['package_sha256']==digest(RUNS/num/'package.sha256'),num)
        for t in m['tests']:
            label=t['label']
            if label.endswith(('_run','_text')):
                process(name,num,m,t)
                continue
            if not label.endswith(('_class','_edge')):
                continue
            path=RUNS/num/(label+'.log')
            check(digest(path)==t['sha256'],str(path))
            rows=inspect(path.read_text(),label,t['mode'],1,0,m['calls'],t['duration'],t['renew'],m['io'])
            if label.endswith('_class'):
                check([r['generated'] for r in rows]==[[17907,248046],[8716,248046],[17907,248046]],'换图或重置错误')
            else:
                logical=968 if t['mode']=='on' else 1024
                check(len(rows)==2 and rows[0]['generated']==rows[1]['generated'] and
                      all(r['cache']==1024 and r['logical']==logical for r in rows),'上下文边界错误')
            checks.append(dict(run=num,label=label,mode=t['mode'],sha256=t['sha256'],passed=True))
    pooled={k:stats(v) for k,v in by_group.items()}
    check(all(pooled[k]['requests']==80 for k in ['calls1','calls19']),'ABBA 计数错误')
    check(ids['1_off'][:8]==ids['19_off'][:8] and ids['1_off'][8]!=ids['19_off'][8],'自由生成分叉位置变化')
    return dict(runs=results,groups=pooled,generated=ids,logs=raw_index,checks=checks),trials

def scores(run):
    base=RUNS/run
    m=load(base/'teacher.json')
    check(m['complete'] and m['diagnostic_only'],'teacher 不完整')
    with (base/'scores.csv').open() as f:
        table=list(csv.DictReader(f))
    mapping={}
    for t in m['tests']:
        f=base/t['case']
        for k,s in [('prompt.ids','inputs_sha256'),('teacher.ids','teacher_sha256'),('diagnostic.log','log_sha256')]:
            check(digest(f/k)==t[s],k)
        mapping[t['case']]=(t['inputs_sha256'],t['teacher_sha256'])
    for r in table:
        p=base/r['case']/('trace.'+r['step'])
        check(p.stat().st_size==496640 and digest(p)==r['sha256'],'logits 页面异常')
        y=np.fromfile(p,dtype='<i2')[:248070]
        check(int(y.argmax())==int(r['top1']),'有效词表 argmax 异常')
    check(len(table)==185,'样本数错误')
    return m,table,mapping


def quality(retest):
    a,x,history=scores(TEACH19)
    b,y,h=scores(TEACH1)
    check(history==h,'历史 ID 或提示不一致')
    key=lambda r:(r['case'],r['suite'],r['step'],r['expected'])
    check(list(map(key,x))==list(map(key,y)),'参考顺序不同')
    out=dict(runs=[TEACH19,TEACH1],baseline=a['scores'],recurrent=b['scores'],
             common_top1=sum(u['top1']==v['top1'] for u,v in zip(x,y)),
             identical_logits=sum(u['sha256']==v['sha256'] for u,v in zip(x,y)),
             evaluated=len(x),fp32_hits=sum(int(r['match']) for r in y))
    if retest:
        m,z,t=scores(retest)
        check(t==history and list(map(key,z))==list(map(key,y)),'复测输入不一致')
        out.update(retest=retest,retest_scores=m['scores'],retest_top1=sum(u['top1']==v['top1'] for u,v in zip(y,z)),
                   retest_identical_logits=sum(u['sha256']==v['sha256'] for u,v in zip(y,z)))
    logs=[]
    for d in ['profiles/d19','outer_tile/profiles/d1']:
        p=W/d/'logs'
        info,=load(p/'forced8.json')
        check(info['backend']=='host SDK PyInterpreter + C++' and info['decode']==8,'主机回放形状异常')
        logs.append(np.load(p/'request.logits.npy')[:,:248070].astype(float))
    x,y=logs
    cos=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    out.update(host_min_cosine=float(cos.min()),host_top1_equal=int(sum(x.argmax(1)==y.argmax(1))),
               host_positions=len(x),state=load(W/'outer_tile/logs/recurrence.json')['summary'])
    return out


def compare_build(rebuilt):
    f=W/'outer_tile'
    g=W/'rebuild/outer_tile'
    result=[]
    for root in [f,g]:
        meta=load(root/'logs/l0r18_1.json')
        plan=(root/'logs/l0r18_1.compile').read_text()
        check(plan.count('has 1 Execution Step(s)')==1 and 'Target: MDLA_5_0' in plan,'计划异常')
        check(meta['w4']==124 and len(meta['inputs'])==len(meta['outputs'])==53,'模型异常')
        check(meta['sha256']==digest(root/'stage/l0r18_1.dla') and
              meta['tflite_sha256']==digest(root/'fixed/l0r18_1.tflite'),'NCC 输入输出变化')
        result.append({k:meta[k] for k in ['kernel','count','w4','transform_s','seconds','bytes','sha256','tflite_sha256']})
    check(result[0]['tflite_sha256']==result[1]['tflite_sha256'],'TFLite 重建不一致')
    def audit(run,prefix,kind):
        f=RUNS/run
        j=load(f/'board.json')
        check(j['complete'],'未完成')
        names=[t['label'] for t in j['tests'] if t['label'].startswith(prefix) and t['label'].endswith('_'+kind)]
        check(len(names)==1,'验证日志不唯一')
        n=names[0]
        check(digest(f/(n+'.log'))==next(t['sha256'] for t in j['tests'] if t['label']==n),'原始日志校验失败')
        return [digest(f/f'{n}.logits.{i}') for i in range(9)]
    validation={}
    for i,run in enumerate([STOCK]+([rebuilt] if rebuilt else [])):
        sha=(RUNS/run/'package.sha256').read_text().splitlines()
        check(result[i]['sha256']+'  l0r18_1.dla' in sha,'设备 DLA 未对应到实际编译记录')
    for run,prefix in [(SWAP,'b1'),(SWAP,'b2'),('20261225_110959_902009','b1')]+([(rebuilt,'b1')] if rebuilt else []):
        validation[run+'/'+prefix]={kind:sum(a==b for a,b in zip(audit(STOCK,'b1',kind),audit(run,prefix,kind)))
                                    for kind in ['audit','image']}
    return dict(builds=result,original_main=STOCK,matching_logits_of_9=validation,
                package={k:digest(P/'artifacts'/k) for k in ('main_power','main_teacher')},
                runtime_sha256=digest(P/'artifacts/recurrent/tile/d1/libmtk_llm.so'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=P/'results')
    p.add_argument('--run',nargs=2,metavar=('LABEL','RUN_ID'),action='append',default=[])
    p.add_argument('--retest',default='20261225_112918_406911')
    p.add_argument('--rebuilt',default='20261225_113026_983533')
    a=p.parse_args()
    sets={**SETS,'swap40':'20261225_112557_508436','swap72':'20261225_112730_286413',
          'swap72_no_renew':'20261225_113153_917081',**dict(a.run)}
    if a.rebuilt:
        sets['rebuild']=a.rebuilt
    for s in [*sets.values(),a.retest]:
        check(not s or re.fullmatch(r'\d{8}_\d{6}_\d{6}',s),'目录名错误')
    report,trials=benchmark(sets)
    report.update(model='Qwen/Qwen3.5-0.8B',sdk='3.4.2',cli='1.9.2',device='Titan 1 / MT8792',
                  excluded=EXCLUDED,quality=quality(a.retest),verification=compare_build(a.rebuilt))
    a.out.mkdir(parents=True,exist_ok=True)
    for tag,rows in [('power_delta',report['runs']),('power_delta_trials',trials)]:
        write_csv(a.out/(tag+'.csv'),rows)
    (a.out/'power_delta.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('已核验',len(report['runs']),'组',sum(r['requests'] for r in report['runs']),'次正式请求')
    for k,d in report['groups'].items():
        print(k,d['requests'],d['prefill_weighted_tps'],d['decode_weighted_tps'],d['decode_tps_p50'])
    print('teacher top1',report['quality']['common_top1'],'/',report['quality']['evaluated'])
    print('replay',report['verification']['matching_logits_of_9'])


if __name__=='__main__':
    main()
