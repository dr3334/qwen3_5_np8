"""核验 19+1 和 1+1 的固定历史、自由生成、边界复测及持续运行。只读已完成的实测目录。"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from bench_delta import inspect
from report_prefill import collect
from run import check, digest
from teacher_delta import B, SIZE, T, VOCAB, metrics


def load(path):
    return json.loads(path.read_text())


def scores(folder, prefill, scale):
    m=load(folder/'teacher.json')
    check(m['complete'] and m['diagnostic_only'] and m['prefill']==prefill and
          m['calls']==1 and m['io']=='swap' and digest(folder/'package.sha256')==m['package_sha256'],
          '固定历史清单有误')
    # 重新读取相同历史的 FP32 参考和板端 INT16 词表，避免仅对比两份汇总。
    with (folder/'scores.csv').open() as f:
        table=list(csv.DictReader(f))
    history={}
    text=load(T/'reference/cases.json')
    cursor=0
    for t in m['tests']:
        name,n=t['case'],t['outputs']
        p=folder/name
        image=name not in text
        source=B/'stage' if image else T/'reference'
        history[name]=(digest(p/'prompt.ids'),digest(p/'teacher.ids'))
        check(history[name]==(t['inputs_sha256'],t['teacher_sha256'])==
              (digest(source/(name+'.ids')),digest(source/(name+'.force'))) and
              digest(p/'diagnostic.log')==t['log_sha256'],'诊断历史错误 '+name)
        replay,=inspect((p/'diagnostic.log').read_text(),name,'on' if image else 'off',
                        1,0,1,120000,0,'swap',prefill)
        check(replay['decode']==n-1 and len((p/'teacher.ids').read_text().split())==n,'回放步数错误')
        ref=None if image else np.memmap(source/(name+'.f32'),'<f4','r',shape=(n,SIZE))
        for j in range(n):
            row=table[cursor]
            cursor+=1
            trace=p/f'trace.{j}'
            check(row['case']==name and int(row['step'])==j and
                  row['suite']==('vision' if image else 'long' if name=='long' else 'short') and
                  trace.stat().st_size==2*SIZE and digest(trace)==row['sha256'],'回放顺序或文件错误')
            actual=np.fromfile(trace,'<i2')
            expected=np.fromfile(B/f'ref_{name}.{j}','<f4') if image else ref[j]
            check(len(expected)==SIZE and actual[replay['generated'][j]]==actual[:VOCAB].max(),'词表检查失败')
            for key,v in metrics(expected,actual,scale).items():
                check(abs(float(row[key])-v)<1e-9,f'{name} 第 {j} 步 {key} 不一致')
    check(len(history)==14 and cursor==len(table)==185,'固定历史样本数有误')
    for key in ('long','short','vision'):
        group=[r for r in table if r['suite']==key]
        cs=[float(r['cosine']) for r in group]
        summary=dict(n=len(group),match=sum(int(r['match']) for r in group),cosine_mean=mean(cs),
                     cosine_min=min(cs),kl_mean=mean(float(r['kl']) for r in group))
        check(m['scores'][key]==summary,'固定历史汇总不符 '+key)
    return history,table,m['scores']


def trials(folder,suffix):
    path,=folder.glob('b*_'+suffix+'.json')
    d=load(path)
    return [item for item in d['trials'] if not item['warmup']]


# 已确认的边界夹具。只要求相同输入的边界 ID 逐项一致，长自由生成另行评估。
BOUNDARY = {'multi_text': [1,2,3,63,127,128,129,131,255,256,896,897,1016,1023],
            'multi_image': [129,151,196,197,897,1023]}


def boundary_result(name, x, y):
    lengths=BOUNDARY[name]
    for rows in (x,y):
        check([i['prompt'] for i in rows]==lengths*2 and all(i['decode']==1 for i in rows),
              name+' 边界长度、顺序或步数不符')
    for index,(a,b) in enumerate(zip(x,y),1):
        check(a['generated'] and a['generated']==b['generated'],
              f"{name} 边界回归失败，第 {index} 次，长度 {a['prompt']}")
    return dict(lengths=lengths,requests=len(x),equal=len(x))


def summarize(root, cases, out=None):
    runs=root/'runs'
    paths={key:runs/name for key,name in cases.items()}
    out=out if out is not None else root/'results'
    collect(root,[v for k,v in cases.items() if not k.startswith('teacher')],out)
    a,b=paths['control'],paths['single']
    plan=(root/'logs/build/l0p18_128.compile').read_text()
    meta=load(root/'logs/build/l0p18_128.json')
    h=meta['sha256']
    check(meta['solver']=='block_triangular' and meta['w4']==124 and
          plan.count('has 1 Execution Step(s)')==1 and 'Target: MDLA_5_0' in plan and
          digest(root/'artifacts/prefill/l0p18_128.dla')==h,'编译证据不符')
    def package(p):
        return {name:sha for sha,name in (line.split() for line in (p/'package.sha256').read_text().splitlines())}
    pa,pb=package(a),package(b)
    for k in ('libmtk_llm.so','main','main_power','l0r18_1.dla','vgroup14_0.dla','emb.bf16','text.f32'):
        check(pa[k]==pb[k],k)
    check(pb['l0p18_128.dla']==h and 'vgroup14_0.dla' not in package(paths['textonly']),'部署图错误')
    for key,p in paths.items():
        expected=pa if key in ('control','teacher19','compare19') else pb
        actual=package(p)
        check(actual=={k:v for k,v in expected.items() if key not in ('textonly','continuous') or
                       k not in ('vgroup14_0.dla','vision.graphs')},'测试包发生变化 '+key)
    results=dict(runs=cases,compile={k:meta[k] for k in ('sha256','tflite_sha256','w4','bytes','seconds','solver')},
                 input_ports=len(meta['inputs']),output_ports=len(meta['outputs']),mdla_steps=1)
    results['package_sha256']={k:pb[k] for k in ('main','main_power','libmtk_llm.so','l0p18_128.dla',
                                                  'l0r18_1.dla','vgroup14_0.dla')}
    old,baseline,bs=scores(paths['teacher19'],19,meta['so'])
    new,single,ss=scores(paths['teacher1'],1,meta['so'])
    check(old==new,'输入及强制历史不同')
    diff=[]
    for x,y in zip(baseline,single):
        check(all(x[k]==y[k] for k in ('case','step','suite','expected')),'参考不一致')
        if x['top1']!=y['top1']:
            diff.append(dict(case=x['case'],step=int(x['step']),reference=int(x['expected']),
                             control=int(x['top1']),single=int(y['top1'])))
    results['teacher']=dict(cases=len(old),positions=len(single),top1_equal=len(single)-len(diff),
                            control=bs,single=ss,differences=diff)
    results['image_embedding_sha256']=digest(next(a.glob('*_image.vis')))
    for name in ('checks','vendor'):
        check(digest(next(paths[name].glob('*_image.vis')))==results['image_embedding_sha256'],'图像特征不同')
    for label in ('text','run'):
        x,y=[trials(p,label) for p in (a,b)]
        check(len(x)==len(y)==5 and trials(paths['vendor'],label)[0]['generated']==y[0]['generated'],
              '原版 CLI 与扩展入口不同')
        check(next(a.glob('*_'+label+'.ids')).read_bytes()==next(b.glob('*_'+label+'.ids')).read_bytes(),
              '对照输入不同')
        key='text128' if label=='text' else 'image128'
        results[key]={'prefill_gain_pct':100*(median(r['prefill_tps'] for r in y)/median(r['prefill_tps'] for r in x)-1),
                      'first_id_saved_ms':median(r['request_first_ms'] for r in x)-median(r['request_first_ms'] for r in y),
                      'free_ids_equal':x[0]['generated']==y[0]['generated']}
    edge=[trials(paths[k],'edge') for k in ('control','checks','textonly')]
    check(all(len(rows)==2 and rows[0]['generated']==rows[1]['generated'] and
              all(r['prompt']==1016 and r['decode']==8 and r['cache']==1024 for r in rows)
              for rows in edge),'长输入或缓存复位异常')
    results['image1016']=dict(pre_calls=[int(rows[0]['pre_calls']) for rows in edge[:2]],
                              prefill_ms=[median(r['prefill_ms'] for r in rows) for rows in edge[:2]],
                              free_ids_equal=edge[0][0]['generated']==edge[1][0]['generated'])
    check(trials(paths['textonly'],'run')[0]['generated']==trials(b,'text')[0]['generated'],
          '独立文本部署输出变化')
    for name in BOUNDARY:
        x,y=[trials(paths[k],name) for k in ('compare19','compare1')]
        prompts=[next(paths[k].glob('*_'+name+'.ids')).read_bytes() for k in ('compare19','compare1')]
        check(prompts[0]==prompts[1],'边界输入有误')
        results[name]=boundary_result(name,x,y)
    free=[paths[k] for k in ('compare19','compare1')]
    ids=[trials(f,'free')[0]['generated'] for f in free]
    check(ids==[trials(f,'text')[0]['generated'] for f in (a,b)],'诊断与正常运行 ID 不一致')
    for f,seq in zip(free,ids):
        for j,token in enumerate(seq):
            logits=np.fromfile(next(f.glob('*_free.logits.'+str(j))),'<i2')
            check(logits.size==SIZE and logits[token]==logits[:VOCAB].max(),'自由生成词表和 ID 不一致')
    first=next((j for j,(x,y) in enumerate(zip(*ids)) if x!=y),None)
    if first is not None:
        scores_at_step=[]
        for f,seq in zip(free,ids):
            logits=np.fromfile(next(f.glob('*_free.logits.'+str(first))),'<i2')[:VOCAB]
            best=logits.argsort()[-2:][::-1]
            check(best[0]==seq[first],'分叉位置错误')
            scores_at_step.append(dict(top2=best.tolist(),int16=logits[best].tolist(),
                                       gap=float((int(logits[best[0]])-int(logits[best[1]]))*meta['so'])))
        results['text128'].update(first_difference_one_based=first+1,scores=scores_at_step)
    r=trials(paths['continuous'],'run')
    check(len(r)>=6 and r[-1]['elapsed_ms']>=30000 and r[-1]['window_count']>=2 and
          all(i['generated']==ids[1] and i['power_ms']==30000 and i['renew_ms']==25000 for i in r),
          '持续测试长度、续期或生成异常')
    def rate(rows):
        return dict(samples=len(rows),prefill=128000*len(rows)/sum(i['prefill_ms'] for i in rows),
                    decode=32000*len(rows)/sum(i['decode_ms_est'] for i in rows))
    results['continuous']=dict(total=rate(r),before30=rate([i for i in r if i['elapsed_ms']<30000]),
                               after30=rate([i for i in r if i['elapsed_ms']>=30000]),
                               last6_decode_median=median(i['decode_tps'] for i in r[-6:]),
                               windows=r[-1]['window_count'])
    out=out/'verification.json'
    out.write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('index',type=Path,help='包含 runs 映射的 JSON')
    parser.add_argument('--out',type=Path,help='复算到新目录，保留原归档')
    args=parser.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True,exist_ok=False)
    summarize(args.root,load(args.index)['runs'],args.out)
