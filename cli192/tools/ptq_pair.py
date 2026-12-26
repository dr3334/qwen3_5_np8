"""复核同批次 Hessian 对照。只使用通过校验的原始日志、题目和判读标签。"""
from collections import Counter
import csv
import re

import numpy as np

import bench_fp32
import ptq_review
from score_ptq import paired, paired_fixed
from shared_np8 import check, digest
from stream_job import read


def compare_answers(a,b):
    # 复用同一随机种子，按题有放回抽样。只评估这批题上的差异。
    delta=np.array([y['correct']-x['correct'] for x,y in zip(a,b)])
    sample=np.random.default_rng(342816).integers(0,len(a),(10000,len(a)))
    return dict(**paired(a,b,'correct'),diff_pp=float(delta.mean()*100),
                ci95_pp=np.quantile(delta[sample].mean(axis=1)*100,[.025,.975]).tolist())


def compare_steps(a,b):
    check(len(a)==len(b)==2626 and all((x['index'],x['step'],x['fp32_id'])==
          (y['index'],y['step'],y['fp32_id']) for x,y in zip(a,b)),'逐位置参考或顺序变化')
    results={}
    for name,filter_ in [('first',lambda r:r['step']==0),('decode',lambda r:r['step']>0),('all',lambda r:True)]:
        old,new=([r for r in rows if filter_(r)] for rows in (a,b))
        item=dict(n=len(old),old=sum(x['top1'] for x in old),new=sum(x['top1'] for x in new),
                  diff=paired_fixed(old,new))
        if name=='first':
            item['paired']=paired(old,new,'top1')
        results[name]=item
    return results


def check_sources(e,opened):
    doc=e['pair_evidence']
    runs=doc['实验']
    size=str(doc['校准样本']['n'])
    meta={k:opened[v][1] for k,v in runs.items()}
    check(all(m['registered_weights']==meta['fp32_short']['registered_weights'] for m in meta.values()),
          '同批次权重不一致')
    comp=meta['comparison']
    def both(role):
        return [runs[role+n] for n in ('32',size)]
    check(comp['variants']==both('board') and comp['reference']==runs['fp32_short']
          and comp['dependencies']==dict(boards=both('board'),teacher=both('teacher'),forced=None,
                                         long_boards=both('answer'))
          and meta['long_score']['variants']==both('retrieval') and meta['review']['comparison']==runs['comparison']
          and meta['ranges']['audit']==runs['isolate'+size]
          and meta['ranges']['variants']==both('ptq')[::-1]
          and meta['ranges']['reference']==runs['fp32_short'],'配对编号、重读有无或诊断来源不一致')
    for n in ('32',size):
        audit=meta['isolate'+n]
        board=meta['board'+n]
        check(audit['source_runs'][0]==runs['ptq'+n] and audit['reference']==runs['fp32_short']
              and meta['ptq'+n]['artifacts']['eval.ids']==meta['fp32_short']['artifacts']['eval.ids']==doc['评估题指纹']
              and board['tests']['warm']['sha256']==doc['输入指纹']
              and board['tests']['warm']['file']=='story128.ids','校准、评估或计时输入不符')
    path,ptq=opened[runs['ptq'+size]]
    corpus=read(path/'corpus.json')
    cal=ptq['calibration']
    sample=doc['校准样本']
    check(all(sample[k]==v for k,v in corpus['calibration'].items()) and
          all(sample[k]==cal[k] for k in ('tokens','min','max','batches','files')) and
          digest(path/'mix.jsonl')==sample['mix_sha256'] and sample['calibration_window']==1024
          and sample['example_overlap']==corpus['prompt_overlap']==0
          and sample['article_overlap']==corpus['article_overlap']==0,'校准样本统计或评估集隔离不符')
    fp,rows=bench_fp32.replay(*opened[runs['fp32_perf']],meta['build'+size])
    t=fp['timing']
    check(t['rounds']==10 and t['tokens']==t['steps']==1280,'FP32 必须有 10 轮等长计时')
    return fp,rows


def compare(report,e,opened,ev,answers,positions,samples,long_rows,labels,details):
    doc=e['pair_evidence']
    runs=doc['实验']
    fp,samples['fp32']=check_sources(e,opened)
    old,new=e['aliases'].values()
    names={'fp32':'FP32',old:'PTQ32',new:'PTQ'+str(doc['校准样本']['n'])}
    baseline=ptq_review.collect([opened[runs['prior_labels']][0]/'labels.json'])
    check(all(baseline[k]==labels[k] for k in labels.keys() & baseline.keys()),'同一答案的前后判读相反')
    used=set()
    errors={}
    timings={'fp32':fp['timing'],**{e['aliases'][k]:v['timing'] for k,v in report['groups'].items()}}
    for key in names:
        for prompt,ans in zip(ev,answers[key]):
            uid=ptq_review.key(prompt['prompt_sha256'],prompt['label'],ans['answer'])
            used.add(uid)
            ans['correct']=labels[uid]
        for k,field in [('prefill_tps','读入每秒'),('decode_tps','生成每秒'),('first_id_ms','首词编号毫秒')]:
            check(round(timings[key][k],2)==e['results'][key][field],key+' 计时与证据不同 '+k)
        for r in long_rows[key]:
            r['分类']=('答对' if r['correct'] else '出现错误数字' if re.search('[0-9]',r['answer'])
                     else '无数字且自行结束' if r['ended'] else '无数字且到上限')
        errors[long_rows[key][0]['variant']]=dict(Counter(r['分类'] for r in long_rows[key]))
    check(used==labels.keys() and errors==doc['查号失败分类'],'判读覆盖或查号失败分类不符')
    contrasts={key+'__'+new:compare_answers(answers[key],answers[new]) for key in ('fp32',old)}
    fixed=compare_steps(positions[old],positions[new])
    review=read(opened[runs['review']][0]/'summary.json')
    comp=read(opened[runs['comparison']][0]/'summary.json')
    check(contrasts==doc['比较'] and fixed==doc['固定历史']
          and all(all(contrasts[k][name]==value for name,value in review['paired'][k].items()) for k in contrasts)
          and fixed['decode']['diff']==comp['paired'][old+'__'+new]['decode'],'逐题或逐步配对差异不符')
    report.update(fp32=fp,paired=contrasts,positions=fixed,long_classification=errors,
                  additional_labels=len(used-baseline.keys()),input_sha256=doc['输入指纹'],
                  evaluation_sha256=doc['评估题指纹'],runs=runs,controls=e['controls'],
                  calibration=doc['校准样本'],names={tag:names[key] for tag,key in e['aliases'].items()})
    if details is not None:
        details['questions']=[]
        for i,prompt in enumerate(ev):
            row={'题号':i,'类型':prompt['kind'],'语言':prompt['lang'],'输入长度':len(prompt['ids']),
                 '问题':prompt['text'].split('<|im_start|>user\n')[-1].split('<|im_end|>')[0],
                 '标准答案':prompt['label']}
            for key,name in names.items():
                r=answers[key][i]
                row[name+'回答']=r['answer']
                row[name+'答对']=r['correct']
                row[name+'输出长度']=r['output_tokens']
                row[name+'遇到结束符']=r['ended']
            row['相对32条得分变化']=answers[new][i]['correct']-answers[old][i]['correct']
            row['相对FP32得分变化']=answers[new][i]['correct']-answers['fp32'][i]['correct']
            details['questions'].append(row)
        details['positions']=[{'题号':a['index'],'步':a['step'],'阶段':'Decode' if a['step'] else '首预测',
                               'FP32编号':a['fp32_id'],names[old]+'编号':a['board_id'],names[new]+'编号':b['board_id'],
                               names[old]+'一致':a['top1'],names[new]+'一致':b['top1']}
                              for a,b in zip(positions[old],positions[new])]
        details['long']=[dict(版本=names[k],**r) for k in names for r in long_rows[k]]
        details['rounds']=[dict(版本=names[k],计入汇总=int(r['run']!='warm'),**r) for k in names for r in samples[k]]
    print('[PASS] FP32 CPU',fp['run'],f"{fp['timing']['prefill_tps']:.2f}/{fp['timing']['decode_tps']:.2f} token/s",
          '本批判读',len(used),'新增',report['additional_labels'],flush=True)


def write_details(path,details):
    for suffix,rows in details.items():
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with path.with_suffix('.'+suffix+'.csv').open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def explain(f,report,rows):
    fp,old,new=rows
    diff=next(v for key,v in report['paired'].items() if not key.startswith('fp32__'))
    lower,upper=diff['ci95_pp']
    print(f"## {new['版本']} 和同批 {old['版本']} 怎么比\n",file=f)
    print(f"量化前用 {report['calibration']['n']} 条样本确定数值范围。问答用另一批 200 道题。"
          f"对比 32 条校准，{diff['gains']} 题由错变对，{diff['losses']} 题由对变错，"
          f"净变化 {diff['net']:+d} 题，正确率变化 {diff['diff_pp']:+.1f} 个百分点。"
          f"按题重复抽样得到的 95% 区间为 {lower:.1f} 到 {upper:.1f} 个百分点。"
          +('区间包含 0，还不能认定整体改善。' if lower<=0<=upper else '这项结论仅适用于本次样本。'),file=f)
    print(f"\n同一道题的同一答案沿用一次判读。本批共 {report['labels']} 种题目与答案组合，"
          f"其中新增 {report['additional_labels']} 种。固定历史逐步使用 FP32 的前文，未测整段重读。\n",file=f)
    print('| 版本 | 正确率 | 数学 /40 | 代码 /24 | 首预测相同 /200 | 首个编号 ms | 首次输出 ms |',file=f)
    print('|---|---:|---:|---:|---:|---:|---:|',file=f)
    for row in rows:
        print(f"| {row['版本']} | {row['正确率%']:.1f}% | {row['数学/40']} | {row['代码/24']} | "
              f"{row['首预测相同/200'] if row is not fp else '—'} | {row['首个编号毫秒']:.2f} | "
              +('—' if row is fp else f"{row['首次输出毫秒']:.2f}")+' |',file=f)
    print('\n## 分阶段速度和准确度\n',file=f)
    print('每轮读入 128 个 token，再逐个生成 128 步。读入叫 Prefill，生成叫 Decode。'
          '一个 token 是分词器切出的一个片段，表中两列速度单位均为 token/s。\n',file=f)
