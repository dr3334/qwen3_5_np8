"""复算 2048c 的留出质量。严格答案、浮点一致性和固定历史下一词分别计数。"""
import argparse
import hashlib
import json
from math import comb
import re
import statistics
import sys
import unicodedata

from tokenizers import Tokenizer
from bench_context import replay
from bench_stream import write_rows
from build_context import DEFAULT_MODEL
from report_shared import ids
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, existing, read
from runs import metadata


def lines(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def normalize(s):
    # 保留词序、数字、符号和句内标点，不给“解释里出现过答案”算正确。
    text=unicodedata.normalize('NFKC',s).strip().casefold().strip('。.,，!?！？ \t\n')
    return re.sub(r'\s+',' ',text)


def answers(gold,output):
    want,got=map(normalize,(gold,output))
    check(bool(want),'标准答案不能为空')
    # 另报包含率，仅用于识别输出格式变化。英文用词界，数值避免子串命中。
    pattern=re.escape(want)
    if re.match('[0-9a-z]',want):
        pattern=r'(?<![a-z0-9])'+pattern
    if re.search('[0-9a-z]$',want):
        pattern+=r'(?![a-z0-9])'
    return got==want,bool(re.search(pattern,got))


def fixed_inputs(ev,ref):
    rows=[]
    for i,(r,p) in enumerate(zip(ev,ref)):
        check(i==p['index']==r['index'] and len(p['ids'])==len(p['top5']),'浮点序列不全')
        for j,token in enumerate(p['ids']):
            x=r['ids']+p['ids'][:j]
            rows.append(dict(index=i,step=j,prompt=x,top1=token,top5=p['top5'][j]['ids'],
                             margin=p['top5'][j]['margin']))
    return rows


def prompts(ref_id):
    root,_=existing(ref_id,'lfm-reference')
    ev,ref=lines(root/'eval.jsonl'),lines(root/'eval-fp32.jsonl')
    data=fixed_inputs(ev,ref)
    with Experiment(MODEL,'lfm-fixed-prompts',['fp32']) as job:
        job.data.update(precision='FP32',reference=ref_id,tests=len(data),argv=sys.argv)
        (job.out/'fixed.ids').write_text(''.join(' '.join(map(str,r['prompt']))+'\n' for r in data))
        dump(job.out/'target.json',[{k:v for k,v in r.items() if k!='prompt'} for r in data])
        print('FIXED',job.run,len(data),'positions',flush=True)


def stopped(seq):
    # CLI 首 ID 已是 EOS 时某些边界输入仍会进入 Decode。留原日志，质量只评第一个 EOS 之前。
    return seq[:seq.index(7)+1] if 7 in seq else seq


def free_rows(ev,ref,seq,tok,limit=16):
    check(len(ev)==len(ref)==len(seq)==200,'留出集缺题')
    rows=[]
    for i,(r,p,raw) in enumerate(zip(ev,ref,seq)):
        b=stopped(raw)
        e=p['ids']
        check(i==r['index']==p['index'] and 0<len(raw)<=limit and 0<len(e)<=limit and
              (len(b)==limit or b[-1]==7) and (len(e)==limit or e[-1]==7),'生成长度错误')
        answer=tok.decode(b,skip_special_tokens=True)
        em,hit=answers(r['label'],answer)
        n=next((j for j,(x,y) in enumerate(zip(e,b)) if x!=y),min(len(e),len(b)))
        nt=p['top5'][n] if n<len(e) else None
        rows.append(dict(index=i,kind=r['kind'],lang=r['lang'],tokens=len(r['ids']),gold=r['label'],
                         answer=answer,reference=p['text'],exact=int(em),contains=int(hit),
                         first=int(b[0]==e[0]),first5=int(b[0] in p['top5'][0]['ids']),
                         full=int(b==e),common_prefix=n,fp32_first=e[0],board_first=b[0],
                         first_margin=p['top5'][0]['margin'],split_margin=nt['margin'] if nt else None,
                         different_at=None if b==e else n,ended=int(b[-1]==7),
                         after_eos=len(raw)-len(b),output_tokens=len(b),source=r['origin']))
    return rows


def group(rows):
    def one(group):
        return dict(n=len(group),**{k:sum(r[k] for r in group) for k in ('exact','contains','first','first5','full','ended','after_eos')},
                    mean_prefix=statistics.mean(r['common_prefix'] for r in group))
    groups={'all':one(rows)}
    for field in ('lang','kind'):
        for val in sorted({r[field] for r in rows}):
            groups[field+'_'+val]=one([r for r in rows if r[field]==val])
    for name,valid in [('short',lambda r:r['tokens']<=128),('cross',lambda r:r['tokens']>128),
                       ('low_margin',lambda r:r['first_margin']<1),('high_margin',lambda r:r['first_margin']>=1)]:
        chosen=[r for r in rows if valid(r)]
        if chosen:
            groups[name]=one(chosen)
    return groups


def paired(old,new,metric):
    check(len(old)==len(new) and all(x['index']==y['index'] for x,y in zip(old,new)),'配对顺序错误')
    gains=sum(x[metric]<y[metric] for x,y in zip(old,new))
    losses=sum(x[metric]>y[metric] for x,y in zip(old,new))
    n=gains+losses
    p=min(1.,2*sum(comb(n,i) for i in range(min(gains,losses)+1))/(2**n))
    return dict(gains=gains,losses=losses,net=gains-losses,paired_p=p)


def paired_fixed(old,new):
    # 同一道题的多个位置相关。按题配对重采样，不把 2626 个位置当成独立题。
    import numpy as np
    check(len(old)==len(new) and all((x['index'],x['step'])==(y['index'],y['step'])
                                    for x,y in zip(old,new)),'固定历史位置错位')
    n=np.zeros(200,dtype=np.int32)
    delta=np.zeros(200,dtype=np.int32)
    for x,y in zip(old,new):
        n[x['index']]+=1
        delta[x['index']]+=y['top1']-x['top1']
    check(min(n)>0,'固定历史缺题')
    sample=np.random.default_rng(342816).integers(0,len(n),(10000,len(n)))
    diff=delta[sample].sum(1)*100./n[sample].sum(1)
    return dict(net=int(delta.sum()),diff_pp=float(delta.sum()*100/n.sum()),
                ci95_pp=np.quantile(diff,[.025,.975]).tolist(),clusters=len(n),
                better=int(sum(delta>0)),worse=int(sum(delta<0)),same=int(sum(delta==0)))


def verify_board(run):
    root,m=existing(run,'lfm-board-context')
    check(m['device_cleaned'] and m['cache']==2048,'测试平台、容量或板端回收不符')
    check(replay(root,m)[1]==read(root/'summary.json'),'板测日志复算不符')
    build,bm=existing(m['build_run'],'lfm-context')
    check(bm['cache']==m['cache'] and bm['package_sha256']==m['package_sha256'] and
          bm['source_run']==m['source_run'],'设备包来源错误')
    return root,m,read(build/'build.json')


def same_device(other,base):
    for k in ('build_run','package_sha256','board','serial','cpu','powerhal_ms','versions','cache'):
        check(other[k]==base[k],'对照不一致 '+k)


def read_ids(root,m):
    source=root/'evaluation.ids'
    check(m['tests']['evaluation']['sha256']==digest(source),'测试输入变化')
    return ids((root/'evaluation.log').read_text(errors='replace'))


def preflight(a,reference,fixed):
    """先配对所有阶段。编号为空、顺序颠倒或设备包不同时不创建新实验。"""
    check(a.boards and len(set(a.boards))==len(a.boards),'主板测缺失或重复')
    check(all(v is None or len(v)==len(a.boards) for v in (a.teacher,a.forced,a.long_boards))
          and (a.long_reference is None)==(a.long_boards is None),'对照组数量不匹配')
    expected=digest(reference/'eval.ids')
    fixed_hash=hashlib.sha256(''.join(' '.join(map(str,r['prompt']))+'\n'
                                     for r in fixed).encode()).hexdigest() if a.forced else None
    if a.long_reference is not None:
        folder,m=metadata(MODEL,a.long_reference,'lfm-reference')
        check(m['eval_limit']==64 and digest(folder/'eval.ids')==expected,'长输出参考不一致')
    seen=set()
    for i,run in enumerate(a.boards):
        root,m=metadata(MODEL,run,'lfm-board-context')
        _,build=metadata(MODEL,m['build_run'],'lfm-context')
        check(m['full'] and m['cache']==build['cache']==2048 and m['package_sha256']==build['package_sha256']
              and m['source_run']==build['source_run'] and m['device_cleaned']
              and m['tests']['evaluation']['sha256']==expected==digest(root/'evaluation.ids')
              and m['tests']['evaluation']['budget']==15,
              '主板测与评估集或构建不符 '+run)
        name='wiki5'
        if m['source_run']!='original':
            source,q=metadata(MODEL,m['source_run'],'lfm-ptq')
            check(digest(source/'eval.ids')==expected,'校准评估集不匹配 '+run)
            name=(q['calibration']['examples'],q.get('arm') or '')
        check(name not in seen,'对照组重复 '+run)
        seen.add(name)
        for values,kind,budget in [(a.teacher,'lfm-teacher',None),(a.forced,'lfm-board-context',1),
                                    (a.long_boards,'lfm-board-context',63)]:
            if values is None:
                continue
            folder,other=metadata(MODEL,values[i],kind)
            same_device(other,m)
            check(other['device_cleaned'],'对照组未完成设备清理 '+values[i])
            if budget is None:
                check(other['reference']==a.reference and other['board_run']==run
                      and digest(folder/'evaluation.ids')==expected,'诊断编号或输入不匹配')
            else:
                test=other['tests']['evaluation']
                target=expected if budget==63 else fixed_hash
                check(test['budget']==budget and test['sha256']==target==digest(folder/'evaluation.ids'),
                      '对照阶段或输入不符 '+values[i])


def score(a):
    reference,rf=existing(a.reference,'lfm-reference')
    ev,ref=lines(reference/'eval.jsonl'),lines(reference/'eval-fp32.jsonl')
    hist=lines(reference/'cases-fp32.jsonl')
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    check(len(hist)==5 and all(tok.decode(x['ids'])==x['text'] for x in ref+hist),'参考分词器不匹配')
    fixed=fixed_inputs(ev,ref)
    preflight(a,reference,fixed)
    check(len(ev)==200 and all(x['ids']==list(map(int,line.split())) for x,line in
          zip(ev,(reference/'eval.ids').read_text().splitlines())),'题目与分词不符')
    with Experiment(MODEL,'lfm-ptq-comparison',a.boards) as job:
        out=job.out
        job.data.update(argv=sys.argv,reference=a.reference,eval_sha256=digest(reference/'eval.ids'))
        job.data['dependencies']=dict(boards=a.boards,teacher=a.teacher,forced=a.forced,long_boards=a.long_boards)
        metrics={}
        scores={}
        positions_by_model={}
        decodes={}
        teacher_entry=None
        extended={}
        cases={}
        meta={}
        scores['fp32']=free_rows(ev,ref,[p['ids'] for p in ref],tok)
        metrics['fp32']=dict(free=group(scores['fp32']))
        if a.long_reference:
            long_root,lm=existing(a.long_reference,'lfm-reference')
            long=lines(long_root/'eval-fp32.jsonl')
            check(lm['eval_limit']==64 and digest(reference/'eval.jsonl')==digest(long_root/'eval.jsonl')
                  and all(r['ids']==v['ids'][:16] for r,v in zip(ref,long)),
                  '64 输出参考与 16 输出参考前缀不一致')
            extended['fp32']=free_rows(ev,long,[p['ids'] for p in long],tok,64)
            metrics['fp32']['long']=group(extended['fp32'])
            job.data['long_reference']=a.long_reference
        cases['fp32']=[v['text'] for v in hist]
        baseline=None
        for j,b in enumerate(a.boards):
            root,m,build=verify_board(b)
            check(m['full'] and m['tests']['evaluation']['budget']==15 and
                  m['tests']['evaluation']['sha256']==job.data['eval_sha256']==digest(root/'evaluation.ids')
                  and m['tests']['cases']['sha256']==digest(reference/'cases.txt'),'评估条件不同')
            check(m['rounds']>=3 and m['board']== 'Titan 1\nmt6897\nMT8792','板端条件不符')
            name='wiki5'
            if m['source_run']!='original':
                q,ptq=existing(m['source_run'],'lfm-ptq')
                check(digest(q/'eval.ids')==job.data['eval_sha256'],'量化来源评估集不同')
                name='mix'+str(ptq['calibration']['examples'])
                if ptq.get('arm'):
                    name+='_'+ptq['arm']
            check(name not in scores,'重复实验组')
            # 锁定运行库、模板、tokenizer、硬件、图参数；只允许量化模型及配套 embedding 改变。
            invariant=dict(files={k:v for k,v in build['files'].items() if k not in
                           ('prefill.dla','decode.dla','shared.bin','embedding_int16.bin')},
                           flags=build['flags'],board=m['board'],serial=m['serial'],cpu=m['cpu'],
                           powerhal_ms=m['powerhal_ms'],versions=m['versions'])
            if baseline is None:
                baseline=invariant
            check(invariant==baseline,'存在额外运行库或参数差异')
            pred=read_ids(root,m)
            scores[name]=free_rows(ev,ref,pred,tok)
            perf=read(root/'summary.json')
            metrics[name]=dict(free=group(scores[name]),timing=perf['summary'],
                               full_rows=perf['lengths'][-2:])
            cases[name]=[tok.decode(stopped(x)) for x in ids((root/'cases.log').read_text(errors='replace'))]
            check(len(cases[name])==5,'历史题不全')
            meta[name]=dict(board=b,build=m['build_run'],ptq=m['source_run'],device=m['package_sha256'],
                            logs_sha256=digest(root/'manifest.json'))
            if a.teacher:
                # 使用 1t 图逐步更新真实缓存，下一步只喂 FP32 上一位置的 token。
                from ptq_teacher import analyze
                folder,tm=existing(a.teacher[j],'lfm-teacher')
                same_device(tm,m)
                if teacher_entry is None:
                    teacher_entry=tm['entry_sha256']
                check(tm['board_run']==b and tm['reference']==a.reference and
                      digest(folder/'main_teacher')==tm['entry_sha256']==teacher_entry,
                      '诊断入口或对照不一致')
                measured,summary=analyze(folder,tm,verified_inputs=(reference,root,m))
                check(summary==read(folder/'summary.json') and
                      summary['prefill']['top1']==metrics[name]['free']['all']['first'],
                      '真实 Decode 复算失败')
                metrics[name]['teacher']=summary
                decodes[name]=[r for r in measured if r['step']>0]
                meta[name].update(teacher=tm['run'],entry_sha256=teacher_entry)
            if a.long_boards:
                folder,extra,_=verify_board(a.long_boards[j])
                same_device(extra,m)
                check(extra['tests']['evaluation']['budget']==63 and
                      digest(folder/'evaluation.ids')==job.data['eval_sha256'],'64 输出测试条件变化')
                wide=read_ids(folder,extra)
                check(all(stopped(x)==stopped(y[:16]) for x,y in zip(pred,wide)),
                      '重复板测前 16 ID 不一致')
                extended[name]=free_rows(ev,long,wide,tok,64)
                metrics[name]['long']=group(extended[name])
                meta[name]['long_board']=extra['run']
            if a.forced:
                ff,mm,fb=verify_board(a.forced[j])
                same_device(mm,m)
                check(mm['build_run']==m['build_run'] and mm['tests']['evaluation']['budget']==1,
                      '固定历史对照包不匹配')
                prompts=[list(map(int,s.split())) for s in (ff/'evaluation.ids').read_text().splitlines()]
                check(prompts==[r['prompt'] for r in fixed],'固定历史不一致')
                results=read_ids(ff,mm)
                check(len(results)==len(fixed),'固定历史漏测')
                positions=[]
                for pos,(r,tokens) in enumerate(zip(fixed,results)):
                    item=dict(index=r['index'],step=r['step'],margin=r['margin'],fp32_id=r['top1'],
                              board_id=tokens[0],top1=int(tokens[0]==r['top1']),top5=int(tokens[0] in r['top5']))
                    if not r['step']:
                        check(tokens[0]==pred[r['index']][0],'两次空历史首 ID 不同')
                    # 上一行正好命中 FP32 时，其第二个 ID 与本行 Prefill 的历史完全一致。
                    if r['step'] and positions[-1]['top1']:
                        item.update(decode_id=results[pos-1][1],
                                    same_cache=int(results[pos-1][1]==tokens[0]))
                    positions.append(item)
                def count(items):
                    return dict(n=len(items),top1=sum(r['top1'] for r in items),top5=sum(r['top5'] for r in items))
                metrics[name]['fixed']=dict(all=count(positions),
                    after_first=count([r for r in positions if r['step']]),
                    confident=count([r for r in positions if r['margin']>=1]))
                overlaps=[r['same_cache'] for r in positions if 'same_cache' in r]
                metrics[name]['fixed']['decode_vs_reprefill']=dict(n=len(overlaps),same=sum(overlaps))
                positions_by_model[name]=positions
                meta[name].update(forced=mm['run'])
                write_rows(out/(name+'-fixed.csv'),positions)
        paired_scores={}
        names=[n for n in scores if n!='fp32']
        for i,left in enumerate(names):
            for right in names[i+1:]:
                paired_scores[left+'__'+right]={k:paired(scores[left],scores[right],k)
                                                for k in ('first','full','exact','contains')}
                result=paired_scores[left+'__'+right]
                if extended:
                    result['long']={k:paired(extended[left],extended[right],k) for k in ('full','exact','contains')}
                if positions_by_model:
                    result['fixed']=paired_fixed(positions_by_model[left],positions_by_model[right])
                if decodes:
                    result['decode']=paired_fixed(decodes[left],decodes[right])
        for name,rows in scores.items():
            write_rows(out/(name+'.csv'),rows)
            print(name,metrics[name]['free']['all'],metrics[name].get('fixed',{}),flush=True)
        for name,rows in extended.items():
            write_rows(out/(name+'-long.csv'),rows)
            print(name,'64',metrics[name]['long']['all'],flush=True)
        write_rows(out/'summary.csv',[dict(variant=k,limit=limit,group=tag,**row) for k,v in metrics.items()
                       for key,limit in [('free',16),('long',64)] for tag,row in v.get(key,{}).items()])
        if a.forced:
            write_rows(out/'fixed.csv',[dict(variant=k,group=tag,**row) for k,v in metrics.items()
                                        for tag,row in v.get('fixed',{}).items()])
        if a.teacher:
            write_rows(out/'teacher.csv',[dict(variant=k,group=tag,**row) for k,v in metrics.items()
                                          for tag,row in v.get('teacher',{}).items()])
        write_rows(out/'speed.csv',[dict(variant=k,**v['timing']) for k,v in metrics.items() if 'timing' in v])
        dump(out/'summary.json',dict(reference=a.reference,metrics=metrics,paired=paired_scores,
                                     sources=meta,cases=cases,controls=baseline,long_reference=a.long_reference))
        print('SCORE',job.run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',nargs='?')
    p.add_argument('boards',nargs='*')
    p.add_argument('--registered',help='自动配对已登记的实验组，例如 ptq2048 或 hessian2048')
    p.add_argument('--prompts',action='store_true')
    p.add_argument('--forced',nargs='+')
    p.add_argument('--teacher',nargs='+',help='按主板测顺序传入固定历史的 1t Decode 实验编号')
    p.add_argument('--long-reference')
    p.add_argument('--long-boards',nargs='+')
    args=p.parse_args()
    if args.registered is not None:
        check(args.reference is None and not args.boards and not args.prompts and
              all(v is None for v in (args.teacher,args.long_reference,args.long_boards,args.forced)),
              '不能同时指定登记方案和手工编号')
        from ptq_registry import resolve
        evidence,index,selected=resolve(args.registered)
        args.reference=evidence['high_precision']
        args.long_reference=index['long_reference']
        for option,field in [('boards','board'),('teacher','teacher'),('forced','forced'),('long_boards','long_board')]:
            values=[g.get(field) for g in selected.values()]
            check(all(values) or (field=='forced' and not any(values)),option+' 对照来源不完整')
            setattr(args,option,values if all(values) else None)
    check(args.reference,'缺少参考实验或 --registered')
    if args.prompts:
        prompts(args.reference)
    else:
        check(args.boards and all(not runs or len(runs)==len(args.boards)
                                 for runs in (args.forced,args.teacher)),'缺少对照')
        check(bool(args.long_reference)==bool(args.long_boards) and
              (not args.long_boards or len(args.long_boards)==len(args.boards)),'缺少 64 输出对照')
        score(args)
