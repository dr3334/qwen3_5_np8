"""只读验收 LFM2.5 2048c W4A16。显式 --device 才在独立目录实测一个版本。"""
import argparse
import csv
from pathlib import Path
import os
import sys

from tokenizers import Tokenizer

import bench_context
from build_np8_fast import ports
from build_context import DEFAULT_MODEL
from shared_np8 import check, digest
from stream_job import MODEL, read
from experiment import locations, verify_archive
from ptq_registry import ROLES, VERSIONS, dataset, resolve
from release816 import PTQ, inventory
from runs import metadata
import ptq_longcheck
import ptq_natural
import ptq_review
import ptq_teacher
from recover_board import device_proof
from score_ptq import fixed_inputs, free_rows, group, ids, lines, read_ids, same_device, stopped


def verify_build(tag,package=None,*,checked=False,batch=None):
    # 对照包也从同一批次的证据中查找，不能通过同名的历史包反查板测。
    batch=batch or tag
    evidence,_,selected=dataset(batch)
    src=selected[tag]
    alias=evidence['aliases'][tag]
    run=src['build']
    folder,meta=metadata(MODEL,run,'lfm-context',pin=evidence['runs'][run]['manifest_sha256'])
    if not checked:
        verify_archive(folder,meta)
    build=read(folder/'build.json')
    package=package or inventory(MODEL,batch,role=tag)
    control=evidence['controls']
    check(build['run']==run and build['cache']==meta['cache']==2048 and meta['versions']==VERSIONS and
          build['source']==meta['source_run']==src['ptq'] and meta['precision']=='W4A16' and
          meta['package_sha256']==build['manifest_sha256']==src['device']==package['manifest_sha256'],
          tag+' 构建来源、版本或容量不符')
    files=build['files']
    check(files==package['files'] and all(meta['artifacts']['device/'+n]==v for n,v in files.items())
          and build['flags']==control['flags']==meta['flags'] and
          set(files)==set(control['files'])|{'prefill.dla','decode.dla','shared.bin','embedding_int16.bin'}
          and all(files[k]==v for k,v in control['files'].items()),tag+' CLI、运行库、图文件或参数变化')
    graphs=build['graphs']
    check(graphs==meta['graphs'] and set(graphs)=={'prefill','decode'} and
          all(graphs['prefill'][k]==graphs['decode'][k] for k in ('cache_sha256','w4_sha256')),
          tag+' 读入与生成图的 W4 权重或缓存量化参数不同')
    for key,t in (('prefill',128),('decode',1)):
        graph=graphs[key]
        plan=(folder/'logs'/(key+'.log')).read_text()
        report=(folder/'logs'/(key+'-ports.log')).read_text()
        check(graph['tokens']==t and graph['steps']==1 and graph['w4']==83 and graph['method']=='group'
              and graph['compact'] and graph['select'] and plan.count('has 1 Execution Step(s)')==1
              and plan.count('Target: MDLA_5_0')==1 and plan.count('ArgMaxLayer')==2
              and ports(report,(folder/'device/shared.bin').stat().st_size,t,cache=2048)==graph['ports'],
              f'{tag}/{key} 静态图、MDLA 执行计划或端口不符')
    if src['ptq']!='original':
        rid=src['ptq']
        qroot,q=metadata(MODEL,rid,'lfm-ptq',pin=evidence['runs'][rid]['manifest_sha256'])
        if not checked:
            verify_archive(qroot,q)
        cal=read(qroot/'calibration.json')
        row=evidence['results'][alias]
        expected='mix'+str(cal['examples'])+('_'+q['arm'] if q.get('arm') else '')
        check(expected==alias and cal==q['calibration'] and cal['examples']==row['校准条数']
              and cal['tokens']==row['校准长度'] and cal['max']==row['最长'] and
              cal['batches']==2*cal['examples'] and len(meta['quant'])==15 and
              all(q['artifacts']['quant/llm/'+n]==h for n,h in meta['quant'].items())
              and q['artifacts']['quant/llm/embedding_int16.bin']==files['embedding_int16.bin'],
              tag+' 校准材料、分层量化图或配套词嵌入不符')
    print('[PASS]',tag,'2048c 128t/1t MDLA × 1，83 组 W4，CLI 与缓存一致',flush=True)
    return build


def benchmark(folder,m,samples=None):
    """复算预热、正式 10 轮及长短边界。性能只使用正式轮次的有效位置和阶段耗时。"""
    tests=m['tests']
    names=[f'timed-{i:02}' for i in range(1,11)]
    check(m['full'] and m['rounds']==10 and set(tests)=={'warm',*names,'boundary','near','full','cases','evaluation'}
          and tests['boundary']['lengths']==[1,127,128,129,255,256,257]
          and tests['near']['lengths']==[2047] and tests['full']['lengths']==[2048],
          '缺少预热、10 轮计时、边界或满窗样本')
    warm=ids((folder/'warm.log').read_text(errors='replace'))
    for name in names:
        check(tests[name]==tests['warm'] and tests[name]['lengths']==[128] and
              ids((folder/(name+'.log')).read_text(errors='replace'))==warm,'输入或生成序列不稳定 '+name)
    rows,summary=bench_context.replay(folder,m)
    t=summary['summary']
    check(t['rounds']==10 and t['steps']==t['tokens']==1280 and
          [(r['run'],r['decode_steps']) for r in rows if r['run'] in ('near','full')]==[('near',1),('full',0)]
          and summary==read(folder/'summary.json'),'速度、解码步数或满窗行为变化')
    if samples is not None:
        samples.extend(r for r in rows if r['run']=='warm' or r['run'].startswith('timed-'))
    return t


def grade(ev,wide,labels):
    marks=[labels[ptq_review.key(e['prompt_sha256'],e['label'],r['answer'])] for e,r in zip(ev,wide)]
    check(len(marks)==200,'留出题数不符')
    scores={'答对':sum(marks)}
    for key,field,want in [('中文','lang','zh'),('英文','lang','en'),('数学','kind','math'),('代码','kind','code')]:
        scores[key]=sum(m for m,r in zip(marks,wide) if r[field]==want)
    scores['阅读']=sum(m for m,r in zip(marks,wide) if r['source']!='authored')
    return scores


def check_counts(summary,record):
    first,step,all_steps=(summary[k] for k in ('prefill','decode','all'))
    check(first['n']==200 and step['n']==record['解码总数']==2426 and
          all_steps['n']==first['n']+step['n']==2626 and
          all_steps['top1']==first['top1']+step['top1'] and
          step['top1']==record['解码相同'] and first['top1']==record['首词相同'],
          '解码统计不符，200 个首预测必须单列')


def check_reading(ref,base,summary):
    actual=ptq_natural.analyze(ref,base)[1]
    check(actual==summary and actual['all']['n']==4096 and
          all(actual[str(n)]['n']==1024 for n in ptq_natural.LENGTHS),'原文预测统计不符')
    return actual['all']['correct']


def run_suite(variant,details=None):
    e,index,selected=resolve(variant)
    paired='pair_evidence' in e
    answers,positions,samples,long_rows={},{},{},{}
    # 一次复算内每份已固定的归档只验证一次。不会在不同任务间复用文件验证结果。
    pins={**e['runs'],**index['extra']}
    opened={}
    def archive(run):
        if run not in opened:
            rec=pins[run]
            folder,m=metadata(MODEL,run,rec['kind'],pin=rec['manifest_sha256'])
            verify_archive(folder,m)
            opened[run]=(folder,m)
        return opened[run]
    def folder(run):
        return archive(run)[0]
    if variant=='ptq2048' or paired:
        for run in pins:
            archive(run)
    ref=folder(e['high_precision'])
    longer=folder(index['long_reference'])
    probe=folder(index['probe'])
    natural=folder(e['results']['fp32']['原文测试编号'])
    comparison,cm=archive(e['comparison'])
    comp=read(comparison/'summary.json')
    review,review_meta=archive(e['review'])
    labels=ptq_review.collect([review/'labels.json'])
    score=read(review/'summary.json')
    retrieval,lm=archive(e['retrieval'])
    order=read(retrieval/'summary.json')
    check(cm['long_reference']==index['long_reference'] and lm['reference']==index['probe']
          and score['comparison']==e['comparison'] and comp['reference']==e['high_precision']
          and score['labels_sha256']==digest(review/'labels.json')==e['labels_sha256'] and
          comp['controls']==e['controls'] and len(labels)==review_meta['labels']==index.get('labels',880),'参考记录、判读或对照条件不一致')
    ev,fp,long_fp=lines(ref/'eval.jsonl'),lines(ref/'eval-fp32.jsonl'),lines(longer/'eval-fp32.jsonl')
    prompts=ref/'eval.ids'
    check(digest(prompts)==digest(longer/'eval.ids') and digest(ref/'eval.jsonl')==digest(longer/'eval.jsonl')
          and len(ev)==len(fp)==len(long_fp)==200 and all(a['ids']==b['ids'][:16] for a,b in zip(fp,long_fp)),
          '问答参考前缀或输入不一致')
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    orders=lines(probe/'eval.jsonl')
    reference=lines(probe/'eval-fp32.jsonl')
    check(orders==list(ptq_longcheck.tasks(tok)) and len(reference)==24,'长文题目改变')
    fixed=fixed_inputs(ev,fp)
    check(len(fixed)==2626,'固定历史位置数不符')
    if 'fixed' in index:
        fixed_file=folder(index['fixed'])/'fixed.ids'
        check([r['prompt'] for r in fixed]==[list(map(int,s.split()))
              for s in fixed_file.read_text().splitlines()],'固定历史与浮点参考不同')
    def quality(key,short_seq,wide_seq,order_run,order_seq,natural_hits):
        raw=free_rows(ev,fp,short_seq,tok)
        wide=free_rows(ev,long_fp,wide_seq,tok,64)
        check(all(stopped(x)==stopped(y[:16]) for x,y in zip(short_seq,wide_seq)),key+' 重复输入前缀不同')
        q=grade(ev,wide,labels)
        long_rows[key],bands=ptq_longcheck.assess(order_run,order_seq,orders,reference,tok)
        if paired:
            answers[key]=wide
            for r,seq in zip(long_rows[key],order_seq):
                r.update(ended=int(7 in seq),output_tokens=len(stopped(seq)))
        check(bands==order[order_run] and bands['2032']['n']==6 and
              score['metrics'][key]['all']==dict(n=200,correct=q['答对']),key+' 判读或检索不符')
        g=comp['metrics'][key]
        check(group(raw)==g['free'] and group(wide)==g['long'],key+' 自由生成统计不符')
        q.update(首词相同=g['free']['all']['first'],整段相同=g['long']['all']['full'],
                 短答案匹配=g['long']['all']['exact'],检索=bands['0']['correct'],
                 近满窗=bands['2032']['correct'],原文命中=natural_hits)
        check(all(e['results'][key][k]==v for k,v in q.items() if not paired or k in e['results'][key]),
              key+' 报告分数与原始回答不符')
        return q
    fp_score=quality('fp32',[r['ids'] for r in fp],[r['ids'] for r in long_fp],'fp32',
                     [r['ids'] for r in reference],check_reading(natural,None,read(natural/'summary.json')))
    results={}
    for tag,src in selected.items():
        key=e['aliases'][tag]
        print('[CHECK]',tag,src['build'],flush=True)
        row=e['results'][key]
        check(comp['sources'][key]=={k:v for k,v in src.items() if k not in ('retrieval','natural')},
              tag+' 评估记录与版本不符')
        sources={k:archive(src[k]) for k in ROLES if k in src and src[k]!='original'}
        build=verify_build(tag,checked=True,batch=variant if paired else tag)
        main,m=sources['board']
        for field in ('board','cpu','serial','powerhal_ms','versions'):
            check(m[field]==e['controls'][field],tag+' 硬件或运行条件不一致 '+field)
        for role in ('board','forced','long_board','retrieval','teacher','natural'):
            if role=='forced' and role not in sources:
                continue
            path,other=sources[role]
            same_device(other,m)
            device_proof(path,other,build)
        def read_eval(role,budget,inputs):
            path,meta=sources[role]
            check(meta['tests']['evaluation']['budget']==budget and
                  digest(path/'evaluation.ids')==digest(inputs),tag+' 输入不同 '+role)
            if role!='board':
                check(bench_context.replay(path,meta)[1]==read(path/'summary.json'),tag+' 日志复算失败 '+role)
            return read_ids(path,meta)
        timing=benchmark(main,m,samples.setdefault(key,[]))
        metrics=comp['metrics'][key]
        check(timing==metrics['timing'] and all(round(timing[field],2)==row[label] for field,label in
              [('prefill_tps','读入每秒'),('decode_tps','生成每秒'),('first_output_ms','首段毫秒')]),
              tag+' 实测时间与登记表不一致')
        short=read_eval('board',15,prompts)
        wide=read_eval('long_board',63,prompts)
        order_seq=read_eval('retrieval',15,probe/'eval.ids')
        reread=None
        if 'forced' in sources:
            repeated=read_eval('forced',1,fixed_file)
            check(len(repeated)==len(fixed) and sum(s[0]==r['top1'] for s,r in zip(repeated,fixed))==
                  row['重读相同']==metrics['fixed']['all']['top1'],tag+' 重新读入历史的对照不符')
            reread=dict(n=len(repeated),top1=row['重读相同'])
        teacher,tm=sources['teacher']
        nat,nm=sources['natural']
        check(nm['reference']==natural.name and digest(teacher/'main_teacher')==tm['entry_sha256']==
              nm['entry_sha256']==src['entry_sha256'],tag+' 诊断入口或原文来源不同')
        for path,meta,inputs in ((teacher,tm,teacher),(nat,nm,natural)):
            adb=(path/'adb.log').read_text()
            for name in ('evaluation.ids','history.ids'):
                check(digest(inputs/name)+'  '+meta['remote']+'/'+name in adb,tag+' 设备输入变化 '+name)
        positions[key],counts=ptq_teacher.analyze(teacher,tm,verified_inputs=(ref,main,m))
        check(counts==read(teacher/'summary.json')==metrics['teacher'],tag+' 真实解码日志与登记值不同')
        check_counts(counts,row)
        hits=check_reading(natural,nat,read(nat/'summary.json'))
        stats=quality(key,short,wide,src['retrieval'],order_seq,hits)
        results[tag]=dict(sources=src,quality=stats,teacher=counts,timing=timing,
                          reread=reread)
        print(f"[PASS] {tag} 答对 {stats['答对']}/200 解码 {counts['decode']['top1']}/2426 "
              f"长文 {stats['检索']}/24 近满窗 {stats['近满窗']}/6 原文 {hits}/4096 "
              f"读入 {timing['prefill_tps']:.2f} 生成 {timing['decode_tps']:.2f} token/s",flush=True)
    report=dict(mode='offline',cache=2048,versions=VERSIONS,reference=fp_score,groups=results,
                reference_run=ref.name,natural_reference=natural.name,labels_sha256=e['labels_sha256'],
                verified_manifests={k:pins[k]['manifest_sha256'] for k in opened},
                artifacts=sum(len(m['artifacts']) for _,m in opened.values()),labels=len(labels),
                review=e['review'],comparison=e['comparison'],retrieval=e['retrieval'])

    if paired:
        from ptq_pair import compare
        compare(report,e,opened,ev,answers,positions,samples,long_rows,labels,details)
    return report


def live(tag,serial):
    check(tag in PTQ,'只允许单个登记设备包上板')
    e,_,groups=resolve(tag)
    group=groups[tag]
    check(serial==e['controls']['serial'],'与目标 Titan 1 串号不符')
    verify_build(tag)
    previous,meta=metadata(MODEL,group['board'],'lfm-board-context')
    verify_archive(previous,meta)
    args=argparse.Namespace(build=group['build'],serial=serial,rounds=10,full=True,
                            eval_only=False,prompts=previous/'evaluation.ids',steps=15)
    current=bench_context.run(args)
    folder,m=metadata(MODEL,current,'lfm-board-context')
    verify_archive(folder,m)
    same_device(m,meta)
    device_proof(folder,m,read(locations(MODEL,m['build_run'])[0]/'build.json'))
    timing=benchmark(folder,m)
    for name in m['tests']:
        check(ids((folder/(name+'.log')).read_text(errors='replace'))==
              ids((previous/(name+'.log')).read_text(errors='replace')),name+' 实测生成序列发生变化')
    result=dict(variant=tag,serial=serial,run=current,manifest_sha256=m['package_sha256'],
                timing=timing,cleaned=m['device_cleaned'],compared_to=group['board'])
    if os.environ.get('NP8_BOARD_OUT'):
        save(Path(os.environ['NP8_BOARD_OUT'])/'device2048.json',result)
    print('[DEVICE PASS]',tag,current,timing,flush=True)


def save(path,value):
    from study import encode
    with path.open('x') as f:
        f.write(encode(value))


def tables(path,report):
    """只使用本次通过复算的字段。相同编号即使又有新实验也应生成相同表格。"""
    check(report['mode']=='offline' and report['groups'],'只能导出已复算的 2048c 结果')
    rows=[]
    fp=report.get('fp32',{})
    ref=dict(quality=report['reference'],timing=fp.get('timing',{}),sources={'board':fp.get('run')})
    for name,item in [('FP32',ref),*report['groups'].items()]:
        q=item['quality']
        timing=item.get('timing',{})
        src=item.get('sources',{})
        row={'版本':report.get('names',{}).get(name,name),'答对/200':q['答对'],'解码相同/2426':item.get('teacher',{}).get('decode',{}).get('top1'),
             '原文命中/4096':q['原文命中'],'长文/24':q['检索'],'近满窗/6':q['近满窗']}
        for label,key in [('读入片段/秒','prefill_tps'),('生成片段/秒','decode_tps'),
                          ('计时轮数','rounds'),('累计读入片段','tokens'),('累计生成步数','steps'),
                          ('加载毫秒','init_ms'),('读入毫秒','prefill_ms'),('首个编号毫秒','first_id_ms'),
                          ('首次输出毫秒','first_output_ms'),('切换毫秒','switch_ms'),('生成毫秒','decode_ms'),
                          ('首次生成步毫秒','first_step_ms')]:
            row[label]=round(timing[key],4) if key in timing else None
        row['平台']='WSL CPU' if name=='FP32' else 'Titan 1 · CLI 1.9.2 · MDLA 5.0'
        row['正确率%']=q['答对']/2
        row['首预测相同/200']=item.get('teacher',{}).get('prefill',{}).get('top1')
        for label,field in [('中文/100','中文'),('英文/100','英文'),('数学/40','数学'),('代码/24','代码'),
                            ('阅读/96','阅读'),('整段相同/200','整段相同')]:
            row[label]=q.get(field)
        row['整段相同/200']=None if name=='FP32' else row['整段相同/200']
        row['CPU一次加载毫秒']=fp.get('environment',{}).get('load_ms') if name=='FP32' else None
        row['重读相同/2626']=(item.get('reread') or {}).get('top1')
        row['登记名']=name
        row.update(构建编号=src.get('build'),计时编号=src.get('board'),逐步预测编号=src.get('teacher'),
                   长文编号=src.get('retrieval'),原文编号=src.get('natural',report['natural_reference']))
        rows.append(row)
    with path.with_suffix('.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys=list(rows[0])[:8]
    with path.with_suffix('.md').open('x',encoding='utf-8') as f:
        print('# LFM2.5-230M 2048c 离线复算\n',file=f)
        print('本次未上板。FP32 是电脑 CPU 的高精度参考。量化版使用 Titan 1 的历史记录，沿用已有问答判读。\n',file=f)
        if fp:
            from ptq_pair import explain
            explain(f,report,rows)
        print('| '+' | '.join(keys)+' |',file=f)
        print('|---'+'|---:'*(len(keys)-1)+'|',file=f)
        for row in rows:
            print('| '+' | '.join('—' if row[k] is None else str(row[k]) for k in keys)+' |',file=f)
        print('\n解码相同指复用缓存后与参考模型选出相同片段的次数。200 个首预测另计。',file=f)
        print('每组预热后计时 10 轮。速度按总片段数除以阶段总秒数计算。CSV 中的阶段耗时为每轮均值，首次输出包含读入。',file=f)
        if fp:
            print('电脑的模型加载只测了一次。空白项表示未采集或不适用。两种硬件的速度不能用来推算量化加速倍数。',file=f)
            print('\n明细文件中 questions 为 200 题回答，positions 为固定历史逐位置，long 为长文查号，rounds 为逐轮计时。',file=f)
        print(f"\n已核验 {len(report['verified_manifests'])} 份清单和 {report['artifacts']} 个文件。"
              f"综合评分编号为 `{report['comparison']}`，原文参考编号为 `{report['natural_reference']}`。",file=f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=[*PTQ,'ptq2048'],default='ptq2048')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--output',type=Path)
    mode.add_argument('--device',metavar='SERIAL')
    p.add_argument('--tables',action='store_true',help='在新建的 JSON 旁同步输出 CSV 和 Markdown')
    args=p.parse_args()
    if args.tables and (not args.output or args.output.suffix!='.json'):
        p.error('--tables 需要 --output 指定新的 .json 文件')
    if args.device is not None:
        live(args.variant,args.device)
    else:
        details={}
        result=run_suite(args.variant,details)
        if args.output:
            save(args.output,result)
            if args.tables:
                tables(args.output,result)
                if details:
                    from ptq_pair import write_details
                    write_details(args.output,details)
        print('[OFFLINE PASS]',len(result['verified_manifests']),'份清单',result['artifacts'],'个文件')
