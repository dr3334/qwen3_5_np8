"""独立原文续写测试。每篇用四种输入长度预测同一段 64 token，统计实际原文命中率与 FP32 一致率。"""
import argparse
import json
from pathlib import Path
import random
import re
import sys

from tokenizers import Tokenizer

from bench_context import Board, install, package
from bench_stream import write_rows
from build_context import DEFAULT_MODEL, S
from recalibrate import CORPUS
from score_ptq import ids, lines
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, existing, read

LENGTHS=(128,512,1024,1984)
SEED=2048342
COUNT=8
WIDTH=64


def inputs(job):
    # 重建抽样索引。排除两个长校准集、其短版与问答集用过的文章，原始文本不入库。
    sys.path.insert(0,str(S))
    from lfm_corpus import build, SOURCES
    excluded=set()
    signatures={}
    for n in (32,256):
        folder=job.work/str(n)
        folder.mkdir()
        build(CORPUS,folder,n,True)
        for f in ('mix-index.jsonl','eval.jsonl'):
            excluded.update(r['origin'] for r in lines(folder/f))
        for row in read(folder/'extension.json'):
            excluded.update(row['added_articles'])
        signatures[str(n)]=read(folder/'corpus.json')['sha256']
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    check(tok.get_vocab_size()==64402,'词表错误')
    rng=random.Random(SEED)
    used=set()
    rows=[]
    for lang,(_,expected) in SOURCES.items():
        path=CORPUS/(lang+'.train.json')
        check(digest(path)==expected,'语料文件改变')
        articles=read(path)['data']
        rng.shuffle(articles)
        for i in range(COUNT):
            docs=[]
            names=[]
            size=0
            while size<2047:
                a=articles.pop()
                name=lang+':'+a['title']
                if name in excluded or name in used:
                    continue
                text='\n\n'.join(p['context'].strip() for p in a['paragraphs'])
                if '<|' in text or '�' in text:
                    continue
                words=tok.encode(text,add_special_tokens=False).ids
                # 目标和短窗口的有效内容都在最后一篇文章中。短篇不足时只从前方拼入其他文章。
                if len(words)<256:
                    continue
                used.add(name)
                docs.insert(0,text)
                names.insert(0,name)
                size+=len(words)
            seq=tok.encode('\n\n'.join(docs),add_special_tokens=False).ids[-2047:]
            check(len(seq)==2047 and not ({0,1,7}&set(seq)),'原文出现特殊 ID 或长度不足')
            rows.append(dict(index=len(rows),lang=lang,articles=names,tokens=seq))
    check(not used.intersection(excluded) and len({tuple(r['tokens'][-WIDTH:]) for r in rows})==len(rows),
          '原文校验集有重复')
    job.data.update(seed=SEED,articles=len(used),corpora=signatures,tokenizer_sha256=digest(DEFAULT_MODEL/'tokenizer.json'))
    (job.out/'passages.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    requests=expand(job.out)
    for name,key in [('evaluation','prompt'),('history','history')]:
        (job.out/(name+'.ids')).write_text(''.join(' '.join(map(str,r[key]))+'\n' for r in requests))


def expand(root):
    rows=lines(root/'passages.jsonl')
    check(len(rows)==COUNT*2 and all(r['index']==i and len(r['tokens'])==2047 for i,r in enumerate(rows)),'篇数不符')
    result=[]
    for r in rows:
        target=r['tokens'][-WIDTH:]
        for n in LENGTHS:
            prompt=[1]+r['tokens'][-WIDTH-n+1:-WIDTH]
            check(len(prompt)==n and n+WIDTH<=2048,'超窗')
            result.append(dict(index=r['index'],lang=r['lang'],length=n,prompt=prompt,
                               history=target[:-1],target=target))
    return result


def floating(root):
    import torch
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL,local_files_only=True,
                                              dtype=torch.float32,attn_implementation='eager').eval()
    with torch.inference_mode(), (root/'fp32.jsonl').open('x') as out:
        for i,r in enumerate(expand(root)):
            x=torch.tensor([r['prompt']+r['history']])
            logits=model(input_ids=x,logits_to_keep=WIDTH,use_cache=False).logits[0,:,:64402]
            check(list(logits.shape)==[WIDTH,64402] and torch.isfinite(logits).all().item(),'参考异常')
            pred=logits.argmax(-1).tolist()
            print(json.dumps(dict(index=r['index'],length=r['length'],ids=pred)),file=out,flush=True)
            if i%16==15:
                print('FP32',i+1,flush=True)


def analyze(ref,folder=None):
    rows=expand(ref)
    fp=lines(ref/'fp32.jsonl')
    for name,key in [('evaluation','prompt'),('history','history')]:
        check((ref/(name+'.ids')).read_text()==''.join(' '.join(map(str,r[key]))+'\n' for r in rows),
              '原文 ID 与测试输入不同')
    if folder:
        text=(folder/'natural.log').read_text(errors='replace')
        seq=ids(text)
        for pattern,expected in [(r'Num prompt tokens: (\d+)',[r['length'] for r in rows]),
                                 (r'LFM_TEACHER prefix=(\d+)',[WIDTH-1]*len(rows)),
                                 (r'LFM_DECODE steps=(\d+)',[WIDTH-1]*len(rows))]:
            check(list(map(int,re.findall(pattern,text)))==expected,'实际执行不完整 '+pattern)
        handles=re.findall(r'LFM_HAL handle=(\d+) ms=30000',text)
        check(handles and handles==re.findall(r'LFM_RELEASE handle=(\d+)',text)
              and len(handles)==text.count('LFM_WINDOW renew=1') and 'ERROR ' not in text
              and 'FATAL' not in text,'设备运行异常')
    else:
        seq=[f['ids'] for f in fp]
    check(len(fp)==len(seq)==len(rows),'缺少预测')
    detail=[]
    for r,p,y in zip(rows,fp,seq):
        check((p['index'],p['length'])==(r['index'],r['length']) and len(p['ids'])==len(y)==WIDTH
              and all(0<=t<64402 for t in y),'输出 ID 顺序或范围错误')
        def hits(gold):
            return sum(v==t for v,t in zip(y,gold))
        detail.append(dict(index=r['index'],lang=r['lang'],length=r['length'],n=WIDTH,
                           correct=hits(r['target']),same=hits(p['ids']),first=int(y[0]==r['target'][0]),
                           decode=hits(r['target'])-int(y[0]==r['target'][0])))
    def stats(group):
        return {k:sum(r[k] for r in group) for k in ('n','correct','same','first','decode')}
    result={'all':stats(detail)}
    for k in ('lang','length'):
        for tag in sorted({r[k] for r in detail}):
            result[str(tag)]=stats([r for r in detail if r[k]==tag])
    return detail,result


def execute(a):
    if a.replay is not None:
        root,m=existing(a.replay,'lfm-natural')
        ref=existing(m['reference'],'lfm-natural')[0] if m.get('reference') else root
        check(analyze(ref,None if ref==root else root)[1]==read(root/'summary.json'),'原文复算失败')
        print('PASS',a.replay)
        return
    if a.reference is not None:
        ref,rm=existing(a.reference,'lfm-natural')
        pkg,info=package(a.build)
        path,entry=existing(a.entry,'lfm-teacher')
        check(rm['precision']=='FP32' and info['cache']==entry['cache']==2048 and
              digest(path/'main_teacher')==entry['entry_sha256'] and
              rm['registered_weights']==entry['registered_weights'],'参考、权重、入口或窗口不符')
    with Experiment(MODEL,'lfm-natural',[a.build or 'fp32'],heavy=not a.reference) as job:
        job.data.update(argv=sys.argv,reference=a.reference,build_run=a.build,lengths=LENGTHS,tokens=WIDTH)
        if not a.reference:
            job.data.update(precision='FP32')
            check(digest(DEFAULT_MODEL/'model.safetensors')==
                  job.data['registered_weights']['models/LFM2.5-230M/model.safetensors'],'原权重改变')
            inputs(job)
            job.command('fp32',[sys.executable,Path(__file__).resolve(),'--worker',job.out],
                        dict(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                             HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),in_work=True)
            detail,summary=analyze(job.out)
        else:
            check(rm['registered_weights']==job.data['registered_weights'],'已登记权重不符')
            job.data['entry_source']=a.entry
            job.data.update(entry_sha256=entry['entry_sha256'],package_sha256=info['manifest_sha256'],
                            source_run=info['source'],cache=info['cache'])
            job.acquire_board()
            with Board(job,entry['serial']) as b:
                job.save()
                install(b,pkg,info)
                for p in (path/'main_teacher',ref/'evaluation.ids',ref/'history.ids'):
                    b.push(p,p.name)
                b.shell(f'cd {b.remote} && chmod u+x main_teacher && LD_LIBRARY_PATH=$PWD taskset f0 '
                        f'./main_teacher config.yaml -i evaluation.ids --one-prompt-per-line --read-tokens -m {WIDTH-1} 2>&1',
                        log='natural.log',timeout=1200)
            detail,summary=analyze(ref,job.out)
        write_rows(job.out/'passages.csv',detail)
        dump(job.out/'summary.json',summary)
        job.checkpoint('analyzed',positions=summary['all']['n'])
        print('NATURAL',job.run,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=Path)
    p.add_argument('--reference')
    p.add_argument('--entry')
    p.add_argument('--build')
    p.add_argument('--replay')
    args=p.parse_args()
    if args.worker:
        floating(args.worker)
    else:
        supplied=[args.reference,args.entry,args.build]
        check(all(v is None for v in supplied) or (all(supplied) and args.replay is None),
              '需同时给参考、诊断入口和构建编号，且不能与回放混用')
        execute(args)
