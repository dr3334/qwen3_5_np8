"""2048c 的额外长输入探针。固定六组标签和编号，改变材料长度与信息位置，独立于主留出集。"""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
import sys

from tokenizers import Tokenizer
from bench_stream import write_rows
from build_context import DEFAULT_MODEL
from lfm_reference import calculate
from score_ptq import lines, read_ids, stopped, verify_board
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, STREAM, existing
from runs import metadata


def tasks(tok):
    def encode(text):
        return tok.encode(text,add_special_tokens=False).ids
    names=['海棠','青松','茉莉','Pine','Willow','Ginkgo']
    codes=['318','457','682','923','564','791']
    for n in (512,1024,1536,2032):
        for i,(name,code) in enumerate(zip(names,codes)):
            rng=random.Random(342816+i)
            zh=i<3
            vocab=(['胡桃','樱桃','椰子','榛子','橘子','杏仁','葡萄','香蕉','苹果','松子'] if zh else
                   ['Walnut','Cherry','Coconut','Hazel','Orange','Almond','Grape','Banana','Apple','Kiwi'])
            def record(label,number):
                return f'{label}的订单号是{number}。\n' if zh else f'The order number for {label} is {number}.\n'
            head='<|startoftext|><|im_start|>user\n'
            head+=('请根据下列记录查订单号。\n' if zh else 'Look up an order number in these records.\n')
            end=(f'请只写出{name}的三位订单号。' if zh else
                 f'What is the order number for {name}? Reply with three digits only.')
            end+='<|im_end|>\n<|im_start|>assistant\n'
            target=record(name,code)
            block=[]
            count=len(encode(head+target+end))
            nums=[str(j) for j in range(100,1000) if str(j) not in codes]
            rng.shuffle(nums)
            while True:
                line=record(rng.choice(vocab),nums.pop())
                count+=len(encode(line))
                if count>n:
                    break
                block.append(line)
            offset=round(len(block)*(.1,.5,.9)[i%3])
            token_pos=len(encode(head+''.join(block[:offset])))
            block.insert(offset,target)
            text=head+''.join(block)+end
            seq=encode(text)
            check(n-20<=len(seq)<=n and text.count(code)==1 and seq.count(1)==1,'长度或目标不唯一')
            yield dict(lang='zh' if zh else 'en',name=name,label=code,band=n,length=len(seq),
                       depth=['early','middle','late'][i%3],offset=token_pos,text=text,ids=seq)


def generate():
    with Experiment(MODEL,'lfm-long-probe',['fp32'],heavy=True) as job:
        tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
        rows=list(tasks(tok))
        check(len(rows)==24,'缺少压力测试')
        job.data.update(argv=sys.argv,precision='FP32',examples=24)
        (job.out/'eval.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        (job.out/'eval.ids').write_text(''.join(' '.join(map(str,r['ids']))+'\n' for r in rows))
        shutil.copyfile(STREAM/'device/cases.txt',job.out/'cases.txt')
        job.command('fp32',[sys.executable,Path(__file__).resolve(),'--worker',job.out],
                    dict(OMP_NUM_THREADS='5',MKL_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',
                         HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),in_work=True)


def assess(tag,seq,ev,ref,tok):
    check(len(seq)==len(ev)==len(ref)==24,'长输入数据缺失')
    rows=[]
    for i,(s,e,y) in enumerate(zip(seq,ev,ref)):
        out=tok.decode(stopped(s))
        numbers=re.findall(r'[0-9]+',out)
        # 允许解释，出现其他数值、只重复问题或未返回编号均失败。
        rows.append(dict(variant=tag,index=i,tokens=e['length'],band=e['band'],depth=e['depth'],
                         offset=e['offset'],lang=e['lang'],gold=e['label'],answer=out,
                         correct=int(set(numbers)=={e['label']}),first=int(s[0]==y['ids'][0])))
    summary={}
    for k in [0,512,1024,1536,2032]:
        items=[r for r in rows if not k or r['band']==k]
        summary[str(k)]=dict(n=len(items),min=min(r['tokens'] for r in items),max=max(r['tokens'] for r in items),
                             correct=sum(r['correct'] for r in items),first=sum(r['first'] for r in items))
    return rows,summary


def score(a):
    root,_=existing(a.source,'lfm-long-probe')
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    ev=lines(root/'eval.jsonl')
    ref=lines(root/'eval-fp32.jsonl')
    check(ev==list(tasks(tok)) and len(ref)==24,'输入改变')
    check(a.boards and len(set(a.boards))==len(a.boards),'缺少板测或编号重复')
    expected=digest(root/'eval.ids')
    for run in a.boards:
        folder,m=metadata(MODEL,run,'lfm-board-context')
        _,build=metadata(MODEL,m['build_run'],'lfm-context')
        check(m['cache']==build['cache']==2048 and m['device_cleaned']
              and m['package_sha256']==build['package_sha256'] and
              m['tests']['evaluation']['sha256']==expected==digest(folder/'evaluation.ids')
              and m['tests']['evaluation']['budget']==15,'长文输入、设备包和板测编号不一致 '+run)
    with Experiment(MODEL,'lfm-long-score',a.boards) as job:
        job.data.update(reference=a.source,argv=sys.argv)
        data=[]
        summary={}
        def append(tag,seq):
            rows,summary[tag]=assess(tag,seq,ev,ref,tok)
            data.extend(rows)
            print(tag,summary[tag]['0'],flush=True)
        append('fp32',[v['ids'] for v in ref])
        stable=None
        for name in a.boards:
            p,m,b=verify_board(name)
            check(m['tests']['evaluation']['budget']==15 and
                  digest(p/'evaluation.ids')==digest(root/'eval.ids'),'长输入条件不符')
            controls=[m[k] for k in ('board','cpu','serial','powerhal_ms','versions','cache')]
            controls+=[b['files'][k] for k in ('main','libmtk_llm.so','config.yaml')]
            stable=stable or controls
            check(stable==controls,'设备或运行库不符')
            append(name,read_ids(p,m))
        write_rows(job.out/'long.csv',data)
        dump(job.out/'summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=Path)
    p.add_argument('--source')
    p.add_argument('--registered',help='按已登记方案自动配对，例如 ptq2048 或 hessian2048')
    p.add_argument('boards',nargs='*')
    a=p.parse_args()
    if a.registered is not None:
        check(not a.boards and a.source is None and not a.worker,'不能同时指定登记方案和手工编号')
        from ptq_registry import resolve
        _,index,groups=resolve(a.registered)
        a.source=index['probe']
        a.boards=[g['retrieval'] for g in groups.values()]
    if a.worker:
        calculate(a.worker,eval_limit=16,eval_count=24)
    elif a.source is not None:
        score(a)
    else:
        check(not a.boards,'显式输入板测编号时需要 --source')
        generate()
