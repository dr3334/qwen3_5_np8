"""盲排 64 ID 回答并复算逐题判分。相同的题和回答只判一次，判断文件只存摘要和 0/1。"""
import argparse
import csv
import hashlib
import json
import string
from pathlib import Path
import sys

from bench_stream import write_rows
from score_ptq import lines, paired
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, existing, read

RULE='v1：按题意判断明确的最终答案，接受等义、单位与解释，拒绝只复述题目、只列代码未给值、矛盾、无答案和答案错误。'


def key(prompt,gold,answer):
    return hashlib.sha256(json.dumps([prompt,gold,answer],ensure_ascii=False).encode()).hexdigest()[:32]


def load(comparison):
    # 主机和真机使用相同判分规则，来源分别保留在清单里。
    root,src=existing(comparison,None)
    check(src['kind'] in ('lfm-ptq-comparison','lfm-ptq-host'),'需要完整的真机或主机对照')
    ref,_=existing(src['long_reference'],'lfm-reference')
    ev=lines(ref/'eval.jsonl')
    groups={}
    for name in read(root/'summary.json')['metrics']:
        with (root/(name+'-long.csv')).open(newline='') as f:
            answers=list(csv.DictReader(f))
        check(len(answers)==len(ev)==200,'留出题不全')
        for i,(r,a) in enumerate(zip(ev,answers)):
            check(i==r['index']==int(a['index']) and r['label']==a['gold'],'答案索引不符')
            a['id']=key(r['prompt_sha256'],r['label'],a['answer'])
        groups[name]=answers
    return ev,groups


def collect(paths):
    labels={}
    for path in paths:
        d=read(path)
        check(d['rule']==RULE,'判分标准不同')
        for k,v in d['labels'].items():
            check(v in (0,1) and labels.get(k,v)==v,'重复判断冲突')
            labels[k]=v
    return labels


def view(a,ev,groups,known):
    check(0<=a.start<a.end<=200,'题号需在 0..199')
    marks=a.mark.split() if a.mark is not None else None
    if marks is not None:
        check(a.output and not a.output.exists() and len(marks)==a.end-a.start,'判分个数或输出路径错误')
    graded={}
    for i in range(a.start,a.end):
        r=ev[i]
        candidates={rows[i]['id']:rows[i]['answer'] for rows in groups.values() if rows[i]['id'] not in known}
        letters=string.ascii_lowercase[:len(candidates)]
        options=dict(zip(letters,sorted(candidates)))
        if marks is None:
            q=r['text'].split('<|im_start|>user\n')[-1].split('<|im_end|>')[0].splitlines()[-1]
            print(i,q,'→',r['label'])
            for tag,k in options.items():
                print(tag,json.dumps(candidates[k],ensure_ascii=False))
        else:
            mark=marks[i-a.start]
            check(mark=='-' or (len(mark)==len(set(mark)) and set(mark)<=set(letters)),f'题 {i} 标记越界')
            for tag,k in options.items():
                graded[k]=int(tag in mark)
    if marks is not None:
        dump(a.output,dict(rule=RULE,source=a.comparison,range=[a.start,a.end],labels=graded))
        print(a.start,a.end,len(graded),'answers')


def score(a,ev,groups,known):
    table={}
    matches={}
    used={}
    for name,rows in groups.items():
        for r in rows:
            check(r['id'] in known,'缺判 '+name+' '+r['index'])
            r['correct']=used[r['id']]=known[r['id']]
        def grade(items):
            return dict(n=len(items),correct=sum(r['correct'] for r in items))
        subgroups={'all':grade(rows)}
        for attr in ['kind','lang']:
            for val in sorted(set(r[attr] for r in rows)):
                subgroups[attr+'_'+val]=grade([r for r in rows if r[attr]==val])
        for tag,want in [('authored',True),('reading',False)]:
            subgroups[tag]=grade([r for r in rows if (r['source']=='authored')==want])
        table[name]=subgroups
        for before in table:
            if before!=name:
                matches[before+'__'+name]=paired(groups[before],rows,'correct')
        print(name,subgroups['all'],subgroups['lang_zh'],subgroups['lang_en'])
    with Experiment(MODEL,'lfm-ptq-review',[a.comparison]) as job:
        job.data.update(comparison=a.comparison,argv=sys.argv,labels=len(used),rule=RULE)
        dump(job.out/'labels.json',dict(rule=RULE,labels=dict(sorted(used.items()))))
        dump(job.out/'summary.json',dict(comparison=a.comparison,reviewer='Codex, masked model names',
                                        rule=RULE,metrics=table,paired=matches,
                                        labels_sha256=digest(job.out/'labels.json')))
        write_rows(job.out/'summary.csv',[dict(model=name,group=g,**s)
                       for name,results in table.items() for g,s in results.items()])
        write_rows(job.out/'answers.csv',[dict(variant=name,**r) for name,rows in groups.items() for r in rows])
        print('REVIEW',job.run,len(used),'unique answers')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison')
    p.add_argument('--known',nargs='*',type=Path,default=[])
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=200)
    p.add_argument('--mark',help='每题一组正确字母，无正确项用减号，空格分隔')
    p.add_argument('--output',type=Path)
    p.add_argument('--score',action='store_true')
    a=p.parse_args()
    (score if a.score else view)(a,*load(a.comparison),collect(a.known))
