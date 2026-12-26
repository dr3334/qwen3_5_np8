"""重算 CLI 日志。无第三方依赖，使用有效长度，不以填充后长度作为分母。"""
import csv,json,math,sys,re,statistics as st
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
out=Path(sys.argv[2]) if len(sys.argv)>2 else root
out.mkdir(parents=True,exist_ok=True)
logs=root/'bench'
def write(file,data):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
def counts(v):
    if v in ('compact','opt19','tuned19'):return 19,0
    if v in ('chain','gate','fast','tuned','opt20','opt8','optshare','opttile','opttuned'):return 20,1
    if v=='gqa' or v=='fusion_base':return 70,4
    if v in ('fusion','fusion_master'):return 46,4
    assert v.startswith('fusion_'),v
    return 70-18*('p' in v[7:])-6*('f' in v[7:]),4
def extract(text,expr):return re.findall(expr,text)
def parse(path,threadcase=False):
    raw=path.read_text(encoding='utf-8')
    if not ('Q35_STATS' in raw and 'PowerHAL Free' in raw and 'PowerHAL Enable' in raw):
        raise ValueError(f'不完整日志 {path}')
    body=raw.split('[Average Performance')[0]
    if threadcase:
        label='threads'
        v='fast'
    else:label,v=path.stem.split('_',1)
    case=label
    for prefix in ['formal','ablate','short']:
        if label.startswith(prefix):case=prefix
    if label.startswith('ctx') or label.startswith('e-'):case=label.rsplit('-',1)[0]
    ncall,head=counts(v)
    assert f'vision=off graphs={2*ncall-head} ' in body,path
    stats=extract(body,r'Q35_STATS ([^\n]+)')
    init=float(extract(body,r'Done model init.*?taken: ([\d.e+-]+)s')[0])*1e3
    swaps=[float(x)*1000 for x in extract(body,r'Done model hot swapping.*?taken: ([\d.e+-]+)s')]
    prompt=extract(body,r'Done analyzing prompt in ([\d.e+-]+)s')
    dec=extract(body,r'Generative Mode: ([\d.]+) tok/s')
    num=extract(body,r'Num prompt tokens: (\d+)')
    pool=extract(body,r'Q35_POOL prompt=(\d+) decode=(\d+)')
    threads=[int(k) for k in pool[0]] if pool else [1,1]
    gen=extract(body,r'Generated Tokens: \{([^}]+)\}')
    token_ids=list(map(int,gen[0].split(','))) if gen else []
    responses=extract(body,r'\[Full Response\]\n([\s\S]*?)\n\n(?:Generated Tokens|\[Latency\])')
    expected={'formal':4,'short':4,'ablate':4,'threads':4,'sustained':20,'window':40,'steady':48}.get(case,1)
    assert len(num)==len(stats)==len(prompt)==len(dec)==len(swaps)//2==expected,(path,len(num),len(stats),len(prompt),len(dec),len(swaps),expected)
    elapsed=init
    records=[]
    for i,s in enumerate(stats):
        d={k:float(x) for k,x in extract(s,r'(\w+)=([.\d]+)')}
        n,m=int(d['prompt']),int(d['decode'])
        assert int(num[i])==n and n+m<=1024 and d['valid']==n+m and m>=1,(path,n,m)
        assert d['linear_layers']==18 and d['kv_layers']==6
        assert d['dec_calls']==ncall*m and d['pre_calls']==head+math.ceil(n/128)*(ncall-head),(path,d)
        if token_ids:assert len(token_ids)==m+1,(path,m,len(token_ids))
        if expected>1:assert n==128 and m==32,(path,n,m)
        if case.startswith('ctx'):assert n==int(case[3:])
        if re.fullmatch(r'e-n[0-9]+',case):assert n==int(case[3:])
        if case=='long':assert n==128 and m<=128
        pm=float(prompt[i])*1000
        dtps=float(dec[i])
        dm=m*1000/dtps
        r=dict(case=case,variant=v,run=path.stem,trial=i+1,prompt=n,decode=m,image_tokens=0,vision_ms=0,
               pre_threads=threads[0],dec_threads=threads[1],per_step=ncall,pre_calls=int(d['pre_calls']),dec_calls=int(d['dec_calls']),
               init_ms=init,pre_ms=pm,pre_tps=n*1000/pm,dec_ms=dm,dec_tps=dtps,step_ms=1000/dtps,
               switch_ms=swaps[2*i],switch_back_ms=swaps[2*i+1],start_est_s=elapsed/1000,
               pre_engine_ms=d['pre_engine_ms'],dec_engine_ms=d['dec_engine_ms'],pre_usdk_ms=d['pre_usdk_ms'],dec_usdk_ms=d['dec_usdk_ms'],
               pre_other_ms=d['pre_engine_ms']-d['pre_usdk_ms'],dec_other_ms=d['dec_engine_ms']-d['dec_usdk_ms'],
               dec_usdk_per_step_ms=d['dec_usdk_ms']/m,delta_ms=d['delta_ms'],state_ms=d['state_ms'])
        for k in ['pre_delta_ms','pre_state_ms','first_id_ms','first_dec_ms','first_api_ms','clipped','elements']:r[k]=d.get(k)
        r['dec_delta_ms']=d['delta_ms']-d['pre_delta_ms'] if 'pre_delta_ms' in d else None
        r['dec_state_ms']=d['state_ms']-d['pre_state_ms'] if 'pre_state_ms' in d else None
        r['after_first_ms']=(d['dec_engine_ms']-d['first_dec_ms'])/(m-1) if m>1 and 'first_dec_ms' in d else None
        records.append(r)
        elapsed+=pm+dm+swaps[2*i]+swaps[2*i+1]
    return records,token_ids,responses
def summarize(name,v,rows):
    s=dict(case=name,variant=v,samples=len(rows),processes=len(set(r['run'] for r in rows)))
    for k in list(rows[0])[4:]:
        data=[r[k] for r in rows if r[k] is not None]
        s[k]=st.median(data) if data else None
    for prefix,k in [('pre','prompt'),('dec','decode')]:
        s[prefix+'_weighted_tps']=1000*sum(x[k] for x in rows)/sum(x[prefix+'_ms'] for x in rows)
        data=sorted(x[prefix+'_tps'] for x in rows)
        s[prefix+'_min']=data[0]
        s[prefix+'_max']=data[-1]
    return s
raw=[]
summaries=[]
bycase=defaultdict(list)
tokens={}
outputs={}
for p in sorted(logs.glob('*.log')):
    rows,ids,strings=parse(p)
    raw.extend(rows)
    case,v=rows[0]['case'],rows[0]['variant']
    if ids:
        tokens[p.stem]=ids
        outputs[p.stem]=strings[0] if strings else ''
    bycase[case,v].extend(rows)
for (case,v),samples in bycase.items():
    if case in ('short','formal','ablate'):
        rows=[r for r in samples if r['trial']>1]
        assert len(rows)==(12 if case=='formal' else 6),(case,v,len(rows))
    else:rows=samples
    summaries.append(summarize(case,v,rows))
    if case=='window':
        for name,subset in [('late35to40',rows[-6:]),('after35s',[r for r in rows if r['start_est_s']>=35]),
                            ('first25s',[r for r in rows if r['start_est_s']<25])]:
            if subset:summaries.append(summarize(name,v,subset))
    if len(samples)>1 and case in ['ctx1016','e-n1016']:
        keys={tuple(tokens[r['run']]) for r in samples}
        assert len(keys)==1,(case,v,keys)
thread_data=defaultdict(list)
for p in sorted((root/'threads/gate').glob('*.log')):
    rows,_,_=parse(p,True)
    key=tuple(map(int,p.stem.split('-')[:2]))
    assert (rows[0]['pre_threads'],rows[0]['dec_threads'])==key
    thread_data[key].extend(rows[1:])
thread_summaries=[summarize('threads',f'{k[0]}-{k[1]}',data) for k,data in thread_data.items()]
agree=[]
for name,ids in tokens.items():
    label,v=name.split('_',1)
    base=label+'_gqa'
    if base in tokens and base!=name:
        ref=tokens[base]
        prefix=next((i for i,(a,b) in enumerate(zip(ref,ids)) if a!=b),min(len(ids),len(ref)))
        agree.append(dict(run=name,baseline=base,matched_prefix=prefix,matched_positions=sum(a==b for a,b in zip(ref,ids)),reference_length=len(ref),generated_length=len(ids)))
for row in summaries:
    if row['case'] in ('formal','short','ablate','ctx1016','e-n1016','window','late35to40','after35s','long'):
        print(row['case'],row['variant'],row['samples'],*['%.3f'%row[k] for k in ['pre_tps','dec_tps','pre_weighted_tps','dec_weighted_tps']])
write('raw.csv',raw)
write('summary.csv',summaries)
write('threads.csv',thread_summaries)
write('free_agreement.csv',agree)
write('outputs.csv',[dict(run=k,text=outputs[k],tokens=' '.join(map(str,v))) for k,v in tokens.items()])
res=dict(summary=summaries,threads=thread_summaries,free_agreement=agree,tokens=tokens,outputs=outputs)
for name,path in [('teacher','teacher/results.json'),('audit','logs/audit.json')]:
    if (root/path).is_file():res[name]=json.loads((root/path).read_text())
(out/'results.json').write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False))
print('validated',len(raw),'CLI rounds,',len(bycase),'groups')
