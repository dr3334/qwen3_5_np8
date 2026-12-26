"""比较实际 PTQ 产物，在独立 CPU 参考环境中隔离投影权重引起的误差。"""
import argparse
import sys
from pathlib import Path

from bench_stream import write_rows
from build_context import DEFAULT_MODEL, MODEL, PY, S, Experiment, check, ctx_source, digest, dump, read, setup
from stream_job import existing


def audit(args):
    ref,_=existing(args.reference,'lfm-reference')
    check(len(set(args.sources))==len(args.sources),'重复的量化来源')
    sources=[ctx_source(name) for name in args.sources]
    for src,meta in sources:
        if meta:
            check(digest(ref/'eval.ids')==digest(src.parent/'eval.ids'),'评估语料变化')
    long=[]
    if args.long_probe is not None:
        check(args.cpu,'长文对照需要启用 --cpu')
        folder,_=existing(args.long_probe,'lfm-long-probe')
        long=[folder]
    with Experiment(MODEL,'lfm-ptq-audit',args.sources,heavy=True) as job:
        env=setup(job)
        job.data.update(argv=sys.argv,source_runs=args.sources,reference=args.reference)
        check(digest(DEFAULT_MODEL/'model.safetensors')==
              job.data['registered_weights']['models/LFM2.5-230M/model.safetensors'],'原始权重已变化')
        base=None
        diffs=[]
        for j,name in enumerate(args.sources):
            src,_=sources[j]
            tag='v'+str(j)
            detail=job.out/(tag+'.json')
            opts=['--original',DEFAULT_MODEL,'--export',job.work/'weights'] if j==0 and args.cpu else []
            job.command('audit-'+tag,[PY,S/'lfm_quant_audit.py',src,detail,*opts],env,in_work=True)
            d=read(detail)
            if base is None:
                base=d
                write_rows(job.out/'weights.csv',[dict(name=k,**v) for k,v in d['weights'].items()])
            w=d['weights']
            orig=base['weights']
            check(w.keys()==orig.keys(),'投影名变化')
            delta=dict(source=name,embedding_equal=base['embedding_sha256']==d['embedding_sha256'],
                       w4=sum(v['bits']==4 for v in w.values()),
                       w8=sum(v['bits']==8 for v in w.values()))
            for key in ('values_sha256','params_sha256','bias_sha256','bias_params_sha256'):
                delta['changed_'+key]=[k for k in w if w[k][key]!=orig[k][key]]
            changes={}
            for layer,prev in zip(d['layers'],base['layers']):
                a,b=layer['activations'],prev['activations']
                for kind in ('input','output','key','value'):
                    if kind in layer:
                        changes[kind]=changes.get(kind,0)+int(layer[kind]!=prev[kind])
                changes['activations']=changes.get('activations',0)+sum(a.get(k)!=b.get(k) for k in set(a)|set(b))
            delta['changed_vs_first']=changes
            delta['logits']=d['layers'][-1]['output']
            diffs.append(delta)
            write_rows(job.out/(tag+'-layers.csv'),[dict(layer=l['layer'],kind=l['kind'],
                        **{k:l[k]['scale'] for k in ('input','output','key','value') if k in l})
                        for l in d['layers']])
            print(name,'W4',delta['w4'],'different',len(delta['changed_values_sha256']),changes,flush=True)
        dump(job.out/'summary.json',diffs)
        if args.cpu:
            if args.long_probe:
                job.data['long_probe']=args.long_probe
            job.command('cpu',[sys.executable,Path(__file__).with_name('ptq_cpu.py'),ref,job.work/'weights',
                               job.out,DEFAULT_MODEL,*long],dict(OMP_NUM_THREADS='5',MKL_NUM_THREADS='5',
                               OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),
                               in_work=True)
        print('AUDIT',job.run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference')
    p.add_argument('sources',nargs='+')
    p.add_argument('--cpu',action='store_true',help='仅对第一组权重做 CPU 分离试验')
    p.add_argument('--long-probe',help='追加同一套 24 个长输入的 CPU 权重对照')
    audit(p.parse_args())
