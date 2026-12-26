"""拿 FP32 留出集观测范围对照各版 INT16 可表示区间。只推算越界风险，不代表设备实测饱和。"""
import argparse
import sys
from pathlib import Path
import numpy as np

from bench_stream import write_rows
from build_context import DEFAULT_MODEL
from score_ptq import lines
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, existing, read


def observe(ref,out):
    import torch
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL,local_files_only=True,
                                            dtype=torch.float32,attn_implementation='eager').eval()
    groups={}
    def measure(tag,x):
        check(x.ndim==3 and x.shape[0]==1,'要求单条序列')
        lo,hi=torch.aminmax(x[0],dim=-1)
        groups.setdefault(tag,[]).append(torch.stack([lo,hi],dim=-1).numpy())
    def conv(tag,x):
        b,_,v=x.chunk(3,dim=-1)
        left,right=(b*v).chunk(2,dim=-1)
        measure(tag+'_key',left)
        measure(tag+'_value',right)
    for i,layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda m,x,y,n=str(i):measure(n+'_output',y))
        layer.feed_forward.w2.register_forward_hook(lambda m,x,y,n=str(i):measure(n+'_down',y))
        if layer.is_attention_layer:
            layer.self_attn.v_proj.register_forward_hook(lambda m,x,y,n=str(i):measure(n+'_value',y))
        else:
            layer.conv.in_proj.register_forward_hook(lambda m,x,y,n=str(i):conv(n,y))
    ev=lines(ref/'eval.jsonl')
    fp=lines(ref/'eval-fp32.jsonl')
    check(len(ev)==len(fp)==200,'参考数量不符')
    with torch.inference_mode():
        for i,(e,r) in enumerate(zip(ev,fp)):
            seq=e['ids']+r['ids'][:-1]
            n=len(r['ids'])
            y=model(input_ids=torch.tensor([seq]),logits_to_keep=n,use_cache=False).logits[:,:,:64402]
            check(y[0].argmax(-1).tolist()==r['ids'],'FP32 整段与逐步参考不符')
            measure('14_output',y)
            if (i+1)%50==0:
                print('Observed',i+1,flush=True)
    values={k:np.concatenate(v) for k,v in groups.items()}
    check(len(values)==51 and all(np.isfinite(v).all() for v in values.values()),'采样数量或数值异常')
    np.savez_compressed(out/'extrema.npz',**values)
    dump(out/'lengths.json',dict(all_tokens=[len(e['ids'])+len(r['ids'])-1 for e,r in zip(ev,fp)],
                                 winners=[len(r['ids']) for r in fp]))


def compare(a):
    ref,_=existing(a.reference,'lfm-reference')
    if not a.audit:
        with Experiment(MODEL,'lfm-ranges-fp32',[a.reference],heavy=True) as job:
            job.data.update(reference=a.reference,precision='FP32',argv=sys.argv)
            job.command('measure',[sys.executable,Path(__file__).resolve(),'--worker',job.out,ref],
                        dict(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                             HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),in_work=True)
        return
    base,bm=existing(a.ranges,'lfm-ranges-fp32')
    qroot,q=existing(a.audit,'lfm-ptq-audit')
    check(bm['reference']==q['reference']==a.reference,'不同的输入集')
    lengths=read(base/'lengths.json')
    with Experiment(MODEL,'lfm-range-compare',q['source_runs']) as job:
        job.data.update(reference=a.reference,ranges=a.ranges,audit=a.audit,argv=sys.argv,
                        extrema_sha256=digest(base/'extrema.npz'))
        rows=[]
        observed=dict(np.load(base/'extrema.npz',allow_pickle=False))
        for idx,name in enumerate(q['source_runs']):
            spec=read(qroot/f'v{idx}.json')['layers']
            for key,values in observed.items():
                i,field=key.split('_')
                cfg=spec[int(i)]
                bounds=cfg['activations']['layers/0/mlp/down_proj/linear'] if field=='down' else cfg[field]
                lo,hi=[(v-bounds['zero'])*bounds['scale'] for v in (-32768,32767)]
                touched=(values[:,0]<lo)|(values[:,1]>hi)
                sizes=lengths['winners' if i=='14' else 'all_tokens']
                check(len(touched)==sum(sizes),'激活采样长度不符')
                items=sum(bool(x.any()) for x in np.split(touched,np.cumsum(sizes)[:-1]))
                row=dict(version=name,tensor=key,min_fp=float(values[:,0].min()),max_fp=float(values[:,1].max()),
                         lo=lo,hi=hi,positions=len(touched),out_of_range=int(touched.sum()),affected_prompts=items)
                rows.append(row)
                if key in ('9_down','6_value','13_output','14_output'):
                    print(name,key,round(hi,3),row['out_of_range'],len(touched),items,flush=True)
        write_rows(job.out/'ranges.csv',rows)
        dump(job.out/'ranges.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference')
    p.add_argument('--worker',type=Path)
    p.add_argument('--ranges')
    p.add_argument('--audit')
    a=p.parse_args()
    if a.worker:
        observe(Path(a.reference),a.worker)
    else:
        check((a.audit is None and a.ranges is None) or (a.audit and a.ranges),
              '需要配对的 FP32 与量化审计编号')
        compare(a)
