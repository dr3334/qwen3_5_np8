"""NP8 execution plans, W4 constants and 1t/128t interface audit for Qwen3.5."""
from mtk_llm_sdk.q35_fusion import *
from collections import Counter
import csv,math
def w4(g):
    result=[]
    for op in g.operators:
        if op.type!='FullyConnected':continue
        x,w,b=map(lambda k:g.tensor_map[k],op.inputs)
        assert x.type==6 and b.type==3 and w.type==11
        assert w.shape.dims[0].dim_value==len(w.quant_param.linear.scale_vals)
        data=np.frombuffer(w.data.content,np.int8)
        assert data.min()>=-8 and data.max()<=7
        assert len(data)==w.shape.dims[0].dim_value*w.shape.dims[1].dim_value
        assert not any(b.data.content)
        expected=np.array(w.quant_param.linear.scale_vals)*x.quant_param.linear.scale_vals[0]
        actual=np.array(b.quant_param.linear.scale_vals)
        assert np.allclose(expected,actual,rtol=1e-5,atol=1e-12)
        result.append(hashlib.sha256(w.data.content+w.quant_param.SerializeToString()).hexdigest())
    return result
def audit(variant):
    root=Path('.') if variant=='fusion' else Path(variant)
    if variant=='master':root=Path('.')
    rows=[]
    pairs={}
    if variant=='master':src=Path('profiles/master/graphs')
    else:src=root/'stage/graphs'
    groups={1:[],128:[]}
    for line in src.read_text().splitlines():
        tag,ts,d,k,si,so,branch,ni,no,*sizes=line.split()
        t=int(ts)
        path=root
        if tag.startswith('h') and tag!='h_all_1':path=base
        if variant=='master' and tag.split('_')[0][-1] in 'pf':path=Path('master')
        plan=(path/'logs'/f'{tag}.compile').read_text()
        assert plan.count('Target:')==1 and 'Target: MDLA_5_0' in plan and 'has 1 Execution Step(s)' in plan
        file=path/'fixed'/f'{tag}.tflite'
        dla=path/'stage'/f'{tag}.dla'
        g,_=read(file)
        meta=path/'logs'/f'{tag}.json'
        secs=0;transform=0
        if meta.exists():
            info=json.loads(meta.read_text())
            assert info['sha256']==digest(dla) and info['tflite_sha256']==digest(file)
            secs,transform=info['seconds'],info['transform_s']
        port=list(g.inputs)+list(g.outputs)
        assert int(ni)==len(g.inputs) and int(no)==len(g.outputs)
        assert [math.prod(dims(g,k))*2 for k in port]==list(map(int,sizes))
        def scale(key):
            v=g.tensor_map[key]
            assert v.type==6 and list(v.quant_param.linear.zero_point_vals)==[0]
            return v.quant_param.linear.scale_vals[0]
        if g.tensor_map[g.inputs[0]].type==6:assert float(si)==scale(g.inputs[0])
        if tag[0]=='h':assert all(float(so)==scale(o) for o in g.outputs)
        if tag.endswith('x_'+ts) and len(g.outputs)>5:
            assert all(float(so)==scale(o) for o in list(g.outputs)[3:])
        hist=[k for k in g.inputs if dims(g,k)==[1,3,6144]]
        if hist:
            assert len(hist)==1 and scale(hist[0])==float(so)==scale(g.outputs[-2])
            assert dims(g,g.outputs[-2])==[1,t,8224]
            assert dims(g,g.outputs[-1])==[1,t,6144]
        if 'SoftMaxLayer' in plan:
            assert plan.count('BatchMatMulLayer')>=2
            assert dims(g,g.outputs[1])==dims(g,g.outputs[2])==[2,t,256]
        stamps=w4(g)
        if tag[0]=='l':
            groups[t].extend(stamps)
            # 所有量化张量保留比例、零点及位宽。常量 shape 和动态选择输入允许不同。
            q=sorted((k,v.type,v.quant_param.SerializeToString()) for k,v in g.tensor_map.items() if v.type in (6,11))
            pairs.setdefault(tag.rsplit('_',1)[0],[]).append((q,stamps,si,so,branch))
        else:
            for x in groups.values():x.extend(stamps)
        rows.append(dict(variant=variant,tag=tag,t=t,n_in=ni,n_out=no,num_w4=len(stamps),has_history=int(bool(hist)),gqa=int('SoftMaxLayer' in plan),
                         input_bytes=sum(map(int,sizes[:int(ni)])),output_bytes=sum(map(int,sizes[int(ni):])),
                         transform_s=transform,ncc_s=secs,bytes=dla.stat().st_size,dla_sha256=digest(dla),
                         tflite_sha256=digest(file),plan_sha256=digest(path/'logs'/f'{tag}.compile'),
                         backend='MDLA_5_0',steps=1))
    assert all(len(v)==2 and v[0]==v[1] for v in pairs.values()),[k for k,v in pairs.items() if v[0]!=v[-1]]
    assert len(groups[1])==124 and sorted(groups[1])==sorted(groups[128])
    assert sum(x['has_history'] for x in rows)==36 and sum(x['gqa'] for x in rows)==12
    out=dict(graphs=len(rows),model_pairs=len(pairs),matrices_per_step=len(groups[1]),weight_hash=hashlib.sha256(''.join(sorted(groups[1])).encode()).hexdigest(),
             bytes=sum(r['bytes'] for r in rows),transform_s=sum(r['transform_s'] for r in rows),ncc_s=sum(r['ncc_s'] for r in rows))
    if variant=='fusion':out['note']='4 preexisting LM head graphs excluded from compilation time'
    print(variant,out,flush=True)
    return rows,out
if __name__=='__main__':
    summary={}
    rows=[]
    for name in sys.argv[1:] or ['fusion','master','chain','gate','compact','tuned']:
        r,d=audit(name)
        summary[name]=d
        rows.extend(r)
        if name=='tuned19':assert d['weight_hash']==summary['tuned']['weight_hash']
        if name in ('master','chain','gate','compact') and 'fusion' in summary:
            assert d['weight_hash']==summary['fusion']['weight_hash']
    with open('logs/compile.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
    Path('logs/audit.json').write_text(json.dumps(summary,indent=2))
