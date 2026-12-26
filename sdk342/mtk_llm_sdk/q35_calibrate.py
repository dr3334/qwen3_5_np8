"""可选 PTQ 重校准。在 3.4.2 的 NRP 量化图中替换 W4 常量及匹配的全零 bias 尺度。
范围保持非对称有符号 4 位，每个输出通道一组。所有 INT16 激活及缓存接口沿用原图。
"""
from .q35_fusion import *
from . import __version__
from .models.llm.modeling_qwen35 import Dense35
from .q35_chain import export
from collections import Counter
W=Path(os.environ['W'])
C=W/'cal_ext'
D=Path('weights')
def fingerprint(t):return hashlib.sha256(t.data.content).hexdigest()

def channel_grid(w,diag):
    # 以激活二阶矩加权选择裁剪比例，同时保留对低频输入通道的约束。
    lo=w.amin(1).clamp(max=0)
    hi=w.amax(1).clamp(min=0)
    s=(hi-lo).clamp(min=1e-8)/15
    loss=torch.full_like(s,float('inf'))
    scale,zero=s.clone(),s.clone()
    importance=diag/diag.mean().clamp(min=1e-12)
    importance=importance.clamp(.04,100)
    for a in (1.,.95,.9,.85,.8,.75,.7,.65,.6,.55,.5,.45):
        step=s*a
        zp=(-8-lo/s).round().clamp(-8,7)
        q=(w/step[:,None]).round().add_(zp[:,None]).clamp_(-8,7)
        err=((q-zp[:,None])*step[:,None]-w).square().mul_(importance).sum(1)
        take=err<loss
        scale=torch.where(take,step,scale)
        zero=torch.where(take,zp,zero)
        loss=torch.minimum(loss,err)
    return scale,zero

def covariance(x,damp):
    # GPTQ 的上三角逆因子。按输入通道的重要性排序，量化后撤销排列。
    h=x.T@x/x.size(0)
    diag=h.diagonal().clone()
    perm=diag.argsort(descending=True)
    h=h.index_select(0,perm).index_select(1,perm)
    h.diagonal().add_(damp*diag.mean().clamp(min=1e-10))
    h=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True)
    return diag,perm,h

def optimize(w,stats):
    diag,perm,h=stats
    scale,zero=channel_grid(w,diag)
    w=w[:,perm].contiguous()
    n=w.shape[1]
    codes=torch.empty(w.shape,dtype=torch.int8)
    inv=scale.reciprocal()
    for i in range(0,n,128):
        j=min(n,i+128)
        sub=w[:,i:j].T.contiguous()
        errors=torch.empty_like(sub)
        for k in range(j-i):
            v=sub[k]
            q=(v*inv).round().add_(zero).clamp_(-8,7)
            codes[:,i+k]=q
            e=(v-(q-zero)*scale)/h[i+k,i+k]
            errors[k]=e
            sub[k+1:].addr_(h[i+k,i+k+1:j],e,alpha=-1)
        if j<n:w[:,j:].addmm_(errors.T,h[i:j,j:],alpha=-1)
    return codes[:,perm.argsort()].contiguous(),scale,zero.int()

def sources(tag,model,keys):
    fc=model.module(tag,keys)
    if tag.endswith('g'):
        for op in ('gate_proj','up_proj','down_proj'):
            yield op+'/weight',tag[:-1]+'d' if op=='down_proj' else tag,getattr(fc,op).weight
    else:yield 'weight',('head' if tag.startswith('h') else tag),fc.weight

def fit(args):
    model=Dense35(os.environ['M'],False)
    counts=json.loads((C/'stats.json').read_text())
    out=[]
    for name,keys,t in model.projections():
        if args.names and name not in args.names:continue
        g,_=read(base/f'fixed/{name}_1.tflite')
        prev=None
        for key,act,w in sources(name,model,keys):
            v=g.tensor_map[key]
            assert v.type==11 and dims(g,key)==list(w.shape)
            checksum=fingerprint(v)
            file=D/(checksum+'.npz')
            if args.resume and file.is_file():
                out.append(json.loads(file.with_suffix('.json').read_text()))
                continue
            tic=time.monotonic()
            if act!=prev:
                cal=torch.from_numpy(np.fromfile(C/(act+'.f16'),np.float16).reshape(-1,w.shape[1])).float()
                assert len(cal)==counts['tokens'] and torch.isfinite(cal).all()
                stats=covariance(cal,args.damp)
                prev=act
            # 用以往 PTQ 的六个提示独立估算误差，不参与本次格点搜索和优化。
            check=torch.from_numpy(np.load(base/f'cal/{act}.npy')).float()[::3]
            refdata=torch.from_numpy(np.frombuffer(v.data.content,np.int8).reshape(w.shape).copy())
            lin=v.quant_param.linear
            sc=torch.tensor(list(lin.scale_vals))
            zp=torch.tensor(list(lin.zero_point_vals))
            allq=[];alls=[];allz=[];errors=[0.,0.,0.]
            for i in range(0,len(w),4096):
                a=w[i:i+4096]
                q,s,z=optimize(a,stats)
                assert q.min()>=-8 and q.max()<=7 and torch.isfinite(s).all() and s.min()>0
                allq.append(q);alls.append(s);allz.append(z)
                b=(refdata[i:i+4096].float()-zp[i:i+4096,None])*sc[i:i+4096,None]
                c=(q.float()-z[:,None])*s[:,None]
                for j,mat in enumerate([a,a-b,a-c]):
                    errors[j]+=float((check@mat.T).square().sum())
            np.savez(file,code=torch.cat(allq).numpy(),scale=torch.cat(alls).numpy(),zero=torch.cat(allz).numpy())
            row=dict(tag=name,key=key,source=checksum,output=digest(file),matrix=list(w.shape),cal_tokens=len(cal),
                     holdout=len(check),damp=args.damp,old_relrmse=(errors[1]/errors[0])**.5,
                     new_relrmse=(errors[2]/errors[0])**.5,seconds=time.monotonic()-tic)
            print(row,flush=True)
            file.with_suffix('.json').write_text(json.dumps(row))
            out.append(row)
    Path('logs/calibration.json').write_text(json.dumps(out,indent=2))

def update(g,op):
    src,k,bias=op.inputs
    v,b=g.tensor_map[k],g.tensor_map[bias]
    assert v.type==11 and b.type==3 and not any(b.data.content)
    file=D/(fingerprint(v)+'.npz')
    with np.load(file) as d:
        s,z,c=d['scale'],d['zero'],d['code']
        assert list(c.shape)==dims(g,k) and len(s)==len(z)==len(c)
        assert c.dtype==np.int8 and c.min()>=-8 and c.max()<=7
        v.data.content=c.tobytes()
    def fix(t,sc,zp,qmin,qmax):
        lin=t.quant_param.linear
        lin.min_vals[:]=((qmin-zp.astype('float64'))*sc).tolist()
        lin.max_vals[:]=((qmax-zp.astype('float64'))*sc).tolist()
        lin.scale_vals[:]=sc.tolist()
        lin.zero_point_vals[:]=zp.tolist()
    fix(v,s,z,-8,7)
    fix(b,s*g.tensor_map[src].quant_param.linear.scale_vals[0],np.zeros_like(z),-2**31,2**31-1)
    return file.stem

def build(args):
    template=W/args.template
    used=Counter()
    for line in (template/'stage/graphs').read_text().splitlines():
        tag=line.split()[0]
        if args.names and tag not in args.names:continue
        start=time.monotonic()
        g,n=read(template/'fixed'/f'{tag}.tflite')
        for op in g.operators:
            if op.type=='FullyConnected':used[update(g,op)]+=1
        export(tag,(g,n),start,any(o.type=='Softmax' for o in g.operators))
    if not args.names:
        assert len(used)==124 and all(k in (1,2) for k in used.values())
    for f in ('graphs','qwen35.yaml'):
        (Path('stage')/f).write_bytes((template/'stage'/f).read_bytes())
    for f in ('text.f32','params','emb.bf16'):
        p=Path('stage')/f
        if not p.exists():p.symlink_to(base/'stage'/f)
    Path('logs/used.json').write_text(json.dumps(used,indent=2))
def main(argv):
    assert __version__=='3.4.2'
    p=argparse.ArgumentParser()
    p.add_argument('--names',nargs='+')
    p.add_argument('--damp',type=float,default=.05)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--template',choices=['gate','compact'],default='gate')
    p.add_argument('--build',action='store_true')
    args=p.parse_args(argv)
    assert 0<args.damp<=1
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    D.mkdir(exist_ok=True)
    (build if args.build else fit)(args)
