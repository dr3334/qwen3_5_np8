"""SDK 3.4.2 专用 PTQ 后处理。仅拼接已有 W4 图和新建的静态浮点算子，保留 PTQ 参数。"""
from pathlib import Path
import os,sys,hashlib,json,argparse,time
import torch,numpy as np,mtk_converter
from . import __version__
from .utils import quantized_model_utils as qu
from .q35 import run_ncc
from .utils.utils import get_normalized_config, resolve_llm_class
base=Path(os.environ['Z'])/'off'
previous=Path(os.environ['PREV'])
read=lambda path:qu.get_subgraph_from_quantized_model(str(path),return_nrpmodel=True)
def dims(g,k):return [d.dim_value for d in g.tensor_map[k].shape.dims]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def weights():
    config=json.loads((Path(os.environ['M'])/'config.json').read_bytes())
    cfg=get_normalized_config(config,'llm',verbose=False)
    print('SDK',__version__,type(cfg),resolve_llm_class(cfg),flush=True)
    values=(base/'stage/params').read_text().split()
    assert list(map(int,values[:12]))==[1024,3584,8,2,256,16,16,128,128,4,248320,24]
    layers=list(map(int,values[24:]))
    assert layers==[int(k=='linear_attention') for k in cfg.layer_types]
    w=torch.from_numpy(np.fromfile(base/'stage/text.f32',np.float32))
    p=1024
    result=[]
    for linear in layers:
        r=dict(pre=w[p:p+1024]+1,post=w[p+1024:p+2048]+1,linear=linear)
        p+=2048
        if linear:
            r['conv']=w[p:p+6144*4].reshape(6144,4)
            r['gain']=w[p+6144*4+32:p+6144*4+32+128]
            p+=6144*4+32+128
        else:p+=512
        result.append(r)
    assert p==len(w) and len(result)==24
    return result

class Conv(torch.nn.Module):
    def __init__(self,t,w):
        super().__init__()
        self.t=t
        self.register_buffer('w',w)
    def forward(self,raw,hist):
        c=torch.cat((hist,raw[:,:,:6144]),1)
        # 4 taps 因果逐通道卷积，系数按官方存储顺序。历史由 runtime 保留。
        a=c[:,3:3+self.t,:]*self.w[:,3]
        for i in range(3):a=a+c[:,i:i+self.t,:]*self.w[:,i]
        return torch.nn.functional.silu(a)

class Residual(torch.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.register_buffer('w',w)
    def forward(self,residual,o):
        x=residual+o
        return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)*self.w,x
class Plus(torch.nn.Module):
    def forward(self,x,y):return x+y

def core(model,shapes,tag):
    path=f'build/{tag}.tflite'
    example=tuple(torch.zeros(s) for s in shapes)
    torch.jit.trace(model.eval(),example,check_trace=False).save('build/subgraph.pt')
    c=mtk_converter.PyTorchConverter.from_script_module_file('build/subgraph.pt',input_shapes=shapes,experimental_debug_tensor_names=True)
    c.convert_to_tflite(output_file=path)
    g,n=read(path)
    assert [dims(g,k) for k in g.inputs]==shapes
    return g,n

def link(g,sub,prefix,inputs):
    """在 NRP 图内复用指定输入，保留子图的常量、量化及拓扑。"""
    assert len(inputs)==len(sub.inputs)
    mapping={}
    for k,x in zip(sub.inputs,inputs):
        if x is not None:
            assert dims(g,x)==dims(sub,k) and g.tensor_map[x].type==sub.tensor_map[k].type
            mapping[k]=x
    for k,t in sub.tensor_map.items():
        if k not in mapping:
            name=prefix+k
            assert name not in g.tensor_map
            g.tensor_map[name].CopyFrom(t)
            mapping[k]=name
    for o in sub.operators:
        op=g.operators.add()
        op.CopyFrom(o)
        for arr in [op.inputs,op.outputs]:
            arr[:]=[mapping[k] if k else k for k in arr]
    return [mapping[k] for k in sub.inputs],[mapping[k] for k in sub.outputs]
def bridge(g,kind,src,key,target):
    assert key not in g.tensor_map
    g.tensor_map[key].CopyFrom(target)
    assert dims(g,src)==dims(g,key)
    op=g.operators.add()
    op.type=kind
    op.inputs.append(src)
    op.outputs.append(key)
    return key
def lin_in(i,t,w):
    g,n=read(base/f'fixed/l{i}q_{t}.tflite')
    sub,_=core(Conv(t,w['conv']),[[1,t,8224],[1,3,6144]],'conv')
    raw=g.outputs[0]
    h=g.tensor_map['history']
    h.CopyFrom(g.tensor_map[raw])
    h.shape.dims[1].dim_value=3
    h.shape.dims[2].dim_value=6144
    g.inputs.append('history')
    args=[bridge(g,'Dequantize',k,'dq'+str(j),sub.tensor_map[sub.inputs[j]]) for j,k in enumerate([raw,'history'])]
    _,outputs=link(g,sub,'conv_',args)
    g.outputs[:]=[raw,outputs[0]]
    return g,n
def tail(i,t,w,mode):
    if w['linear']:
        g,n=read(base/f'fixed/l{i}o_{t}.tflite')
    else:
        g,n=read(previous/f'fixed/l{i}a_{t}.tflite')
    o=g.outputs[0]
    rest=list(g.outputs[1:])
    shapes=[[1,t,1024]]*2
    sub,_=core(Residual(w['post']),shapes,'post')
    z=bridge(g,'Dequantize',o,'post_in',sub.tensor_map[sub.inputs[1]])
    inputs,(norm,r)=link(g,sub,'post_', [None,z])
    g.inputs.append(inputs[0])
    mlp,_=read(base/f'fixed/l{i}g_{t}.tflite')
    b=bridge(g,'Quantize',norm,'mlp_in',mlp.tensor_map[mlp.inputs[0]])
    _,(y,)=link(g,mlp,'mlp_',[b])
    if mode=='master':
        # 保留两支 INT16，主残差在 CPU 累加到 FP32，图内残差用于 post-norm。
        g.outputs[:]=[o,*rest,y]
    else:
        plus,_=core(Plus(),shapes,'sum')
        last=bridge(g,'Dequantize',y,'branch',plus.tensor_map[plus.inputs[1]])
        _,(total,)=link(g,plus,'sum_',[r,last])
        g.outputs[:]=[total,*rest]
    return g,n

def build(i,t,w,kind,mode):
    tag=f'l{i}{kind}_{t}'
    start=time.monotonic()
    g,n=lin_in(i,t,w) if kind=='c' else tail(i,t,w,mode)
    path=Path(f'fixed/{tag}.tflite')
    qu.export_quantized_model(n,str(path),np_compat=8)
    h,_=read(path)
    assert list(h.inputs)==list(g.inputs) and list(h.outputs)==list(g.outputs)
    # 检查投影常量经序列化后无变化。导出前已使用同一量化图对象。
    for k,v in g.tensor_map.items():
        if v.type in (6,11):
            assert k in h.tensor_map and v.quant_param==h.tensor_map[k].quant_param and v.data.content==h.tensor_map[k].data.content,(tag,k)
    def io(keys):
        return [dict(name=k,dims=dims(h,k),type=h.tensor_map[k].type) for k in keys]
    meta=dict(inputs=io(h.inputs),outputs=io(h.outputs),tflite_sha256=digest(path),transform_s=time.monotonic()-start,mode=mode)
    print(tag,meta,flush=True)
    meta.update(run_ncc(tag))
    log=Path(f'logs/{tag}.compile').read_text()
    assert 'has 1 Execution Step(s)' in log and 'Target: MDLA_5_0' in log
    if kind=='f':assert log.count('BatchMatMulLayer')==2 and 'SoftMaxLayer' in log
    meta['ops']=[x.type for x in h.operators]
    meta['sha256']=digest(f'stage/{tag}.dla')
    Path(f'logs/{tag}.json').write_text(json.dumps(meta,indent=2))
    return meta

def main(argv):
    assert __version__=='3.4.2'
    p=argparse.ArgumentParser()
    p.add_argument('--layers',type=int,nargs='+')
    p.add_argument('--kinds',default='cpf')
    p.add_argument('--tokens',nargs='+',type=int,default=[1,128])
    p.add_argument('--mode',choices=['master','sum'],default='sum')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    for i,w in enumerate(weights()):
        if args.layers and i not in args.layers:continue
        for kind in ('cp' if w['linear'] else 'f'):
            if kind not in args.kinds:continue
            for t in args.tokens:
                done=Path(f'logs/l{i}{kind}_{t}.json')
                if args.resume and done.exists() and json.loads(done.read_text())['mode']==args.mode:continue
                build(i,t,w,kind,args.mode)
