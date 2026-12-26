"""以 CPU DeltaNet 为边界的跨层静态合图，全部重用 3.4.2 W4A16 量化参数。"""
from .q35_fusion import *
from . import __version__
fusion=Path(os.environ['W'])
class Pre(torch.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.register_buffer('w',w)
    def forward(self,x):
        return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)*self.w

def append_block(g,x,i,t,w,kind):
    pre,_=core(Pre(w['pre']),[[1,t,1024]],'pre')
    _,(u,)=link(g,pre,f'pre{i}_',[x])
    layer,_=read(fusion/f'fixed/l{i}{kind}_{t}.tflite')
    a=bridge(g,'Quantize',u,f'quant{i}',layer.tensor_map[layer.inputs[0]])
    # 接入 F 层时，最后一个输入与 PreNorm 的源残差共用。
    src=[a]+[None]*(len(layer.inputs)-1)
    if kind=='f':src[-1]=x
    args,outputs=link(g,layer,f'l{i}{kind}_',src)
    g.inputs.extend(k for k,s in zip(args,src) if s is None)
    return outputs
class Gate(torch.nn.Module):
    def __init__(self,t,gain):
        super().__init__()
        self.t=t
        self.register_buffer('gain',gain)
    def forward(self,y,z):
        # 递归矩阵仍在 CPU FP32。送入的 y 已放大 16 倍，补偿 eps，减轻 FP16 下溢。
        u=y.reshape(1,self.t,16,128)
        r=u*torch.rsqrt((u*u).mean(-1,keepdim=True)+256e-6)*self.gain
        return r.reshape(1,self.t,2048)*torch.nn.functional.silu(z)

def gated_input(i,t,w,layer):
    g,n=core(Gate(t,w['gain']),[[1,t,2048],[1,t,2048]],'gate')
    c,_=read(fusion/f'fixed/l{i}c_{t}.tflite')
    z=g.inputs[1]
    g.tensor_map['z_int16'].CopyFrom(c.tensor_map[c.outputs[0]])
    g.tensor_map['z_int16'].shape.dims[2].dim_value=2048
    op=type(g.operators[0])()
    op.type='Dequantize'
    op.inputs.append('z_int16')
    op.outputs.append(z)
    g.operators.insert(0,op)
    q=bridge(g,'Quantize',g.outputs[0],'q_gate',layer.tensor_map[layer.inputs[0]])
    args,(y,)=link(g,layer,'p_',[q,None])
    g.inputs[:]=[g.inputs[0],args[1],'z_int16']
    g.outputs[:]=[y]
    return g,n

def segment(i,t,ws,gate=False):
    g,n=read(fusion/f'fixed/l{i}p_{t}.tflite')
    if gate:g,n=gated_input(i,t,ws[i],g)
    x=g.outputs[0]
    tail=[]
    j=i+1
    if not ws[j]['linear']:
        x,k,v=append_block(g,x,j,t,ws[j],'f')
        tail.extend([k,v])
        j+=1
    if j<len(ws):
        assert ws[j]['linear']
        tail.extend(append_block(g,x,j,t,ws[j],'c'))
    g.outputs[:]=[x]+tail
    return g,n
def head():
    g,n=read(base/'fixed/h0_1.tflite')
    for i in range(1,4):
        s,_=read(base/f'fixed/h{i}_1.tflite')
        assert s.tensor_map[s.inputs[0]].quant_param==g.tensor_map[g.inputs[0]].quant_param
        assert s.tensor_map[s.outputs[0]].quant_param==g.tensor_map[g.outputs[0]].quant_param
        _,(y,)=link(g,s,f'h{i}_',[g.inputs[0]])
        g.outputs.append(y)
    return g,n

class SelectLast(torch.nn.Module):
    def forward(self,x,selector):
        return selector@x
def final(t):
    # 取当前块最后一个有效输入。原版 1.9.2 先送不足 128 的块，不能固定选最后一行。
    g,n=read(fusion/f'gate/fixed/l22x_{t}.tflite')
    x=g.outputs[0]
    if t==128:
        select,_=core(SelectLast(),[[1,t,1024],[1,1,t]],'select')
        args,(x,)=link(g,select,'last_',[x,None])
        g.inputs.append(args[1])
    norm=torch.from_numpy(np.fromfile(base/'stage/text.f32',np.float32,count=1024))+1
    pre,_=core(Pre(norm),[[1,1,1024]],'final')
    _,(u,)=link(g,pre,'final_',[x])
    h,_=read(fusion/'chain/fixed/h_all_1.tflite')
    b=bridge(g,'Quantize',u,'head_input',h.tensor_map[h.inputs[0]])
    _,logits=link(g,h,'tail_',[b])
    g.outputs.extend(logits)
    return g,n

def export(tag,model,start,full=False):
    g,n=model
    path=Path(f'fixed/{tag}.tflite')
    qu.export_quantized_model(n,str(path),np_compat=8)
    h,_=read(path)
    assert list(h.inputs)==list(g.inputs) and list(h.outputs)==list(g.outputs)
    for k,v in g.tensor_map.items():
        if v.type in (6,11):assert v.quant_param==h.tensor_map[k].quant_param and v.data.content==h.tensor_map[k].data.content,(tag,k)
    def io(keys):return [dict(name=k,dims=dims(h,k),type=h.tensor_map[k].type) for k in keys]
    meta=dict(inputs=io(h.inputs),outputs=io(h.outputs),tflite_sha256=digest(path),transform_s=time.monotonic()-start)
    print(tag,meta,flush=True)
    meta.update(run_ncc(tag))
    log=Path(f'logs/{tag}.compile').read_text()
    assert 'has 1 Execution Step(s)' in log and 'Target: MDLA_5_0' in log
    if full:assert log.count('BatchMatMulLayer')>=2 and 'SoftMaxLayer' in log
    meta['ops']=[x.type for x in h.operators]
    meta['sha256']=digest(f'stage/{tag}.dla')
    Path(f'logs/{tag}.json').write_text(json.dumps(meta,indent=2))
def main(argv):
    assert __version__=='3.4.2'
    p=argparse.ArgumentParser()
    p.add_argument('--layers',type=int,nargs='+')
    p.add_argument('--head',action='store_true')
    p.add_argument('--gate',action='store_true')
    p.add_argument('--final',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    torch.set_num_threads(3)
    torch.manual_seed(42)
    ws=weights()
    if args.final:
        for t in [1,128]:
            start=time.monotonic()
            export(f'l22x_{t}',final(t),start,True)
        return
    if args.head:
        start=time.monotonic()
        export('h_all_1',head(),start)
        return
    for i,w in enumerate(ws):
        if not w['linear'] or (args.layers and i not in args.layers):continue
        for t in [1,128]:
            tag=f'l{i}x_{t}'
            if args.resume and Path(f'logs/{tag}.json').exists():continue
            start=time.monotonic()
            export(tag,segment(i,t,ws,args.gate),start,not ws[i+1]['linear'])
