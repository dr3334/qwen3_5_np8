"""复用 SDK 3.4.2 既有的 W4A16 投影，插入 FP 注意力并保留独立新 KV 输出。"""
from pathlib import Path
import os,sys,hashlib,json
import torch, numpy as np, mtk_converter
from mtk_llm_sdk import __version__
from mtk_llm_sdk.utils import quantized_model_utils as qu
from mtk_llm_sdk.q35 import run_ncc

base=Path(os.environ['Z'])/'off'
assert __version__=='3.4.2'
def weights():
    cfg=(base/'stage/params').read_text().split()
    assert list(map(int,cfg[:12]))==[1024,3584,8,2,256,16,16,128,128,4,248320,24]
    w=np.fromfile(base/'stage/text.f32',np.float32)
    p=1024
    result={}
    for i,linear in enumerate(map(int,cfg[24:])):
        p+=2048
        if linear:
            p+=6144*4+32+128
        else:
            result[i]=torch.from_numpy(w[p:p+512].reshape(2,256).copy())+1
            p+=512
    assert p==len(w) and len(result)==6
    return result

class GQA(torch.nn.Module):
    def __init__(self,t,w):
        super().__init__()
        self.t=t
        self.register_buffer('qw',w[0])
        self.register_buffer('kw',w[1])
    def prepare(self,x,w,co,si):
        a=x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)*w
        l,r=a[:,:,:32],a[:,:,32:64]
        return torch.cat([l*co-r*si,r*co+l*si,a[:,:,64:]],-1)
    def forward(self,x,kpast,vpast,mask,co,si):
        t=self.t
        # 8 个 Q 头按 [q,gate] 交错。每 4 个 Q 头共享 1 个 KV 头。
        qg=x[:,:,:4096].reshape(t,8,512)
        q=self.prepare(qg[:,:,:256],self.qw,co,si)
        k=self.prepare(x[:,:,4096:4608].reshape(t,2,256),self.kw,co,si).transpose(0,1)
        v=x[:,:,4608:].reshape(t,2,256).transpose(0,1)
        q=q.transpose(0,1).reshape(2,4*t,256)
        keys=torch.cat([kpast,k],1)
        vals=torch.cat([vpast,v],1)
        prob=torch.softmax((q@keys.transpose(1,2))*(1./16)+mask,-1)
        y=(prob@vals).reshape(8,t,256).transpose(0,1)
        return (y*torch.sigmoid(qg[:,:,256:])).reshape(1,t,2048),k,v

def read(file):
    return qu.get_subgraph_from_quantized_model(str(file),return_nrpmodel=True)
def dims(g,k):return [d.dim_value for d in g.tensor_map[k].shape.dims]
def append(g,sub,prefix):
    for name,x in sub.tensor_map.items():
        g.tensor_map[prefix+name].CopyFrom(x)
    ops=[]
    for o in sub.operators:
        a=type(o)()
        a.CopyFrom(o)
        for field in [a.inputs,a.outputs]:
            field[:]=[prefix+k if k else k for k in field]
        ops.append(a)
    return ops,prefix+sub.inputs[0],prefix+sub.outputs[0]
def join(g,i,t):
    q,_=read(base/f'fixed/l{i}q_{t}.tflite')
    o,_=read(base/f'fixed/l{i}o_{t}.tflite')
    qops,qi,qo=append(g,q,'q_')
    oops,oi,oo=append(g,o,'o_')
    assert dims(g,qo)==dims(g,g.inputs[0]) and dims(g,oi)==dims(g,g.outputs[0])
    for j,x in enumerate(qops):g.operators.insert(j,x)
    def bridge(kind,src,dst,idx):
        op=type(g.operators[0])()
        op.type=kind
        op.inputs.append(src)
        op.outputs.append(dst)
        g.operators.insert(idx,op)
    bridge('Dequantize',qo,g.inputs[0],len(qops))
    bridge('Quantize',g.outputs[0],oi,len(g.operators))
    g.operators.extend(oops)
    g.inputs[0]=qi
    g.outputs[0]=oo
def build(i,t,w):
    tag=f'l{i}a_{t}'
    shapes=[[1,t,5120],[2,1024-t,256],[2,1024-t,256],[1,4*t,1024],[t,1,32],[t,1,32]]
    torch.jit.trace(GQA(t,w),tuple(torch.randn(s) for s in shapes),check_trace=False).save('gqa.pt')
    c=mtk_converter.PyTorchConverter.from_script_module_file('gqa.pt',input_shapes=shapes,experimental_debug_tensor_names=True)
    c.convert_to_tflite(output_file=f'fixed/{tag}_core.tflite')
    g,n=read(f'fixed/{tag}_core.tflite')
    assert [dims(g,k) for k in g.inputs]==shapes
    print('core',g.inputs,g.outputs,flush=True)
    join(g,i,t)
    path=Path(f'fixed/{tag}.tflite')
    qu.export_quantized_model(n,str(path),np_compat=8)
    h,_=read(path)
    for k in list(g.inputs)+list(g.outputs):
        assert dims(g,k)==dims(h,k)
    assert list(h.inputs)==list(g.inputs) and list(h.outputs)==list(g.outputs)
    r=run_ncc(tag)
    log=Path(f'logs/{tag}.compile').read_text()
    assert 'has 1 Execution Step(s)' in log and 'Target: MDLA_5_0' in log
    assert log.count('BatchMatMulLayer')==2 and 'SoftMaxLayer' in log
    def io(keys):
        return [dict(name=k,dims=dims(h,k),type=h.tensor_map[k].type) for k in keys]
    r.update(inputs=io(h.inputs),outputs=io(h.outputs),sha256=hashlib.sha256(Path(f'stage/{tag}.dla').read_bytes()).hexdigest())
    return r
if __name__=='__main__':
    rows=[]
    for i,w in weights().items():
        if sys.argv[1:] and str(i) not in sys.argv[1:]:continue
        for t in [1,128]:
            rows.append(build(i,t,w))
            print(rows[-1],flush=True)
    Path('logs/compile.json').write_text(json.dumps(rows,indent=2))
