"""Qwen3.5-0.8B 静态 256 RGB 视觉图。仅在独立的 SDK 3.4.2 overlay 调用。"""
from .q35_fusion import core, link, bridge, read, dims, digest, qu, run_ncc, Plus
from . import __version__
import os, json, time, argparse
from pathlib import Path
import torch
import numpy as np

class Norm(torch.nn.Module):
    def __init__(self,wb,merger=False):
        super().__init__()
        self.register_buffer('w',wb[0])
        self.register_buffer('b',wb[1])
        self.merger=merger
    def forward(self,x):
        y=x-x.mean(-1,keepdim=True)
        if self.merger:
            # MT8792 MDLA5.0 的 FP16 路径，末层中心化值可超过 2300。
            # 先缩小 32 倍再平方，归约后还原方差，保留原始 epsilon。
            small=y*(1./32.)
            variance=(small*small).mean(-1,keepdim=True)*1024.
        else:
            variance=(y*y).mean(-1,keepdim=True)
        z=y*torch.rsqrt(variance+1e-6)*self.w+self.b
        return z.reshape(1,64,3072) if self.merger else z

class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Patch 已按 2×2 合并次序排列，行列频率对应官方 2D RoPE。
        i=torch.arange(256)
        rc=torch.stack((i//32*2+(i%4)//2,i//4%8*2+i%2),1).float()
        angles=(rc[:,:,None]*torch.pow(10000.,-torch.arange(16).float()/16)).reshape(256,1,32)
        self.register_buffer('cosine',angles.cos())
        self.register_buffer('sine',angles.sin())
    def rotate(self,x):
        a=x[:,:,:32]
        b=x[:,:,32:]
        return torch.cat((a*self.cosine-b*self.sine,b*self.cosine+a*self.sine),-1)
    def forward(self,x):
        q=self.rotate(x[:,:,:768].reshape(256,12,64)).transpose(0,1)
        k=self.rotate(x[:,:,768:1536].reshape(256,12,64)).transpose(0,1)
        v=x[:,:,1536:].reshape(256,12,64).transpose(0,1)
        p=torch.softmax((q@k.transpose(1,2))*0.125,-1)
        return (p@v).transpose(0,1).reshape(1,256,768)

class Activation(torch.nn.Module):
    def __init__(self,exact=False):
        super().__init__()
        self.exact=exact
    def forward(self,x):
        if self.exact:
            return torch.nn.functional.gelu(x)
        return (x*0.5)*(1.+torch.tanh(0.7978845608028654*x*(1.+0.044715*x*x)))

class Position(torch.nn.Module):
    def __init__(self,p):
        super().__init__()
        self.register_buffer('pos',p)
    def forward(self,x):
        return x+self.pos

def apply(g,sub,tag,*ins):
    return link(g,sub,tag+'_',list(ins))[1][0]

def fc(g,x,name,tag,source=None):
    sub,_=read((source or base)/f'fixed/{name}.tflite')
    assert dims(g,x)==dims(sub,sub.inputs[0])
    q=bridge(g,'Quantize',x,tag+'_q',sub.tensor_map[sub.inputs[0]])
    out=apply(g,sub,tag,q)
    target=type(g.tensor_map[x])()
    target.CopyFrom(g.tensor_map[x])
    target.shape.CopyFrom(g.tensor_map[out].shape)
    return bridge(g,'Dequantize',out,tag+'_y',target)

def block(i,w,att,act,add,source=None):
    g,n=core(Norm(w[2*i]),[[1,256,768]],'norm')
    x=g.inputs[0]
    qkv=fc(g,g.outputs[0],f'v{i}q_256','qkv',source)
    a=apply(g,att,'att',qkv)
    y=fc(g,a,f'v{i}o_256','out',source)
    x=apply(g,add,'skip',x,y)
    norm,_=core(Norm(w[2*i+1]),[[1,256,768]],'norm')
    z=apply(g,norm,'post',x)
    z=fc(g,z,f'v{i}g_256','up',source)
    z=apply(g,act,'act',z)
    z=fc(g,z,f'v{i}d_256','down',source)
    v=apply(g,add,'skip2',x,z)
    g.outputs[:]=[v]
    return g,n

def patch(p):
    g,n=read(base/'fixed/patch_256.tflite')
    add,_=core(Position(p),[[1,256,768]],'pos')
    x=bridge(g,'Dequantize',g.outputs[0],'patchfp',add.tensor_map[add.inputs[0]])
    y=apply(g,add,'position',x)
    g.outputs[:]=[y]
    return g,n

def merger(w):
    g,n=core(Norm(w[-1],True),[[1,256,768]],'mergenorm')
    x=fc(g,g.outputs[0],'merge1_64','fc1')
    act,_=core(Activation(True),[[1,64,3072]],'gelu')
    x=apply(g,act,'gelu',x)
    x=fc(g,x,'merge2_64','fc2')
    g.outputs[:]=[x]
    return g,n

def export(name,parts,attentions):
    g,n=parts
    path=Path('fixed')/(name+'.tflite')
    qu.export_quantized_model(n,str(path),np_compat=8)
    h,_=read(path)
    assert list(g.inputs)==list(h.inputs) and list(g.outputs)==list(h.outputs)
    for k,tensor in g.tensor_map.items():
        if tensor.data.content and tensor.type in (6,9,11):
            t=h.tensor_map[k]
            assert tensor.data.content==t.data.content and tensor.quant_param==t.quant_param
    def io(keys):
        return [dict(dims=dims(h,k),type=h.tensor_map[k].type) for k in keys]
    meta=dict(name=name,inputs=io(h.inputs),outputs=io(h.outputs),tflite_sha256=digest(path),ops=[x.type for x in h.operators])
    print('GRAPH',name,meta['inputs'],meta['outputs'],flush=True)
    meta.update(run_ncc(name))
    log=Path(f'logs/{name}.compile').read_text()
    assert 'has 1 Execution Step(s)' in log and 'Target: MDLA_5_0' in log
    if attentions:
        assert log.count('BatchMatMulLayer')>=2*attentions and log.count('SoftMaxLayer')>=attentions
    meta['sha256']=digest(f'stage/{name}.dla')
    Path(f'logs/{name}.json').write_text(json.dumps(meta,indent=2))
    print('MDLA',name,meta['seconds'],meta['bytes'],flush=True)

def main(argv):
    global base
    assert __version__=='3.4.2'
    a=argparse.ArgumentParser()
    a.add_argument('--layers',nargs='+',type=int,default=list(range(12)))
    a.add_argument('--ends',action='store_true')
    a.add_argument('--join',nargs='+',type=int)
    a.add_argument('--precision',choices=['w8','w4','mix','cal4'],default='w4')
    opt=a.parse_args(argv)
    base=Path(os.environ['B'])
    w8=base
    if opt.precision!='w8':base=base/'w4'
    if opt.precision=='cal4':
        base=Path(os.environ['Q35_CAL4'])
        assert len(json.loads((base/'calibration.json').read_text()))==51
    # Titan 1 两图敏感度扫描的可选实验，视觉 4 个 block 保留 W8，其余用 W4。
    sensitive={0,2,10,11} if opt.precision=='mix' else set()
    cfg=json.loads((Path(os.environ['M'])/'config.json').read_bytes())
    v=cfg['vision_config']
    assert cfg['model_type']=='qwen3_5' and [v[k] for k in ('depth','hidden_size','num_heads','out_hidden_size','spatial_merge_size','patch_size','temporal_patch_size')]==[12,768,12,1024,2,16,2]
    assert not v.get('deepstack_visual_indexes')
    torch.set_num_threads(3)
    arr=torch.from_numpy(np.fromfile(base/'stage/vision.f32',np.float32))
    pos=arr[:256*768].reshape(1,256,768)
    w=arr[256*768:].reshape(25,2,768)
    if opt.join:
        tags=['vpatch']+[f'vblock{i}' for i in range(12)]+['vmerge']
        for span in opt.join:
            assert 1<=span<=14
            for left in range(0,len(tags),span):
                group=tags[left:left+span]
                g,n=read(f'fixed/{group[0]}.tflite')
                x=g.outputs[0]
                for key in group[1:]:
                    sub,_=read(f'fixed/{key}.tflite')
                    x=apply(g,sub,key,x)
                g.outputs[:]=[x]
                export(f'vgroup{span}_{left}',(g,n),sum('block' in key for key in group))
        return
    att,_=core(Attention(),[[1,256,2304]],'attention')
    act,_=core(Activation(),[[1,256,3072]],'activation')
    add,_=core(Plus(),[[1,256,768]]*2,'addition')
    for i in opt.layers:
        assert 0<=i<12
        source=w8 if i in sensitive else base
        export(f'vblock{i}',block(i,w,att,act,add,source),1)
    if opt.ends:
        export('vpatch',patch(pos),0)
        export('vmerge',merger(w),0)
