"""三类图分开验证。CPU 独立使用 PyTorch depthwise conv、RMSNorm 和未合并的 W4 子图。"""
from mtk_llm_sdk.q35_fusion import *
from mtk_converter.python.py_interpreter import PyInterpreter
import csv
torch.set_num_threads(2)
torch.set_grad_enabled(False)
scales={x.split()[0]:list(map(float,x.split()[-2:])) for x in (base/'stage/graphs').read_text().splitlines()}
def quant(x,s):return np.clip(np.rint(x/s),-32768,32767).astype(np.int16)
def ip(f):return PyInterpreter(read(f)[1])
def cosine(a,b):
    a=a.astype('float64').ravel();b=b.astype('float64').ravel()
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
def half(a):return a.astype(np.float16).astype(np.float32)
def align(i,w):
    linear=w['linear']
    hist=np.zeros((1,3,6144),np.int16)
    bank=[np.zeros((2,1024,256),'float32') for _ in range(2)]
    qs,os_,gs=[np.load(base/f'cal/l{i}{k}.npy') for k in 'qog']
    pos=0
    def metric(kind,a,b,kv=1.):
        r=dict(layer=i,graph=kind,t=t,valid=n,past=pos,cosine=cosine(a,b),max_abs=float(np.abs(a-b).max()),kv_cosine=kv)
        print(r,flush=True)
        assert r['cosine']>.999 and kv>.999
        return r
    for t,steps in [(128,[3,128]),(1,[1,1])]:
        a,q,c,p,g,o,f=[f'l{i}{k}_{t}' for k in 'aqcpgof']
        qi,qo=scales[q]
        oi,oo=scales[o]
        gi,go=scales[g]
        old_a=ip((base if linear else previous)/f'fixed/{q if linear else a}.tflite')
        old_g=ip(base/f'fixed/{g}.tflite')
        if linear:
            old_o=ip(base/f'fixed/{o}.tflite')
            conv=ip(Path('fixed')/f'{c}.tflite')
        fused=ip(Path('fixed')/f'{p if linear else f}.tflite')
        for n in steps:
            def valid(data):
                x=np.zeros((1,t,data.shape[-1]),'float32')
                x[0,:n]=data[pos:pos+n]
                return x
            x=quant(valid(qs),qi)
            # 控制不同子图输入一致，使用相同的 FP16 残差。实际端到端另测。
            hidden=half(valid(gs)*.075)
            if linear:
                raw=old_a.run([x])[0]
                a1,y=conv.run([x,hist])
                assert np.array_equal(raw,a1)
                seq=np.concatenate([hist,raw[:,:n,:6144]],1)
                inp=torch.from_numpy(seq.astype(np.float32)*qo).transpose(1,2)
                ref=torch.nn.functional.silu(torch.nn.functional.conv1d(inp,w['conv'][:,None],groups=6144))
                yield metric('c',ref.transpose(1,2).numpy(),y[:,:n])
                hist=seq[:,-3:].copy()
                u=quant(valid(os_),oi)
                o1=old_o.run([u])[0]
                result=fused.run([u,hidden])[0]
                kv=1.
            else:
                cap=1024-t
                mask=np.full((t,1024),-10000,np.float32)
                mask[:,:pos]=0
                for j in range(t):mask[j,cap:cap+min(n,j+1)]=0
                angle=np.arange(pos,pos+t).reshape(t,1,1)*1.e7**(-np.arange(32)/32.)
                args=[x,*[k[:,:cap].copy() for k in bank],np.tile(mask,(1,4,1)),half(np.cos(angle)),half(np.sin(angle))]
                o1,k,v=old_a.run(args)
                result,k2,v2=fused.run([*args,hidden])
                kv=min(cosine(k[:,:n],k2[:,:n]),cosine(v[:,:n],v2[:,:n]))
                for b,step in zip(bank,[k,v]):b[:,pos:pos+n]=half(step[:,:n])
            r=hidden+o1.astype(np.float32)*oo
            norm=torch.nn.functional.rms_norm(torch.from_numpy(r),(1024,),w['post'],1e-6)
            expect=r+old_g.run([quant(norm.numpy(),gi)])[0].astype(np.float32)*go
            yield metric('p' if linear else 'f',expect[:,:n],result[:,:n],kv)
            pos+=n
with open('logs/align.csv','w',newline='') as file:
    wr=None
    for i,w in enumerate(weights()):
        for row in align(i,w):
            if wr is None:
                wr=csv.DictWriter(file,fieldnames=row)
                wr.writeheader()
            wr.writerow(row)
            file.flush()
