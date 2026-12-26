"""只读运行 3.4.2 的图解释器，对比官方 Torch FP32 的 pooler_output。"""
import os, json, hashlib
from pathlib import Path
import numpy as np
from mtk_llm_sdk.q35_fusion import read, dims
from mtk_converter.python.py_interpreter import PyInterpreter
b=Path(os.environ['B'])
out=Path('logs')
profiles={'1':['vgroup14_0'],'4':[f'vgroup4_{k}' for k in (0,4,8,12)],'14':['vpatch']+[f'vblock{i}' for i in range(12)]+['vmerge']}
results=[]
for profile,keys in profiles.items():
    a={}
    for name in ['dog','portrait']:
        pix=np.fromfile(b/f'ref_{name}.pixels','<f4').reshape(1,256,1536)
        a[name]=np.rint(pix*32767).clip(-32768,32767).astype('int16')
    for key in keys:
        g,n=read(Path('fixed')/(key+'.tflite'))
        f=PyInterpreter(n)
        for name,x in a.items():
            y=f.run([x])[0]
            assert y.dtype==np.float32 and np.isfinite(y).all(),(name,key)
            a[name]=y.astype('float16').astype('float32')
        print(key,list(a['dog'].shape),np.abs(a['dog']).max(),flush=True)
        del f,n,g
    for name,z in a.items():
        ref=np.fromfile(b/f'ref_{name}.vis',np.float32)
        y=z.flatten()
        sim=float(y@ref/np.linalg.norm(y)/np.linalg.norm(ref))
        row=dict(profile=profile,image=name,cosine=sim,rmse=float(np.mean((y-ref)**2)**.5),sha256=hashlib.sha256(y.tobytes()).hexdigest())
        print(row,flush=True)
        results.append(row)
        y.tofile(out/f'{profile}_{name}.vis')
(out/'encoder.json').write_text(json.dumps(results,indent=2))
