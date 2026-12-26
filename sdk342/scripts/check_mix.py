import os,json,numpy as np,time,sys
from pathlib import Path
os.environ['MTKCVTR_DISABLE_DELEGATOR']='1'
from mtk_llm_sdk.utils.quantized_model_utils import get_subgraph_from_quantized_model
from mtk_converter.python.tools.executor import Executor
from tokenizers import Tokenizer
v=Path(os.environ['V'])
tok=Tokenizer.from_file(os.environ['M']+'/tokenizer.json')
ver=sys.argv[1]
root=Path('np'+ver)
emb=np.fromfile(root/'quant/llm/embedding_int16.bin',dtype=np.int16).reshape(-1,1024)
refs=json.loads((v/'evidence/refs.json').read_text())
_,model=get_subgraph_from_quantized_model(str(next((root/'fixed/llm/llm_128t1024c').glob('*.tflite'))),True)
runner=Executor(model)
_,decode_model=get_subgraph_from_quantized_model(str(next((root/'fixed/llm/llm_1t1024c').glob('*.tflite'))),True)
decoder=Executor(decode_model)
cases=json.loads((v/'results.json').read_text())['NP'+ver]['cases']
for case in cases:
    name=case['name']
    if name not in ('math','zh2'): continue
    ids=refs[name]['ids']
    n=len(ids)
    history=[np.zeros((1,8,1024,64),np.int16) for i in range(28)]
    pred=[]
    for step in range(8):
        if step==0:
            x=np.zeros((1,128,1024),np.int16)
            x[0,-n:]=emb[ids]
            pos=np.maximum(np.arange(128)-128+n,0)
            mask=np.triu(np.full((1,1,128,128),-32768,np.int16),k=1)
            mask[:,:,:,:128-n]=-32768
            past=np.full((1,1,1,1024),-32768,np.int16)
        else:
            x=emb[pred[-1]].reshape(1,1,-1)
            pos=np.array([n+step-1])
            mask=np.zeros((1,1,1,1),np.int16)
            past[:,:,:,-(n+step-1):]=0
        angle=np.tile(pos[:,None]/(1000000**(np.arange(32)/32)),2).reshape(1,1,-1,64)
        cos,sin=[np.rint(fn(angle)*32767).astype(np.int16) for fn in [np.cos,np.sin]]
        out=(decoder if step else runner).run([x,mask,past,cos,sin,*history])
        count=1 if step else n
        history=[np.concatenate((a[:,:,count:,:],b[:,:,-count:,:]),axis=2) for a,b in zip(history,out[1:])]
        pred.append(int(np.argmax(out[0][0,-1,:64402])))
        print(name,step,pred,tok.decode(pred,skip_special_tokens=False),flush=True)
        if pred[-1]==7: break
