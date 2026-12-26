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
_,model=get_subgraph_from_quantized_model(str(next((root/'fixed/llm/llm_1t1024c').glob('*.tflite'))),True)
runner=Executor(model)
for name in ['math','zh2','paris','en','zh']:
    ids=refs[name]['ids']
    history=[np.zeros((1,8,1024,64),np.int16) for i in range(28)]
    pred=[]
    for pos in range(len(ids)+9):
        idx=ids[pos] if pos<len(ids) else pred[-1]
        mask=np.zeros((1,1,1,1),np.int16)
        past=np.full((1,1,1,1024),-32768,np.int16)
        if pos: past[:,:,:,-pos:]=0
        angle=np.tile(pos/(1000000**(np.arange(32)/32)),2).reshape(1,1,1,64)
        cos,sin=[np.rint(fn(angle)*32767).astype(np.int16) for fn in [np.cos,np.sin]]
        out=runner.run([emb[idx].reshape(1,1,-1),mask,past,cos,sin,*history])
        history=[np.concatenate((a[:,:,1:,:],b),axis=2) for a,b in zip(history,out[1:])]
        if pos>=len(ids)-1:
            pred.append(int(np.argmax(out[0].reshape(-1)[:64402])))
            print(name,pos,pred,tok.decode(pred,skip_special_tokens=False),flush=True)
            if pred[-1]==7: break
