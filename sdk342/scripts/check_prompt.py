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
# 使用同一条板端输出作前缀，逐位置比较量化图的 argmax，首个分歧之前等价于自由生成。
cases=json.loads((v/'results.json').read_text())['NP'+ver]['cases']
for case in cases:
    name=case['name']
    if name not in ('math','zh2'): continue
    prompt=refs[name]['ids']
    expected=case['generated_ids']
    seq=prompt+expected[:-1]
    n=len(seq)
    x=np.zeros((1,128,1024),np.int16)
    x[0,:n]=emb[seq]
    a=np.arange(128)
    angle=np.tile(a[:,None]/(1000000**(np.arange(32)/32)),2).reshape(1,1,128,64)
    cos,sin=[np.rint(fn(angle)*32767).astype(np.int16) for fn in [np.cos,np.sin]]
    mask=np.triu(np.full((1,1,128,128),-32768,np.int16),k=1)
    past=np.full((1,1,1,1024),-32768,np.int16)
    history=[np.zeros((1,8,1024,64),np.int16) for i in range(28)]
    print(name,'start',flush=True)
    out=runner.run([x,mask,past,cos,sin,*history])
    tokens=np.argmax(out[0][0,len(prompt)-1:n,:64402],axis=-1).tolist()
    print(name,'pred',tokens, 'prefix_len',next((i for i,(u,w) in enumerate(zip(tokens,expected)) if u!=w),len(tokens)),'text',tok.decode(tokens,skip_special_tokens=False),flush=True)
