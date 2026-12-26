import os
from types import SimpleNamespace
from safetensors import safe_open
from mtk_llm_sdk.models.llm.modeling_lfm25 import Lfm25ShortConv
import torch
import torch.nn.functional as F
import json
torch.manual_seed(1234)
root=os.environ.get('M','/mnt/d/qwen3_5_np8/models/LFM2.5-230M')+'/'
config=SimpleNamespace(**json.load(open(root+'lfm25_eval.json')))
with safe_open(root+'model.safetensors',framework='pt') as f,torch.inference_mode():
    print(list(f.keys())[:16])
    for i,typ in enumerate(config.layer_types):
        if typ!='conv': continue
        c=Lfm25ShortConv(config,None,i,jit_trace=True).eval()
        for name,param in c.named_parameters():
            param.copy_(f.get_tensor(f'model.layers.{i}.conv.{name}'))
        x=torch.randn(1,138,1024)
        b,g,h=c.in_proj(x).chunk(3,dim=-1)
        y=c.out_proj(F.conv1d((b*h).transpose(1,2),c.conv.weight,padding=2,groups=1024)[:,:,:138].transpose(1,2)*g)
        cache=torch.zeros(1,8,1024,64)
        k=v=cache
        outs=[]
        for z in (x[:,:128],*x[:,128:].split(1,dim=1)):
            o,ck,cv=c(z,past_key=k,past_value=v)
            k=torch.cat([k,ck],dim=2)[:,:,-1024:]
            v=torch.cat([v,cv],dim=2)[:,:,-1024:]
            outs.append(o)
        pred=torch.cat(outs,dim=1)
        rel=(torch.linalg.norm(pred-y)/torch.linalg.norm(y)).item()
        print(i,rel,F.cosine_similarity(pred,y,dim=-1).min().item())
        assert rel<1e-5
