"""在独立的 3.4.2 overlay 内检验正式递归代码，FP64 只作参考，不计设备性能。"""
import math
import torch
from mtk_llm_sdk import __version__
from mtk_llm_sdk.q35_recurrent import DeltaStep, parameters
from mtk_llm_sdk.q35_prefill import verify

assert __version__ == '3.4.2'
torch.manual_seed(342)
torch.set_num_threads(2)
params=parameters()
assert len(params)==18
mx=[0.,0.,0.,0.]
for layer,alog,dt in params:
    state=.04*torch.randn(16,128,128)
    act=.15*torch.randn(1,1,6144)
    raw=1.5*torch.randn(1,1,8224)
    t,ts,_=DeltaStep(alog,dt,'tile')(act,raw,state)
    p,ps,_=DeltaStep(alog,dt,'paired')(act,raw,state)
    q,k,v=[x.reshape(16,1,128).double() for x in act.chunk(3,dim=-1)]
    q=q*((q*q).sum(-1,keepdim=True)+1.e-6).rsqrt()*(16/math.sqrt(128))
    k=k*((k*k).sum(-1,keepdim=True)+1.e-6).rsqrt()
    beta=raw[:,:,8192:8208].double().reshape(16,1,1).sigmoid()
    u=raw[:,:,8208:].double().reshape(16,1,1)+dt.double().view(16,1,1)
    alpha=(-alog.double().exp().view(16,1,1)*torch.nn.functional.softplus(u)).exp()
    ok,oq=torch.bmm(torch.cat([k,q],dim=1),state.double()).chunk(2,dim=1)
    delta=beta*(v-alpha*ok)
    o=(alpha*oq+(k*q).sum(-1,keepdim=True)*delta).reshape_as(p)
    new=alpha*state.double()+k.transpose(1,2)*delta
    err=[(p-t).abs().max(),(ps-ts).abs().max(),(p-o).abs().max(),(ps-new).abs().max()]
    mx=[max(a,b.item()) for a,b in zip(mx,err)]
print('max abs (paired-tile y, paired-tile next, paired-FP64 y, paired-FP64 next)',mx)
assert max(mx)<1.e-5
torch.manual_seed(342)
torch.set_num_threads(3)
verify(params[0])
print('PASS 18 层单步配对和 7 组 128t 有效行对照')
