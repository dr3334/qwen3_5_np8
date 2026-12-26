"""SDK 3.4.2 / NP8。0.8B 的实验性 128t 分块递归，保留独立 FP32 参照。"""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from . import __version__
from .q35_chain import export
from .q35_fusion import core
from .q35_recurrent import HEADS, DIM, STATE, DeltaStep, group, parameters, softplus, scale


class DeltaBlock(torch.nn.Module):
    def __init__(self, alog, dt):
        super().__init__()
        self.register_buffer('mult', -alog.exp().reshape(HEADS,1,1))
        self.register_buffer('dt', dt.reshape(HEADS,1,1))
        self.register_buffer('prefix',torch.ones(128,128).triu())
        self.register_buffer('lower',torch.ones(1,128,128).tril())
        self.register_buffer('identity',torch.eye(128).reshape(1,128,128))
        # 每个级别只取相邻两个子块之间的依赖，避免相关 K 的高次幂溢出。
        row=torch.arange(128)
        for level in range(7):
            group=row//(1<<level)
            mask=(group[:,None]//2==group[None,:]//2)&(group[:,None]>group[None,:])
            self.register_buffer(f'level{level}',mask.float().unsqueeze(0))

    def forward(self, act, raw, state, valid):
        # 用有效行掩码同时关闭 padding 的衰减和写入，返回最后一个有效行的状态。
        q = act[:,:,:2048].reshape(128,HEADS,DIM).transpose(0,1)
        k = act[:,:,2048:4096].reshape(128,HEADS,DIM).transpose(0,1)
        v = act[:,:,4096:].reshape(128,HEADS,DIM).transpose(0,1)
        q = q * torch.rsqrt((q*q).sum(-1,keepdim=True)+1e-6) * (16/math.sqrt(DIM)) * valid
        k = k * torch.rsqrt((k*k).sum(-1,keepdim=True)+1e-6)
        beta = torch.sigmoid(raw[:,:,8192:8208].reshape(128,HEADS,1).transpose(0,1))*valid
        u = raw[:,:,8208:].reshape(128,HEADS,1).transpose(0,1)+self.dt
        loga = self.mult*softplus(u)*valid
        logp = torch.bmm(loga.reshape(1,HEADS,128),self.prefix.reshape(1,128,128)).reshape(HEADS,128,1)
        p = torch.exp(logp)
        decay = torch.exp(-torch.relu(logp.transpose(1,2).repeat(1,128,1)-logp))
        kt = k.transpose(1,2)
        # 分块下三角求解。已知两个对角子块逆 A、D，左下角更新为 D @ L21 @ A。
        coef = -(torch.bmm(k,kt)*decay*beta)
        inv = self.identity + coef*self.level0
        for level in range(1,7):
            cross = coef*getattr(self,f'level{level}')
            inv = inv + torch.bmm(torch.bmm(inv,cross),inv)
        error = torch.bmm(inv,(v-torch.bmm(k,state)*p)*beta)
        y = torch.bmm(q,state)*p+torch.bmm(torch.bmm(q,kt)*self.lower*decay,error)
        final = state*p[:,127:128,:]+torch.bmm(kt,decay[:,127:128,:].transpose(1,2)*error)
        return y.transpose(0,1).reshape(1,128,2048),final,raw[:,:,6144:8192]


def block_graph(param):
    _,alog,dt=param
    return core(DeltaBlock(alog,dt),[[1,128,6144],[1,128,8224],STATE,[1,128,1]],'delta128')


@torch.no_grad()
def verify(param):
    _,alog,dt=param
    block=DeltaBlock(alog,dt)
    step=DeltaStep(alog,dt,'bmm')
    rows=[]
    state=torch.randn(STATE)*.05
    for index,n in enumerate((1, 2, 63, 127, 128, 128, 128)):
        act=torch.randn(1,128,6144)*.15
        raw=torch.randn(1,128,8224)*1.5
        if index==6:
            act[:,:,2048:4096]=act[:,:1,2048:4096].clone()
            raw[:,:,8192:8208]=8
            raw[:,:,8208:]=-12
        valid=(torch.arange(128)<n).float().reshape(1,128,1)
        y,last,z=block(act,raw,state,valid)
        ys=[]
        for i in range(n):
            yi,state,_=step(act[:,i:i+1],raw[:,i:i+1],state)
            ys.append(yi)
        ref=torch.cat(ys,1)
        assert torch.equal(z,raw[:,:,6144:8192]) and not y[:,n:].count_nonzero()
        row=dict(valid=n,repeated_key=index==6,y_error=(ref-y[:,:n]).abs().max().item(),state_error=(state-last).abs().max().item())
        assert max(row['y_error'],row['state_error'])<.001,row
        rows.append(row)
    print(rows,flush=True)
    Path('logs/block_reference.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    assert __version__=='3.4.2'
    torch.manual_seed(342)
    torch.set_num_threads(3)
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    params=parameters()
    param=params[0]
    verify(param)
    begin=time.monotonic()
    export('delta128',block_graph(param),begin)
    if args.full:
        begin=time.monotonic()
        g,n=group(params,0,18,'block',prefill=block_graph)
        assert len(g.inputs)==55 and len(g.outputs)==53
        assert sum(t.type==11 and bool(t.data.content) for t in g.tensor_map.values())==124
        export('l0p18_128',(g,n),begin,True)
        path=Path('logs/l0p18_128.json')
        meta=json.loads(path.read_text())
        meta.update(solver='block_triangular',si=scale(g,g.inputs[0]),so=scale(g,g.outputs[-1]),w4=124)
        path.write_text(json.dumps(meta,indent=2)+'\n')
        print('128t single graph',meta['bytes'],flush=True)
