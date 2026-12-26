"""SDK 3.4.2 / NP8。将连续 1t DeltaNet 更新拼到已重校准的 W4A16 图。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import __version__
from .q35_fusion import core, dims, link, read
from .q35_chain import export

TUNED = Path(os.environ['B']) / 'fusion192/tuned19/fixed'
SOURCE = Path(os.environ['PK']) / 'common'
HEADS = 16
DIM = 128
STATE = [HEADS, DIM, DIM]


def parameters():
    values = (SOURCE / 'params').read_text().split()
    cfg = json.loads((Path(os.environ['M']) / 'config.json').read_text())['text_config']
    layers = [name == 'linear_attention' for name in cfg['layer_types']]
    assert layers == [True, True, True, False] * 6 == list(map(bool, map(int, values[24:])))
    assert list(map(int, values[:12])) == [1024,3584,8,2,256,16,16,128,128,4,248320,24]
    assert [cfg[k] for k in ('linear_num_key_heads', 'linear_num_value_heads',
                             'linear_key_head_dim', 'linear_value_head_dim')] == [16,16,128,128]
    weights = torch.from_numpy(np.fromfile(SOURCE / 'text.f32', np.float32))
    p, result = 1024, []
    for i, linear in enumerate(layers):
        p += 2048
        if linear:
            p += 6144 * 4
            result.append((i, weights[p:p+16], weights[p+16:p+32]))
            p += 32 + 128
        else:
            p += 512
    assert p == len(weights)
    return result


def softplus(u):
    # NCC 8.2.31 对本图 Log 路径报 Reshape 校验错误。令 t=exp(-|u|)/(2+exp(-|u|))，
    # log(1+exp(-|u|)) = 2*atanh(t)。t<=1/3，保留到 t^11 的实数截断误差 < 1.1e-7。
    t = torch.sigmoid(-torch.abs(u) - math.log(2))
    s = t * t
    return torch.relu(u) + 2*t*(1+s*(1/3+s*(1/5+s*(1/7+s*(1/9+s/11)))))


class DeltaStep(torch.nn.Module):
    def __init__(self, alog, dt, kernel):
        super().__init__()
        self.kernel = kernel
        self.register_buffer('mult', -alog.exp().reshape(HEADS,1,1))
        self.register_buffer('dt', dt.reshape(HEADS,1,1))

    def forward(self, act, raw, state):
        q = act[:,:,:2048].reshape(HEADS,1,DIM)
        k = act[:,:,2048:4096].reshape(HEADS,1,DIM)
        v = act[:,:,4096:].reshape(HEADS,1,DIM)
        q = q * torch.rsqrt((q*q).sum(-1,keepdim=True)+1e-6) * (16 / math.sqrt(DIM))
        k = k * torch.rsqrt((k*k).sum(-1,keepdim=True)+1e-6)
        beta = torch.sigmoid(raw[:,:,8192:8208].reshape(HEADS,1,1))
        u = raw[:,:,8208:].reshape(HEADS,1,1) + self.dt
        a = state * torch.exp(self.mult * softplus(u))
        # 配对时，合并 k@A 和 q@A。分开时沿用 q@next 的运算顺序。
        if self.kernel == 'paired':
            pair = torch.bmm(torch.cat((k,q),1),a)
            pred = pair[:,:1,:]
        else:
            pred = torch.bmm(k,a)
        corr = (v - pred) * beta
        kt = k.transpose(1,2)
        # 双核 MDLA5.0 上直接双向广播 Mul 串头。显式 Tile 只沿 key 维复制，
        # 再单向广播。保留等价的 K=1 BatchMatMul 作为板端正确性对照。
        if self.kernel == 'bmm':
            nxt = a + torch.bmm(kt,corr)
        else:
            nxt = a + kt*corr.repeat(1,DIM,1)
        if self.kernel == 'paired':
            y = pair[:,1:,:] + (q*k).sum(-1,keepdim=True)*corr
        else:
            y = torch.bmm(q,nxt)
        # 复用原 Gate 的 16 倍输入和 256e-6，不重复做归一化或门控。
        return y.reshape(1,1,2048), nxt, raw[:,:,6144:8192]


def delta_graph(params, j, kernel):
    _, alog, dt = params[j]
    return core(DeltaStep(alog,dt,kernel), [[1,1,6144],[1,1,8224],STATE], f'delta{j}')


def scale(g, k):
    t = g.tensor_map[k]
    assert t.type == 6 and list(t.quant_param.linear.zero_point_vals) == [0]
    return t.quant_param.linear.scale_vals[0]


def projected(g, k):
    dq = [o.outputs[0] for o in g.operators if o.type == 'Dequantize' and o.inputs[0] == k]
    assert len(dq) == 1
    return dq[0]


class ShiftHistory(torch.nn.Module):
    def forward(self, hist, raw):
        return torch.cat((hist[:,1:,:],raw[:,:,:6144]),dim=1)


def shift_history(g, banks, raw):
    # 形状算子没有浮点计算。把所有数据端口设为同一 INT16 量化域，避免反量化再量化。
    sub,_ = core(ShiftHistory(),[[1,3,6144],[1,1,8224]],'history')
    assert {o.type for o in sub.operators} == {'StridedSlice','Concat'}
    assert len(banks)==len(raw)==18
    result=[]
    for j,(src,values) in enumerate(zip(banks,raw)):
        assert scale(g,src)==scale(g,values)
        for t in sub.tensor_map.values():
            if t.type in (2,6):
                assert not t.data.content
                t.type = 6
                t.quant_param.CopyFrom(g.tensor_map[src].quant_param)
        _,(last,) = link(g,sub,f'hist{j}_',[src,values])
        assert dims(g,last)==[1,3,6144]
        result.append(last)
    return result


def group(params, first, count, kernel, prefill=None):
    """跨组仅外送已有的 raw / act 和残差。每层各自保留 3 帧卷积、状态与 GQA KV。"""
    assert 0 <= first < first+count <= len(params)
    # 线性层序号与模型物理层号不同，例如第 3 个从零编号的 Linear 在物理层 4。
    width = 128 if prefill else 1
    if prefill:
        assert first == 0 and count == 18
    valid,selector = None,None
    if first == 0:
        g,n = read(TUNED / f'l0c_{width}.tflite')
        norm,hist = g.inputs
        raw,act = g.outputs
        x0,x2 = norm,hist
    else:
        prev,_ = read(TUNED / f'l{params[first-1][0]}x_1.tflite')
        g,n = read(TUNED / 'l0c_1.tflite')
        del g.operators[:]
        g.tensor_map.clear()
        raw,act = 'raw_in','act_in'
        for name,key in zip((raw,act),prev.outputs[-2:]):
            g.tensor_map[name].CopyFrom(prev.tensor_map[key])
        g.tensor_map['raw_float'].CopyFrom(prev.tensor_map[projected(prev,prev.outputs[-2])])
        op = g.operators.add()
        op.type = 'Dequantize'
        op.inputs.append(raw)
        op.outputs.append('raw_float')
        x0,x2 = raw,act
        del prev
    residual = None
    states,updates,histories,frames = [],[],[],[]
    attention,kv,rope = [],[],[]
    for j in range(first,first+count):
        i = params[j][0]
        step,_ = prefill(params[j]) if prefill else delta_graph(params,j,kernel)
        inputs = [act,projected(g,raw),None]+([valid] if prefill else [])
        args,(y,next_state,z) = link(g,step,f'd{j}_',inputs)
        if prefill:
            valid=args[3]
        states.append(args[2])
        updates.append(next_state)
        if j != first or first == 0:
            frames.append(raw)
        sub,_ = read(TUNED / f'l{i}x_{width}.tflite')
        assert scale(g,raw) == scale(sub,sub.inputs[2])
        # z 已由同一 INT16 原始投影反量化，去掉原来跨图重复的反量化。
        op = sub.operators[0]
        assert op.type == 'Dequantize' and op.inputs[0] == sub.inputs[2]
        sub.inputs[2] = op.outputs[0]
        del sub.operators[0]
        full = j % 3 == 2
        last = j == len(params)-1
        src = [y,residual,z]
        if full:
            src += [None,None] + (rope if rope else [None]*3)
        if not last or prefill:
            src.append(None)
        args,out = link(g,sub,f'x{i}_',src)
        if last and prefill:
            selector=args[-1]
        if j == first:
            x1 = args[1]
        residual = out[0]
        if full:
            attention.extend(args[3:5])
            if not rope:
                rope = args[5:8]
            kv.extend(out[1:3])
        if not last:
            histories.append(args[-1])
            raw,act = out[-2:]
            assert scale(g,raw) == scale(g,histories[-1])
        del sub
    # 保持原 1.9.2 共享端口，input[1] 是残差，input[5:8] 为共享 mask 和 RoPE。
    if kernel=='tile_history':
        assert first==0 and count==18
        frames = shift_history(g,[x2]+histories,frames)
    g.inputs[:] = [x0,x1,x2]+attention[:2]+rope+attention[2:]+states+histories
    if prefill:
        g.inputs.extend([valid,selector])
    g.outputs[:] = [residual]+kv+updates+frames+(out[-4:] if last else [raw,act])
    return g,n


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(params, start, count, kernel):
    tag = f'l{start}r{count}_1'
    begin = time.monotonic()
    g,n = group(params,start,count,kernel)
    full = (start+count)//3 - start//3
    expected = {'bmm':3,'tile':2,'tile_history':2,'paired':1}[kernel]*count + 2*full
    assert sum(o.type=='MatMul' for o in g.operators) == expected
    info = {'kernel':kernel, 'start':start, 'count':count, 'layers':[p[0] for p in params[start:start+count]],
            'si':scale(g,g.inputs[0]), 'so':scale(g,g.outputs[-1 if start+count==18 else -2]),
            'w4':sum(v.type==11 and bool(v.data.content) for v in g.tensor_map.values())}
    export(tag,(g,n),begin,full>0)
    log = Path(f'logs/{tag}.compile').read_text()
    assert log.count('BatchMatMulLayer') == expected, (tag,expected)
    if kernel!='bmm':
        assert log.count('TileLayer') >= count, '不能消掉外积的显式 Tile'
    path = Path(f'logs/{tag}.json')
    meta = json.loads(path.read_text())
    meta.update(info)
    meta['source'] = {p.name:fingerprint(p) for p in
        [TUNED/'l0c_1.tflite'] +
        ([TUNED/f'l{params[start-1][0]}x_1.tflite'] if start else []) +
        [TUNED/f'l{params[j][0]}x_1.tflite' for j in range(start,start+count)]}
    path.write_text(json.dumps(meta,indent=2)+'\n')
    print('MDLA_5_0',tag,meta['w4'],meta['bytes'],flush=True)


def main(argv):
    assert __version__ == '3.4.2'
    p = argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--groups',type=int,default=1)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--kernel',choices=['bmm','tile','tile_history','paired'],default='tile')
    args = p.parse_args(argv)
    if args.start<0 or args.groups<1 or args.count<1 or args.start+args.count*args.groups>18:
        p.error('Linear 层范围必须在 [0,18) 内')
    if args.kernel=='tile_history' and (args.start,args.count,args.groups)!=(0,18,1):
        p.error('三帧历史移位只支持完整 18 层单图')
    if (args.start,args.count,args.groups)!=(0,1,1) and (args.start%3 or args.count%3):
        p.error('除首层对照外，分组必须覆盖完整的三层 Linear 和对应 Full Attention')
    torch.set_num_threads(3)
    params = parameters()
    if args.probe:
        tick = time.monotonic()
        export('delta_probe',delta_graph(params,args.start,args.kernel),tick)
    for j in range(args.groups):
        build(params,args.start+j*args.count,args.count,args.kernel)
