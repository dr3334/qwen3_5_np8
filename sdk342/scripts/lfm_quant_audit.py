"""读取 SDK 实际量化图。按投影记录权重、偏置、尺度，按层检查 INT16 状态。"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from mtk_converter.python.utils import tensor_utils as tu
from mtk_llm_sdk.utils import quantized_model_utils as qu
from safetensors import safe_open

from lfm_fast_graph import CONV, converter_version, require, sdk_version, sha, shape


def key(i, name):
    if i == 14:
        require(name == 'lm_head/weight', 'Tail 权重名变化')
        return 'lm_head.weight'
    root, index, kind, proj, suffix = name.split('/')
    require((root,index,suffix) == ('layers','0','weight'), '每个文件应只有一层')
    if kind == 'mlp':
        kind = 'feed_forward'
        proj = {'gate_proj':'w1', 'up_proj':'w3', 'down_proj':'w2'}[proj]
    elif i in CONV:
        kind = 'conv'
    elif proj == 'o_proj':
        proj = 'out_proj'
    return f'model.layers.{i}.{kind}.{proj}.weight'


def inspect_weight(t, fp, target):
    import torch
    data = tu.get_numpy_data(t)
    p = t.quant_param.linear
    scales = np.asarray(p.scale_vals, dtype=np.float32)[:,None]
    offsets = np.asarray(p.zero_point_vals, dtype=np.float32)[:,None]
    require(len(scales) == len(offsets) == len(data) and list(p.dimensions) == [0]
            and np.isfinite(scales).all() and (scales > 0).all(), '逐输出通道量化异常')
    bits = 4 if t.type == 11 else 8
    require(data.dtype == np.int8 and (bits == 8 or (-8 <= data.min() and data.max() < 8)),
            'FC 权重取值异常')
    stats = dict(bits=bits, shape=shape(t), values_sha256=sha(t.data.content),
                 params_sha256=sha(t.quant_param.SerializeToString()), axis=0,
                 zero_min=int(offsets.min()), zero_max=int(offsets.max()),
                 scale_min=float(scales.min()), scale_max=float(scales.max()))
    if fp is None:
        return stats
    require(data.shape == tuple(fp.get_shape()), '权重源形状不符')
    saved = np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=data.shape)
    sums = np.zeros(4,dtype=np.float64)
    for start in range(0,len(data),512):
        sl = slice(start,start+512)
        ref = fp[sl].to(torch.float32).numpy()
        approx = (data[sl].astype(np.float32)-offsets[sl])*scales[sl]
        require(np.isfinite(approx).all() and np.isfinite(ref).all(), '权重非有限')
        saved[sl] = approx
        sums += [np.sum(x,dtype=np.float64) for x in
                 (ref*ref, approx*approx, (ref-approx)**2, ref*approx)]
    saved.flush()
    a,b,c,d = sums
    stats.update(relative_l2=float(np.sqrt(c/a)), cosine=float(d/np.sqrt(a*b)))
    return stats


def run(folder, out, original=None, export=None):
    require(str(sdk_version)=='3.4.2' and str(converter_version)=='8.16.0','SDK / Converter 版本不符')
    if export:
        export.mkdir()
        source = safe_open(str(original/'model.safetensors'),framework='pt')
    weights, layers = {}, []
    for i in range(15):
        file = folder/'llm'/f'quant_{i}.tflite'
        g, model = qu.get_subgraph_from_quantized_model(str(file), True)
        def info(k):
            t = g.tensor_map[k]
            q = t.quant_param.linear
            require(t.type==6 and len(q.scale_vals)==len(q.zero_point_vals)==1 and
                    q.scale_vals[0]>0 and np.isfinite(q.scale_vals[0]), 'INT16 参数异常 '+k)
            return dict(scale=q.scale_vals[0], zero=q.zero_point_vals[0])
        row = dict(layer=i, kind='tail' if i==14 else 'conv' if i in CONV else 'attn',
                   graph_sha256=sha(file.read_bytes()), input=info(g.inputs[0]), output=info(g.outputs[0]))
        if i!=14:
            for offset,side in enumerate(('key','value')):
                state=info(g.inputs[4+offset])
                require(state==info(g.outputs[1+offset]), f'{i} {side} 缓存回写量化不同')
                row[side]=state
        acts={}
        for name,t in g.tensor_map.items():
            if not t.data.content and t.type==6:
                acts[name]=info(name)
        row['activations']=acts
        layers.append(row)
        for op in g.operators:
            if op.type!='FullyConnected':
                continue
            name=key(i,op.inputs[1])
            require(name not in weights,'重复投影 '+name)
            source_key='model.embed_tokens.weight' if i==14 else name
            t=g.tensor_map[op.inputs[1]]
            w=inspect_weight(t, source.get_slice(source_key) if export else None,
                             export/(name+'.npy') if export else None)
            bias=g.tensor_map[op.inputs[2]]
            w.update(layer=i, bias_sha256=sha(bias.data.content), bias_nonzero=any(bias.data.content),
                     bias_params_sha256=sha(bias.quant_param.SerializeToString()))
            weights[name]=w
        del g,model
        gc.collect()
    require(len(weights)==83,'FC 权重总数变化')
    h=hashlib.sha256()
    with (folder/'llm/embedding_int16.bin').open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    doc=dict(embedding_sha256=h.hexdigest(), layers=layers, weights=weights)
    out.write_text(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('AUDITED',folder,len(weights),'FC',len(layers),'chunks',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--original',type=Path)
    p.add_argument('--export',type=Path)
    a=p.parse_args()
    require(bool(a.original)==bool(a.export),'需同时指定参考权重与输出路径')
    run(a.folder,a.output,a.original,a.export)
