"""LFM2.5-230M，SDK 3.4.2 + Converter 8.16.0。只重写定形后的量化图，原图只读。"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
from mtk_llm_sdk import __version__ as sdk_version
from mtk_llm_sdk.utils import quantized_model_utils as qu
from mtk_converter import __version__ as converter_version
from mtk_converter.python.utils import operator_utils as ou, tensor_utils as tu

CONV = (0,1,3,5,7,9,11,13)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def shape(t):
    return [int(d.dim_value) for d in t.shape.dims]


def reshape(t, dims):
    del t.shape.dims[:]
    for d in dims:
        t.shape.dims.add(dim_value=d)


def emit(g, kind, srcs, result, like, dims, **attrs):
    op = g.operators.add(type=kind)
    op.inputs[:] = srcs
    op.outputs[:] = [result]
    for key, v in attrs.items():
        (ou.set_bool_attr if isinstance(v,bool) else ou.set_int_attr)(op,key,v)
    t = g.tensor_map[result]
    t.CopyFrom(g.tensor_map[like])
    t.ClearField('data')
    reshape(t,dims)
    return result


def const(g, name, data):
    require(name not in g.tensor_map, '常量名冲突 '+name)
    tu.set_numpy_data(g.tensor_map[name],np.asarray(data,np.int32))
    return name


def view(g, src, dest, dims):
    return emit(g,'Reshape',[src,const(g,dest+'_shape',dims)],dest,src,dims)


def cut(g, src, dst, begin, end):
    size = [j-i for i,j in zip(begin,end)]
    return emit(g,'StridedSlice',[src,const(g,dst+'_begin',begin),const(g,dst+'_end',end),
                const(g,dst+'_stride',[1]*len(end))],dst,src,size,begin_mask=0,end_mask=0,
                ellipsis_mask=0,new_axis_mask=0,shrink_axis_mask=0)


def pick(g, method):
    """全词表 64402 > 8192。按连续的 26 组做局部和全局选择，排除对齐区。"""
    logits = g.outputs[0]
    require(shape(g.tensor_map[logits])==[1,1,65536], '词表形状不符')
    if method=='raw':
        return
    valid = cut(g,logits,'valid_scores',[0,0,0],[1,1,64402])
    axis = const(g,'axis_2',2)
    if method=='single':
        g.outputs[0] = emit(g,'ArgMax',[valid,axis],'winner',axis,[1,1],keep_dims=False)
        return
    x = view(g,valid,'blocks',[1,26,2477])
    cols = emit(g,'ArgMax',[x,axis],'cols',axis,[1,26],keep_dims=False)
    maxima = emit(g,'ReduceMax',[x,const(g,'max_axis',[2])],'maxima',x,[1,26],keep_dims=False)
    row = emit(g,'ArgMax',[view(g,maxima,'max_table',[1,1,26]),axis],'row',axis,[1,1],keep_dims=False)
    g.outputs[0] = emit(g,'Concat',[row,cols],'winner',axis,[1,27],axis=1)


def tail(g):
    """将一个 INT16 one-hot 紧接在 cos 后。前 128 行送 RoPE，末两行是选择向量。"""
    ts=g.tensor_map
    require(shape(ts['cos'])==[1,1,128,64] and
            abs(ts['cos'].quant_param.linear.scale_vals[0]*32767-1)<1e-6,'cos 标度或形状不符')
    ts['cos_selector'].CopyFrom(ts['cos'])
    reshape(ts['cos_selector'],[1,1,130,64])
    require(g.inputs[3]=='cos','cos 端口发生变化')
    g.inputs[3]='cos_selector'
    del ts['cos']
    cut(g,'cos_selector','cos',[0,0,0,0],[1,1,128,64])
    g.operators.insert(0,g.operators.pop())
    last=list(g.operators[-4:])
    require([o.type for o in last]==['Dequantize','RMSNormalization','Quantize','FullyConnected']
            and last[0].inputs[0]=='hidden_states_13','尾部结构不匹配')
    del g.operators[-4:]
    raw=cut(g,'cos_selector','last_indicator',[0,0,128,0],[1,1,130,64])
    sel=view(g,raw,'last_row',[1,1,128])
    last[0].inputs[0]=emit(g,'MatMul',[sel,'hidden_states_13'],'selected','hidden_states_13',
                           [1,1,1024],transpose_a=False,transpose_b=False)
    for o in last:
        for name in o.outputs:
            require(shape(ts[name])[1]==128, '原尾部长度不符')
            ts[name].shape.dims[1].dim_value=1
        g.operators.append(o)


def compact(g,tokens,cache=1024):
    """ShortConv 读写按时间连续的两帧，注意力层保留 8 个头及其定形容量。"""
    ts=g.tensor_map
    producers={k:i for i,o in enumerate(g.operators) for k in o.outputs}
    consumers={}
    for i,o in enumerate(g.operators):
        for k in o.inputs:
            consumers.setdefault(k,[]).append(i)
    remove=set()
    for layer in CONV:
        for part in ('keys','values'):
            src=f'past_{part}_{layer}'
            dst=f'curr_{part}_{layer}'
            require(shape(ts[src])==[1,8,cache,64] and shape(ts[dst])==[1,8,tokens,64],
                    'ShortConv 端口不匹配')
            name=src
            for kind in ('StridedSlice','Transpose','Reshape'):
                i,=consumers[name]
                op=g.operators[i]
                require(op.type==kind and op.inputs[0]==name, f'{src} {kind} {op.type}')
                if kind=='StridedSlice':
                    require(np.frombuffer(ts[op.inputs[1]].data.content,np.int32).tolist()==[0,0,-2,0],
                            '历史窗口不为 2')
                if kind!='Reshape':
                    remove.add(i)
                name=op.outputs[0]
            require(shape(ts[name])==[1,2,512] and ts[name].quant_param==ts[src].quant_param,src+' 标度异常')
            op.inputs[0]=src
            reshape(ts[src],[1,1,2,512])
            i=producers[dst]
            out=g.operators[i]
            require(out.type=='Transpose',dst+' 导出布局已变')
            prev=g.operators[producers[out.inputs[0]]]
            require(prev.type=='Reshape' and shape(ts[prev.inputs[0]])==[1,tokens,512]
                    and ts[prev.inputs[0]].quant_param==ts[dst].quant_param,dst+' 不可无损变形')
            prev.outputs[0]=dst
            prev.inputs[1]=const(g,'conv_shape_'+dst,[1,1,tokens,512])
            reshape(ts[dst],[1,1,tokens,512])
            remove.add(i)
    for i in sorted(remove,reverse=True):
        del g.operators[i]
    active=set(g.inputs)|set(g.outputs)|{k for op in g.operators for k in (*op.inputs,*op.outputs)}
    for k in list(ts):
        if k not in active:
            del ts[k]


def weights(g):
    return {k:sha(v.SerializeToString()) for k,v in g.tensor_map.items() if v.type==11 and v.data.content}


def states(g):
    return [sha(g.tensor_map[k].quant_param.SerializeToString()) for k in list(g.inputs[5:])+list(g.outputs[1:])]


def check_layout(g):
    """8.16 的校准值可改变少量 Requantize。验证其位置及其余 728 个算子的顺序。"""
    core=[op.type for op in g.operators if op.type!='Requantize']
    signature=sha('\n'.join(core).encode())
    require(len(g.inputs)==33 and len(g.outputs)==29 and len(core)==728 and
            signature=='13b04bad9ebac57b5166a8a289315143a7be0332f14b4387702a0854c4045d5f',
            'LFM2.5-230M 8.16 主体算子顺序或端口异常 '+signature)
    allowed={f'layers/{i}/self_attn/mul.1_ndsc' for i in CONV}
    allowed.update(f'layers/{i}/self_attn/ListUnpack:0{ending}'
                   for i in range(14) if i not in CONV for ending in ('','.1'))
    seen=set()
    for op in g.operators:
        if op.type!='Requantize':
            continue
        src,=op.inputs
        dst,=op.outputs
        a,b=g.tensor_map[src],g.tensor_map[dst]
        require(src in allowed and src not in seen and dst==src+'_requantize' and
                a.type==b.type==6 and shape(a)==shape(b),'未知 INT16 重新量化位置 '+src)
        seen.add(src)
    return sorted(seen)


def create(src,out,t,method,short,select,probe,cache=1024):
    p,=(src/'fixed/llm'/f'llm_{t}t{cache}c').glob('*.tflite')
    g,m=qu.get_subgraph_from_quantized_model(str(p),True)
    requant=check_layout(g)
    w=weights(g)
    q=states(g)
    require(len(w)==83 and q[:28]==q[28:], 'W4 数目或缓存尺度不匹配')
    if probe:
        x=g.outputs[0]
        g.inputs[:]=[x]
        g.outputs[:]=[x]
        del g.operators[:]
        for k in list(g.tensor_map):
            if k!=x:
                del g.tensor_map[k]
    else:
        if short:
            compact(g,t,cache)
        if select and t==128:
            tail(g)
    if t==1 or select:
        pick(g,method)
    dst=out/('probe.tflite' if probe else 'decode.tflite' if t==1 else 'prefill.tflite')
    meta=dict(input_sha256=sha(p.read_bytes()),nodes=len(g.operators),w4=0 if probe else len(w),method=method,
              compact=short,select=select,tokens=t,shape={k:shape(g.tensor_map[k]) for k in [*g.inputs,*g.outputs]})
    meta['requantize']=requant
    qu.export_quantized_model(m,str(dst),np_compat=8)
    del g,m
    gc.collect()
    if not probe:
        reopened,_=qu.get_subgraph_from_quantized_model(str(dst),True)
        require(weights(reopened)==w,'W4 权重或参数改变')
        require(states(reopened)==q,'缓存量化改变')
        require({k:shape(reopened.tensor_map[k]) for k in [*reopened.inputs,*reopened.outputs]}==meta['shape'],
                '重新读取的 I/O 不符')
        meta.update(w4_sha256=sha(json.dumps(w,sort_keys=True).encode()),cache_sha256=sha(json.dumps(q).encode()))
    meta['output_sha256']=sha(dst.read_bytes())
    dst.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('PASS',dst,meta['w4'],meta['nodes'],flush=True)
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--pick',choices=['raw','group','single'],default='group')
    p.add_argument('--short',action='store_true')
    p.add_argument('--select',action='store_true')
    p.add_argument('--probe',action='store_true')
    p.add_argument('--cache',type=int,default=1024)
    a=p.parse_args()
    require(128<=a.cache<=128000 and a.cache%128==0,'LFM2.5-230M 设备窗口必须为 128 的倍数且不超过原始位置上限')
    require(str(sdk_version)=='3.4.2' and str(converter_version)=='8.16.0',str((sdk_version,converter_version)))
    require(a.probe or (a.short and a.select and a.pick!='single'), 'CLI 专用整图必须启用紧凑缓存和有效行选择')
    a.dest.mkdir(parents=True,exist_ok=True)
    d=create(a.source,a.dest,1,a.pick,a.short,a.select,a.probe,a.cache)
    if not a.probe:
        f=create(a.source,a.dest,128,a.pick,a.short,a.select,False,a.cache)
        require(d['w4_sha256']==f['w4_sha256'] and d['cache_sha256']==f['cache_sha256'],'两图权重或缓存不一致')
        require(d['requantize']==f['requantize'],'两图的重新量化位置不一致')
