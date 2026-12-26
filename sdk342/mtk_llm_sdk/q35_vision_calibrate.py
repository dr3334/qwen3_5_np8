"""仅 Qwen3.5-0.8B 的 W4 视觉重校准。保留 INT16 输入输出量化，按新尺度重编码非零 bias。"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from . import __version__
from .models.llm.modeling_qwen35 import Dense35
from .q35_calibrate import covariance, optimize
from .q35_fusion import digest, dims, qu, read


def set_linear(t,sc,zp,lo,hi):
    q=t.quant_param.linear
    assert np.isfinite(sc).all() and sc.min()>0 and len(sc)==len(zp)
    q.min_vals[:]=((lo-zp.astype(np.float64))*sc).tolist()
    q.max_vals[:]=((hi-zp.astype(np.float64))*sc).tolist()
    q.scale_vals[:]=sc.tolist()
    q.zero_point_vals[:]=zp.tolist()


def project(model, name, keys, length, args, stats):
    start=time.monotonic()
    tag=f'{name}_{length}'
    src=Path(os.environ['B'])/'w4/fixed'/(tag+'.tflite')
    graph,nrp=read(src)
    op,=[o for o in graph.operators if o.type=='FullyConnected']
    x,w,b=[graph.tensor_map[k] for k in op.inputs]
    assert (x.type,w.type,b.type)==(6,11,3)
    fc=model.module(name,keys)
    assert dims(graph,op.inputs[1])==list(fc.weight.shape)
    f=args.cal/(name+'.f16')
    assert stats['files'][name]==digest(f)
    samples=torch.from_numpy(np.fromfile(f,np.float16).reshape(-1,fc.in_features)).float()
    assert len(samples)==stats['inputs']*length and torch.isfinite(samples).all()
    original=torch.from_numpy(np.frombuffer(w.data.content,np.int8).copy().reshape(fc.weight.shape))
    s=torch.tensor(list(w.quant_param.linear.scale_vals))
    z=torch.tensor(list(w.quant_param.linear.zero_point_vals),dtype=torch.int32)
    old=(original.float()-z[:,None])*s[:,None]
    codes,scale,zero=optimize(fc.weight,covariance(samples,args.damp))
    assert codes.min()>=-8 and codes.max()<=7 and torch.isfinite(scale).all()
    new=(codes.float()-zero[:,None])*scale[:,None]
    # 只在校准输入上逐通道比较加权平方误差。保留原编码更好的行，独立样本不参与选择。
    def residual(weight):
        return (samples@(weight-fc.weight).T).square().mean(0)
    old_loss=residual(old)
    new_loss=residual(new)
    keep=(old_loss<=new_loss)
    codes[keep]=original[keep]
    scale[keep]=s[keep]
    zero[keep]=z[keep]
    sc=scale.numpy()
    zp=zero.numpy()
    w.data.content=codes.numpy().tobytes()
    set_linear(w,sc,zp,-8,7)
    bias_scale=sc*x.quant_param.linear.scale_vals[0]
    bias=np.rint(fc.bias.numpy().astype('float64')/bias_scale)
    assert bias.min()>=-2**31 and bias.max()<2**31
    b.data.content=bias.astype('<i4').tobytes()
    set_linear(b,bias_scale,np.zeros_like(zp),-2**31,2**31-1)
    dst=args.out/'fixed'/(tag+'.tflite')
    qu.export_quantized_model(nrp,str(dst),np_compat=8)
    restored,_=read(dst)
    for key in [*op.inputs,*op.outputs]:
        expected=graph.tensor_map[key]
        after=restored.tensor_map[key]
        assert after.data.content==expected.data.content and after.quant_param==expected.quant_param
    return dict(name=name,source=digest(src),sha256=digest(dst),tokens=len(samples),
                kept=int(keep.sum()),channels=len(keep),damp=args.damp,
                calibration_rmse_ratio=float((torch.minimum(old_loss,new_loss).sum()/old_loss.sum()).sqrt()),
                seconds=time.monotonic()-start)


@torch.no_grad()
def main():
    assert __version__=='3.4.2'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cal',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--damp',type=float,default=.05)
    args=p.parse_args()
    assert args.out.resolve()!=Path(os.environ['B']).resolve()/'w4' and 0<args.damp<=1
    for sub in ['stage','fixed']:
        (args.out/sub).mkdir(exist_ok=True,parents=True)
    shutil.copyfile(Path(os.environ['B'])/'w4/stage/vision.f32',args.out/'stage/vision.f32')
    stats=json.loads((args.cal/'stats.json').read_text())
    torch.set_num_threads(3)
    model=Dense35(os.environ['M'],True)
    rows=[]
    for name,keys,length in model.projections():
        if not keys[0].startswith('model.visual.'):
            continue
        row=project(model,name,keys,length,args,stats)
        rows.append(row)
        print(len(rows),name,row['kept'],row['calibration_rmse_ratio'],row['seconds'],flush=True)
    assert len(rows)==51 and all(k.startswith('model.visual.') for k in model.loaded)
    (args.out/'calibration.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
