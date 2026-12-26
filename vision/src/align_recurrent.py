"""比较真实 1t DMA、SDK 3.4.2 解释器与独立 FP32 递归公式。无设备性能数据。"""
import argparse
import csv
import json
from pathlib import Path
import os

import numpy as np
import torch
from mtk_converter.python.py_interpreter import PyInterpreter
from mtk_llm_sdk import __version__
from mtk_llm_sdk.q35_fusion import read,dims
from mtk_llm_sdk.q35_recurrent import parameters, softplus


def compare(expected,actual):
    assert expected.shape==actual.shape
    x,y=map(lambda v:v.astype(np.float64).ravel(),(expected,actual))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return dict(cosine=float(x@y/max(1e-30,np.linalg.norm(x)*np.linalg.norm(y))),
                rmse=float(np.sqrt(((x-y)**2).mean())),maximum_error=float(abs(x-y).max()),
                ref_peak=float(abs(x).max()),board_peak=float(abs(y).max()))


def capture(g,path):
    with path.open('rb') as f:
        def tensor(k):
            shape=dims(g,k)
            dtype={6:'<i2',2:'<f2'}[g.tensor_map[k].type]
            data=np.fromfile(f,dtype=dtype,count=np.prod(shape)).reshape(shape)
            return data.astype(np.float32) if dtype=='<f2' else data
        inputs=[tensor(k) for k in g.inputs]
        outputs=[tensor(k) for k in g.outputs]
        assert not f.read(1)
    return inputs,outputs


def replay(path,graph):
    g,n=read(graph)
    inputs,actual=capture(g,path)
    expected=PyInterpreter(n).run(inputs)
    rows=[]
    for j,(k,x,y) in enumerate(zip(g.outputs,expected,actual)):
        row=dict(case=path.parent.name,graph=graph.stem,port=j,key=k,**compare(x,y))
        print(path.parent.name,graph.stem,k,round(row['cosine'],7),round(row['rmse'],7),flush=True)
        rows.append(row)
    return rows


def reference(a,x,state,mult,dt):
    # 输入 x 为 Conv1D + SiLU，a 为按本层投影尺度反量化的 8224 列。
    q,k,v=x.reshape(3,16,1,128)
    q=q/np.sqrt(128*((q*q).sum(-1,keepdims=True)+1e-6))
    k=k/np.sqrt((k*k).sum(-1,keepdims=True)+1e-6)
    z,b=a.reshape(-1)[8192:8208],a.reshape(-1)[8208:]
    dec=np.exp(-np.exp(mult)*np.logaddexp(b+dt,0))
    old=state*dec[:,None,None]
    error=(v-k@old)/(1+np.exp(-z[:,None,None]))
    nxt=old+k.transpose(0,2,1)*error
    return (q@nxt*16).reshape(1,1,-1),nxt


def validate(steps):
    # 以同一份非零初始状态和相同输入每次回灌 FP16，估计量化漂移。
    torch.set_num_threads(2)
    grid=torch.linspace(-40,40,160001)
    err=(softplus(grid)-torch.logaddexp(grid,torch.zeros_like(grid))).abs()
    assert err.max()<4e-6
    _,alog,dt=parameters()[0]
    g,n=read(Path('fixed/delta_probe.tflite'))
    model=PyInterpreter(n)
    rng=np.random.default_rng(342)
    old=rng.normal(0,.05,(16,128,128)).astype('float32')
    half=old.astype('float16').astype('float32')
    rows=[]
    for j in range(steps):
        act=rng.normal(0,.1,(1,1,6144)).astype('float16').astype('float32')
        raw=rng.normal(0,2,(1,1,8224)).astype('float32')
        if j==0:
            act[:,:,:4096]=0
        y,old=reference(raw,act,old,alog.numpy(),dt.numpy())
        local,local_state=reference(raw,act,half,alog.numpy(),dt.numpy())
        out,nxt,z=model.run([act,raw,half])
        assert np.array_equal(z,raw[:,:,6144:8192])
        assert np.max(abs(nxt-local_state))<1e-5 and np.max(abs(local-out))<1e-5
        half=nxt.astype('float16').astype('float32')
        item=dict(step=j+1,state_cos=compare(old,half)['cosine'],
                  state_max_abs=float(np.max(abs(half-old))),out_max_abs=float(np.max(abs(y-out))),
                  out_cos=compare(y,out)['cosine'] if j else None)
        rows.append(item)
    result=dict(steps=steps,grid_points=len(grid),softplus_max_abs=float(err.max()),
                minimum_state_cos=min(row['state_cos'] for row in rows),
                minimum_y_cos=min(row['out_cos'] for row in rows if row['out_cos'] is not None),
                max_state_error=max(row['state_max_abs'] for row in rows),seed=342)
    print(result,flush=True)
    Path('logs/recurrence.json').write_text(json.dumps(dict(summary=result,steps=rows),indent=2)+'\n')


if __name__=='__main__':
    assert __version__=='3.4.2'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--trace',type=Path,nargs=2,action='append',help='第一步 trace 文件及对应 TFLite')
    p.add_argument('--out',type=Path,default=Path('logs/ports.csv'))
    args=p.parse_args()
    if args.steps:
        assert args.steps>=2
        validate(args.steps)
    if args.trace:
        rows=[]
        for trace,model in args.trace:
            rows.extend(replay(trace,model))
        with args.out.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
