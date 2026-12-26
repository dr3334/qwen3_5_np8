"""用 SDK 3.4.2 解释器与原版 CLI 1.9.2 的每层真实 DMA 内容定位首处误差。"""
import argparse
import csv
import os
from pathlib import Path
import numpy as np
from mtk_llm_sdk import __version__
from mtk_llm_sdk.q35_fusion import read
from mtk_converter.python.py_interpreter import PyInterpreter

assert __version__ == '3.4.2'
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('folder', type=Path, help='Q35_DUMP_STAGES 的 dog 和 portrait 前缀文件所在目录')
args = p.parse_args()
b = Path(os.environ['B'])
d = args.folder
keys = ['vpatch'] + [f'vblock{i}' for i in range(12)] + ['vmerge']
rows = []


def cosine(x, y):
    a = x.ravel().astype(np.float64)
    v = y.ravel().astype(np.float64)
    return float(a @ v / (np.linalg.norm(a)*np.linalg.norm(v)))


for name in ['dog', 'portrait']:
    raw = np.fromfile(d/f'{name}.pixels', '<i2').reshape(1,256,1536)
    ref = np.fromfile(b/f'ref_{name}.pixels', '<f4').reshape(raw.shape)
    err = np.abs(raw.astype(np.int32)-np.rint(ref*32767).astype(np.int32))
    print(name, 'max pixel error, LSB', err.max(), 'count', np.count_nonzero(err),flush=True)
    assert err.max()<=1
    host = prev = raw
    for key in keys:
        _,nrp = read(Path('fixed')/(key+'.tflite'))
        model = PyInterpreter(nrp)
        def infer(a):
            return model.run([a])[0].astype(np.float16).astype(np.float32)
        host_out = infer(host)
        single = infer(prev)
        board = np.fromfile(d/f'{name}.{key}', '<f2').astype(np.float32).reshape(host_out.shape)
        assert np.isfinite(board).all()
        row = dict(image=name, graph=key, cumulative_cosine=cosine(host_out,board),
                   same_input_cosine=cosine(single,board), same_input_rmse=float(np.mean((single-board)**2)**.5),
                   board_absmax=float(abs(board).max()), host_absmax=float(abs(host_out).max()),
                   board_std=float(board.std()), host_std=float(host_out.std()))
        print(name,key,*[round(x,6) for x in list(row.values())[2:]],flush=True)
        rows.append(row)
        host_out.tofile(d/f'{name}.{key}.host')
        single.tofile(d/f'{name}.{key}.local')
        host,prev = host_out,board
        del model,nrp
with (d/'alignment.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
