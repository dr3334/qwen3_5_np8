"""用 CLI 1.9.2 的 NeuronUsdkExecutor 复放首层 1t，定位算子瓶颈。不能用作整模型测速。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import numpy as np
from bench_delta import P, A
from diagnose_device import upload
from run import Titan, check, digest


def similarity(x,y):
    x=x.astype(np.float64)
    y=y.astype(np.float64)
    if not np.isfinite(y).all():
        return None
    return float(x@y / (np.linalg.norm(x)*np.linalg.norm(y)))


def run(a):
    assert all(re.fullmatch(r'\w+',p.stem) and p.suffix=='.dla' for p in a.models)
    folder=P/'diag'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    d=Titan(a.serial,folder)
    print(folder,flush=True)
    check(d.adb('shell','getprop ro.board.platform')=='mt6897','需要 mt6897')
    d.adb('shell',f'mkdir {d.remote}')
    src=Path(os.environ['E'])/'device/text'
    files=[A/'replay_delta',a.trace,src/'libcommon.so',src/'libneuron_adapter.8.so',src/'libc++_shared.so']
    for p in a.models:
        dst=folder/p.name
        shutil.copyfile(p,dst)
        files.append(dst)
    check(len(files)==len({p.name for p in files}) and a.trace.stat().st_size==2*(1024*3+18432*2+262144*2+8224*2+6144),'端口或文件名有误')
    free=int(d.adb('shell','df -k /data/local/tmp').splitlines()[-1].split()[3])*1024
    check(free>sum(p.stat().st_size for p in files)+len(files)*1200000+64*1024**2,'板端空间不足')
    upload(d,files)
    cmd=' '.join(p.stem for p in a.models)
    raw=d.adb('shell',f'cd {d.remote} && chmod u+x replay_delta && LD_LIBRARY_PATH=. ./replay_delta {a.trace.name} {cmd} 2>&1',raw=folder/'probe.log')
    check('NeuroPilot API error' not in raw and 'ERROR ' not in raw,'uSDK 返回错误')
    names=[p.stem+'.trace' for p in a.models]
    win=subprocess.check_output(['wslpath','-w',str(folder)],text=True).strip()
    d.adb('pull',*[d.remote+'/'+n for n in names],win)
    sums=d.adb('shell',f'cd {d.remote} && sha256sum '+' '.join(names))
    assert [s.split()[0] for s in sums.splitlines()]==[digest(folder/n) for n in names]
    reference=np.fromfile(a.reference,dtype='<f2')
    inputs=1024+1024+18432+262144+18432
    state=inputs+1024
    rows=[]
    for p,n in zip(a.models,names):
        values=np.fromfile(folder/n,dtype='<f2')
        assert values[:inputs].tobytes()==reference[:inputs].tobytes()
        t=re.search(rf'Q35_PROBE {p.stem} median_ms=([\d.]+) p95_ms=([\d.]+)',raw)
        rows.append(dict(name=p.stem,median_ms=float(t[1]),p95_ms=float(t[2]),
                         residual_cos=similarity(reference[inputs:state],values[inputs:state]),
                         state_cos=similarity(reference[state:state+262144],values[state:state+262144]),
                         sha256=digest(p)))
    for row in sorted(rows,key=lambda r:r['median_ms']):
        print(*list(row.values())[:-1])
    (folder/'results.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('models',nargs='+',type=Path)
    run(p.parse_args())
