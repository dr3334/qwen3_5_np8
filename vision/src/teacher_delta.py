"""在 Titan 1 固定历史回放。独立 main_teacher 每步先保存原始 logits，再喂指定 ID。长题用固定历史，逐步参考为相同历史上的 FP32 argmax。"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import numpy as np
from bench_delta import A, P, CALLS, Experiment, inspect, snapshot
from diagnose_device import upload
from run import CASES, check, digest

T = Path(os.environ['U'])/'artifacts/qwen3.5-dense/fusion192/teacher'
B = Path(os.environ['B'])
VOCAB=248070
SIZE=248320


def metrics(reference,actual,scale):
    a = reference[:VOCAB].astype(np.float64)
    b = actual[:VOCAB].astype(np.float64)*scale
    def logprob(x):
        z=x-x.max()
        return z-np.log(np.exp(z).sum())
    pa,pb=logprob(a),logprob(b)
    i,j=int(a.argmax()),int(b.argmax())
    return dict(expected=i,top1=j,match=int(i==j),
                cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),
                kl=float(np.exp(pa)@(pa-pb)),gap=float(a[i]-a[j]),max_abs=float(abs(a-b).max()))


def experiment(args):
    f=Path(os.getenv('Q35_BENCH_OUT',P))/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    f.mkdir(parents=True)
    print('同历史诊断',f,flush=True)
    d=Experiment(args.serial,f,args.calls,args.io,args.kernel)
    d.prefill=args.prefill
    cases=json.loads((T/'reference/cases.json').read_text())
    meta=dict(prefill=args.prefill,calls=args.calls,io=args.io,kernel=args.kernel,copy_threads=args.copy_threads,
              diagnostic_only=True,tests=[],start=snapshot(d))
    d.deploy('on',1,'cal4',args.base_run)
    meta.update(package_sha256=digest(f/'package.sha256'),teacher_sha256=digest(A/'main_teacher'))
    upload(d,[A/'main_teacher',CASES/'dog.rgb',CASES/'portrait.rgb'])
    d.adb('shell',f'cd {d.remote} && chmod u+x main_teacher')
    scale=float(next(line.split()[5] for line in (Path(os.environ['Q'])/'cli192/graphs').read_text().splitlines()
                     if line.startswith('l22x_128 ')))
    rows=[]
    for name in list(cases)+['class_dog','class_portrait','image128','dog','portrait']:
        image = name not in cases
        prefix=B/'stage' if image else T/'reference'
        local=f/name
        local.mkdir()
        ids,force=local/'prompt.ids',local/'teacher.ids'
        shutil.copyfile(prefix/(name+'.ids'),ids)
        shutil.copyfile(prefix/(name+'.force'),force)
        history=list(map(int,force.read_text().split()))
        n=len(history)
        if not image:
            check(history==cases[name]['forced'],'参考历史不匹配')
        upload(d,[ids,force])
        env=f'Q35_VISION={"on" if image else "off"} Q35_STATE_IO={args.io} Q35_DUMP_LOGITS=trace'
        env+=f' Q35_COPY_THREADS={args.copy_threads}'
        if image:
            env+=' Q35_IMAGE='+('portrait.rgb' if 'portrait' in name else 'dog.rgb')
        cmd=(f'cd {d.remote} && LD_LIBRARY_PATH=. Q35_POWERHAL_MS=120000 {env} ./main_teacher '
             f'qwen35.yaml -i prompt.ids --one-prompt-per-line --read-tokens -m {n-1} 2>&1')
        raw=d.adb('shell',cmd,raw=local/'diagnostic.log')
        check(raw.count('Q35_TEACHER diagnostic_only=1')==1,'诊断入口错误')
        result,=inspect(raw,name,'on' if image else 'off',1,0,args.calls,120000,0,args.io,args.prefill)
        assert result['decode']==n-1 and result.get('copy_threads',1)==args.copy_threads
        names=[f'trace.{j}' for j in range(n)]
        win=subprocess.check_output(['wslpath','-w',str(local)],text=True).strip()
        d.adb('pull',*[d.remote+'/'+s for s in names],win)
        sums=d.adb('shell',f'cd {d.remote} && sha256sum '+' '.join(names))
        check([s.split()[0] for s in sums.splitlines()]==[digest(local/p) for p in names],
              '回放数据校验失败')
        ref=None if image else np.memmap(prefix/(name+'.f32'),np.float32,'r',shape=(n,SIZE))
        for j,k in enumerate(names):
            actual=np.fromfile(local/k,dtype=np.int16)
            assert len(actual)==SIZE and actual[result['generated'][j]]==actual[:VOCAB].max()
            expected=np.fromfile(B/f'ref_{name}.{j}',np.float32) if image else ref[j]
            top1=history[j] if image else cases[name]['top1'][j]
            assert len(expected)==SIZE and int(expected[:VOCAB].argmax())==top1
            row=dict(case=name,suite='vision' if image else 'long' if name=='long' else 'short',
                     step=j,sha256=digest(local/k),**metrics(expected,actual,scale))
            rows.append(row)
        meta['tests'].append(dict(case=name,outputs=n,log_sha256=digest(local/'diagnostic.log'),
                                  inputs_sha256=digest(ids),teacher_sha256=digest(force)))
        print(name,sum(r['match'] for r in rows[-n:]),'/',n,flush=True)
    with (f/'scores.csv').open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta['scores']={}
    for group in ['long','short','vision']:
        subset=[r for r in rows if r['suite']==group]
        meta['scores'][group]=dict(n=len(subset),match=sum(r['match'] for r in subset),
                                   cosine_mean=statistics.mean(r['cosine'] for r in subset),
                                   cosine_min=min(r['cosine'] for r in subset),
                                   kl_mean=statistics.mean(r['kl'] for r in subset))
    meta.update(complete=True,end=snapshot(d))
    (f/'teacher.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f.name,meta['scores'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefill',type=int,choices=[1,19],default=19)
    p.add_argument('--calls',type=int,choices=CALLS,default=1)
    p.add_argument('--io',choices=['link','swap','copy'],default='link')
    p.add_argument('--kernel',choices=['bmm','tile','tile_history','paired'],default='tile')
    p.add_argument('--copy-threads',type=int,choices=range(1,9),default=1)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--base-run')
    experiment(p.parse_args())
