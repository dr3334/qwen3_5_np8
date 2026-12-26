"""保持语言 W4A16 固定，用原版 CLI 1.9.2 在 Titan 1 逐个替换视觉分段，比较真实特征。"""
import argparse
import csv
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from run import CASES, E, Titan, check, digest, parse


def score(x,y):
    a=np.fromfile(x,'<f4').astype(np.float64)
    b=np.fromfile(y,'<f4').astype(np.float64)
    check(a.shape==b.shape==(64*1024,) and np.isfinite(a).all(), '视觉输出尺寸或内容错误')
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-run')
    ap.add_argument('--serial',default='YOUR_ADB_SERIAL')
    ap.add_argument('--w4',type=Path,default=E/'device/vision14-w4')
    ap.add_argument('--w8',type=Path,default=E/'device/vision14')
    args=ap.parse_args()
    folder=E/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    print(folder,flush=True)
    titan=Titan(args.serial,folder)
    titan.deploy('off',1,'w4',args.base_run)
    w4=(args.w4/'vision14.graphs').read_text().splitlines()
    w8=(args.w8/'vision14.graphs').read_text().splitlines()
    check(w4==w8 and len(w4)==14,'两套视觉分段清单不一致')
    keys=[s.split()[0] for s in w4]
    check(keys==['vpatch']+[f'vblock{i}' for i in range(12)]+['vmerge'],'分段顺序不匹配')
    files=[CASES/'dog.rgb',CASES/'portrait.rgb',CASES/'class_dog.ids']
    win=subprocess.check_output(['wslpath','-w',str(folder)],text=True).strip()
    for n,src in [(4,args.w4),(8,args.w8)]:
        for k in keys:
            p=folder/f'v{n}_{k}.dla'
            shutil.copyfile(src/(k+'.dla'),p)
            check(digest(p)==digest(src/(k+'.dla')),'视觉图复制异常')
            files.append(p)
    sums=folder/'scan.sha256'
    sums.write_text(''.join(f'{digest(p)}  {p.name}\n' for p in files))
    titan.push(files+[sums])
    root=titan.remote
    titan.adb('shell',f'cd {root} && sha256sum -c scan.sha256')
    results=[]
    def test(tag,selected):
        table=folder/(tag+'.graphs')
        ns=[8 if k in selected else 4 for k in keys]
        table.write_text(''.join(f'v{n}_{s}\n' for n,s in zip(ns,w4)))
        titan.push([table])
        check(titan.adb('shell',f'cd {root} && sha256sum {table.name}').split()[0]==digest(table),'分段表错误')
        row=dict(case=tag,w8='+'.join(k for k in keys if k in selected),bytes=sum(
            (folder/f'v{n}_{k}.dla').stat().st_size for k,n in zip(keys,ns)))
        for name in ('dog','portrait'):
            prefix=tag+'_'+name
            cmd=(f'cd {root} && LD_LIBRARY_PATH=. Q35_VISION=on Q35_IMAGE={name}.rgb '
                 f'Q35_DUMP_VIS={prefix}.vis Q35_VISION_MANIFEST={table.name} '
                 './main qwen35.yaml -i class_dog.ids --read-tokens -m 1 2>&1')
            raw=titan.adb('shell',cmd,raw=folder/(prefix+'.log'))
            r,=parse(raw,prefix,'on',14,0)
            titan.adb('pull',root+'/'+prefix+'.vis',win)
            f=folder/(prefix+'.vis')
            check(titan.adb('shell',f'cd {root} && sha256sum {f.name}').split()[0]==digest(f),'输出校验失败')
            row[name+'_cos']=score(f,Path(os.environ['B'])/f'ref_{name}.vis')
            row[name+'_id']=r['generated'][0]
        row['mean_cos']=(row['dog_cos']+row['portrait_cos'])/2
        row['both_correct']=row['dog_id']==17907 and row['portrait_id'] in (8716,1637)
        results.append(row)
        print(row,flush=True)
        with (folder/'sensitivity.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(results)
        (folder/'sensitivity.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    test('all4',[])
    test('all8',keys)
    for key in keys:
        test('only_'+key,[key])
    # 只做敏感度探索。使用相同两张图排序，不能据此推断未知图片上的正确率。
    by_gain=sorted(results[2:],key=lambda r:r['mean_cos'],reverse=True)
    for count in (2,3,4):
        test(f'top{count}',[r['w8'] for r in by_gain[:count]])


if __name__=='__main__':
    main()
