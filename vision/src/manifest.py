"""按编译产物实际端口生成视觉图清单。语言图沿用 tuned19。"""
import json, hashlib, math, os, shutil
from pathlib import Path
stage=Path('stage')
groups={'vision':['vgroup14_0'],'vision4':[f'vgroup4_{k}' for k in (0,4,8,12)],'vision14':['vpatch']+[f'vblock{i}' for i in range(12)]+['vmerge']}
for name,keys in groups.items():
    lines=[]
    for i,key in enumerate(keys):
        meta=json.loads(Path(f'logs/{key}.json').read_text())
        a,=meta['inputs']
        b,=meta['outputs']
        assert a['type']==(6 if not i else 2) and b['type']==2
        assert a['dims']==[1,256,768 if i else 1536] and b['dims']==([1,64,1024] if i+1==len(keys) else [1,256,768])
        assert hashlib.sha256((stage/(key+'.dla')).read_bytes()).hexdigest()==meta['sha256']
        lines.append(f"{key} 256 {a['dims'][-1]} {b['dims'][-1]} {1/32767 if i==0 else 1} 1 0 1 1 {2*math.prod(a['dims'])} {2*math.prod(b['dims'])}\n")
    (stage/(name+'.graphs')).write_text(''.join(lines))
print('vision groups',list(map(len,groups.values())))
