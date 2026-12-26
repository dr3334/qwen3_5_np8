"""保留原 19+1 清单，为实验性 1+1 组合单独生成 CLI 1.9.2 的 128t 增量。"""
import json
import math
import os
from pathlib import Path
import shutil
from recurrent_package import digest

w=Path(os.environ['W'])
dst=Path(os.environ['Q35_BLOCK_OUT'])
old=Path(os.environ['Q35_DELTA_OUT'])/'tile/d1'
dst.mkdir(parents=True,exist_ok=True)
tag='l0p18_128'
meta=json.loads((w/'logs'/f'{tag}.json').read_text())
assert meta['w4']==124 and meta['tag']==tag
assert meta.get('solver')=='block_triangular', '拒绝高次幂求解的旧实验图'
assert digest(w/'stage'/f'{tag}.dla')==meta['sha256']
assert digest(w/'fixed'/f'{tag}.tflite')==meta['tflite_sha256']
assert (w/'logs'/f'{tag}.compile').read_text().count('has 1 Execution Step(s)')==1
rows=(old/'graphs').read_text().splitlines()
assert len(rows)==20 and rows[-1].startswith('l0r18_1 ') and float(rows[-1].split()[5])==meta['so']
assert float(rows[0].split()[4])==meta['si']
assert len(meta['inputs'])==55 and len(meta['outputs'])==53
ports=meta['inputs']+meta['outputs']
assert all(x['type'] in (2,6) for x in ports)
sizes=[2*math.prod(x['dims']) for x in ports]
# MT8792 上 uSDK 返回的实际端口 53 为 1024 字节，末维以四通道对齐。
assert ports[53]['dims']==[1,128,1] and sizes[53]==256
sizes[53]=1024
line=' '.join(map(str,[tag,128,1024,1024,meta['si'],meta['so'],0,55,53,*sizes]))
(dst/'graphs').write_text(line+'\n'+rows[-1]+'\n')
yaml=(old/'qwen35.yaml').read_text().split('  dlaPromptPaths:\n')[0]
(dst/'qwen35.yaml').write_text(yaml+'  dlaPromptPaths:\n    - '+tag+'.dla\n  dlaGenPaths:\n    - l0r18_1.dla\n')
files=[w/'stage'/f'{tag}.dla',w/'rt_block/build/libmtk_llm.so']
for src in files:
    target=dst/src.name
    assert not target.is_symlink()
    if not target.exists() or digest(target)!=digest(src):
        shutil.copyfile(src,target)
    assert digest(target)==digest(src)
manifest={f:digest(dst/f) for f in [tag+'.dla','libmtk_llm.so','graphs','qwen35.yaml']}
(dst/'block.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(manifest)
