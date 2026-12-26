"""导出设备包及可移植的测试向量，绝不修改原 tuned19。"""
from pathlib import Path
from PIL import Image
from tokenizers import Tokenizer
import os, hashlib, shutil, json, argparse

root=Path(os.environ['E'])
p=argparse.ArgumentParser()
p.add_argument('--text-only',action='store_true')
args=p.parse_args()
def sha(path):
    v=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):v.update(part)
    return v.hexdigest()
def copy(path,dst):
    if not dst.exists() or sha(path)!=sha(dst):
        if dst.exists():assert not dst.is_symlink() and not dst.samefile(path)
        shutil.copyfile(path,dst)
    assert sha(path)==sha(dst)
def manifest(dst):
    files=[p for p in sorted(dst.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt']
    (dst/'SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in files))
    return dict(files=len(files),bytes=sum(f.stat().st_size for f in files),sha256=sha(dst/'SHA256SUMS.txt'))
precision=os.environ.get('VISION_PRECISION','w4')
assert precision in ('w4','w8','mix','cal4')
suffix='' if precision=='w8' else '-'+precision
stage=Path('stage')
pk=Path(os.environ['PK'])
td=root/'device'/'text'
td.mkdir(exist_ok=True,parents=True)
for line in (pk/'tuned19/SHA256SUMS.txt').read_text().splitlines():
    value,name=line.split()
    if name=='libmtk_llm.so':continue
    assert sha(stage/name)==value,name
    copy(stage/name,td/name)
# 各精度共用本分支独立版本的运行库。旧版清单哈希不符时 run.py 会拒绝部署。
copy(stage/'libmtk_llm.so',td/'libmtk_llm.so')
assert sha(td/'main')==sha(Path(os.environ['CLI'])/'libs/arm64-v8a/main')
assert len(list(td.glob('*.dla')))==38
summary={'text':manifest(td)}
if not args.text_only:
    for n,suf in [(1,''),(4,'4'),(14,'14')]:
        d=root/'device'/f'vision{n}{suffix}'
        d.mkdir(exist_ok=True)
        file=stage/f'vision{suf}.graphs'
        copy(file,d/file.name)
        records=file.read_text().splitlines()
        assert len(records)==n
        for r in records:
            name=r.split()[0]+'.dla'
            copy(stage/name,d/name)
        summary[d.name]=manifest(d)
    b=Path(os.environ['B'])
    d=root/'cases'
    d.mkdir(exist_ok=True)
    tokenizer=Tokenizer.from_file(str(Path(os.environ['M'])/'tokenizer.json'))
    for name in ['dog','portrait']:
        im=Image.open(root/'images'/f'{name}.jpg').convert('RGB').resize((256,256),Image.Resampling.BICUBIC)
        f=d/f'{name}.rgb'
        f.write_bytes(im.tobytes())
        assert sha(f)==sha(b/'stage'/f'{name}.rgb')
        assert tokenizer.decode([17907 if name=='dog' else 8716],skip_special_tokens=True)==('dog' if name=='dog' else 'person')
    for name in ['class_dog','class_portrait','image128','dog','portrait','text128']:
        copy(b/'stage'/f'{name}.ids',d/f'{name}.ids')
    assert (d/'class_dog.ids').read_bytes()==(d/'class_portrait.ids').read_bytes()
    assert (d/'text128.ids').read_text().split()==(td/'test.ids').read_text().split()
    ids=(d/'image128.ids').read_text().split()
    for n in [151,1016]:
        tok=ids[:70]+['5020']*(n-128)+ids[70:]
        assert len(tok)==n
        (d/f'boundary{n}.ids').write_text(' '.join(tok))
    summary['cases']=manifest(d)
# 纯文本包与视觉包的清单分别保存，避免旧清单误用于另一精度。
suffix='-text' if args.text_only else suffix
(root/'results'/f'package{suffix}.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
