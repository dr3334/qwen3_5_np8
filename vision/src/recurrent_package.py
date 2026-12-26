"""生成独立的 Decode 增量包。原 19+19 设备包、YAML 和清单保持只读。"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil

ROOT = Path(os.environ['R'])
W = Path(os.environ['W'])
Q = Path(os.environ['Q'])
PK = Path(os.environ['PK'])
DEST = Path(os.getenv('Q35_DELTA_OUT', ROOT/'outputs/PowerDelta192/artifacts/recurrent'))
OLD = Path(os.environ['B'])/'fusion192/tuned19/fixed'
VIS = Path(os.environ['U'])/'work/q35-device-cal4'


def digest(p):
    with p.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def link(src,dst):
    assert src.is_file(), src
    if dst.exists():
        assert dst.is_symlink() and src.samefile(dst), dst
    else:
        dst.symlink_to(src.resolve())


def package(calls,kernel):
    folder = W/'profiles'/f'd{calls}'
    stage = folder/'stage'
    out = DEST/kernel/f'd{calls}'
    for d in [stage,folder/'fixed',folder/'build',folder/'logs',out]:
        d.mkdir(parents=True,exist_ok=True)
    baseline = (Q/'cli192/graphs').read_text().splitlines()
    assert len(baseline) == 38 and (Q/'cli192/graphs').read_bytes()==(PK/'tuned19/graphs').read_bytes()
    keys = [line.split()[0] for line in baseline]
    rows = baseline[:19]
    assert kernel!='tile_history' or calls==1
    if calls==19:
        groups = []
    elif calls==18:
        groups = [(0,1)]
    else:
        assert calls in [6,3,2,1]
        groups = [(i,18//calls) for i in range(0,18,18//calls)]
    covered = sum(c for i,c in groups)
    files, tags = [], []
    w4 = 0
    for i,c in groups:
        tag = f'l{i}r{c}_1'
        tags.append(tag)
        meta = json.loads((W/'logs'/f'{tag}.json').read_text())
        assert (i,c,tag)==(meta['start'],meta['count'],meta['tag'])
        assert meta.get('kernel','bmm')==kernel
        w4 += meta['w4']
        fixed = W/'fixed'/f'{tag}.tflite'
        assert digest(fixed)==meta['tflite_sha256']
        for src,h in meta['source'].items():
            assert digest(OLD/src)==h, src
        link(fixed,folder/'fixed'/fixed.name)
        src = W/'stage'/f'{tag}.dla'
        assert digest(src)==meta['sha256']
        files.append(src)
        def sizes(k):
            assert all(x['type'] in (2,6) for x in meta[k])
            return [math.prod(x['dims'])*2 for x in meta[k]]
        ins,outs = sizes('inputs'),sizes('outputs')
        assert len(ins)<=53 and len(outs)<=53
        if i:
            assert float(rows[-1].split()[5])==meta['si']
        rows.append(' '.join(map(str,[tag,1,1024 if not i else 8224,1024,meta['si'],meta['so'],0,
                                       len(ins),len(outs),*ins,*outs])))
    if covered==18:
        assert w4==124 and float(rows[-1].split()[5])==float(baseline[-1].split()[5])
    elif covered:
        assert float(rows[-1].split()[5])==float(baseline[19+covered].split()[5])
    rows.extend(baseline[19+(covered+1 if covered else 0):])
    names = [s.split()[0] for s in rows]
    assert len(names)==len(set(names))==19+calls
    for k in names:
        if k in keys:
            link(PK/'tuned19'/f'{k}.dla',stage/f'{k}.dla')
    for src in (PK/'common').iterdir():
        link(src,stage/src.name)
    # 纯文本重建不依赖视觉工件，也不向语言增量包写入任何视觉权重。
    if (VIS/'stage/vision.graphs').is_file() and (VIS/'fixed/vgroup14_0.tflite').is_file():
        link(VIS/'stage/vision.graphs',stage/'vision.graphs')
        link(VIS/'fixed/vgroup14_0.tflite',folder/'fixed/vgroup14_0.tflite')
    link(W/'rt/build/host.so',folder/'build/host.so')
    files.append(W/'rt/build/libmtk_llm.so')
    for src in files:
        dest=out/src.name
        assert not dest.is_symlink(),dest
        if not dest.exists() or digest(dest)!=digest(src):
            shutil.copyfile(src,dest)
        assert digest(dest)==digest(src)
        link(dest,stage/src.name)
    yaml = (Q/'cli192/qwen35.yaml').read_text().split('  dlaGenPaths:\n')[0]+'  dlaGenPaths:\n'
    yaml += ''.join(f'    - {name}.dla\n' for name in names[19:])
    for name,body in [('graphs','\n'.join(rows)+'\n'),('qwen35.yaml',yaml)]:
        dest=out/name
        assert not dest.is_symlink()
        dest.write_text(body)
        link(dest,stage/name)
    changed = [p.name for p in files] + ['graphs','qwen35.yaml']
    manifest = dict(kernel=kernel,decode=calls,prefill=19,graph_layers=covered,state='fp16',groups=tags,
                    removed=[k+'.dla' for k in keys if k not in names],
                    sha256={k:digest(out/k) for k in changed})
    assert not (out/'changes.json').is_symlink()
    (out/'changes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(folder,'decode',calls,'graph_layers',covered,'w4_in_groups',w4,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calls',nargs='+',type=int,choices=[19,18,6,3,2,1])
    parser.add_argument('--kernel',choices=['bmm','tile','tile_history','paired'],default='tile')
    args=parser.parse_args()
    for n in args.calls:
        package(n,args.kernel)
