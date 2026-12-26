from prepare import *
import sys,shutil
# 必须在 fusion192 目录执行，x 是下游的整段。
out=W/sys.argv[1]
compact='--compact' in sys.argv
cfg=yaml
manifest={}
for t,role in [(128,'Prompt'),(1,'Gen')]:
    cfg+=f'  dla{role}Paths:\n'
    k=f'l0c_{t}'
    for stem in ('stage','fixed','logs'):
        for p in (W/stem).glob(k+'.*'):
            f=out/stem/p.name
            if not f.exists():shutil.copyfile(p,f)
    group=[k]
    manifest[k]=row(k)
    for i,linear in enumerate(layers):
        if not linear:continue
        tag=f'l{i}x_{t}'
        group.append(tag)
        next_i=i+1 if layers[i+1] else i+2
        q=rows[f'l{i}o_{t}']
        so=rows[f'l{next_i}q_{t}'][5] if next_i<len(layers) else 0
        if compact and i!=22:
            for stem in ('stage','fixed','logs'):
                for p in (W/'gate'/stem).glob(tag+'.*'):
                    f=out/stem/p.name
                    if not f.exists():f.symlink_to(p)
        if compact and i==22:so=rows['h0_1'][5]
        meta=json.loads((out/'logs'/f'{tag}.json').read_text())
        def io(k):return [math.prod(x['dims'])*2 for x in meta[k]]
        ins,outs=io('inputs'),io('outputs')
        manifest[tag]=' '.join(map(str,[tag,t,2048,1024,q[4],so,0,len(ins),len(outs),*ins,*outs]))+'\n'
    if compact:
        assert len(group)==19
        cfg+=''.join(f'    - {tag}.dla\n' for tag in group)
        continue
    k='h_all_1'
    for stem in ('stage','fixed','logs'):
        for p in (W/'chain'/stem).glob(k+'.*'):
            f=out/stem/p.name
            if not f.exists():shutil.copyfile(p,f)
    assert len({tuple(rows[f'h{j}_1'][4:]) for j in range(4)})==1
    manifest[k]=' '.join([k,'1','1024','248320',*rows['h0_1'][4:],'0 1 4 2048 131072 131072 131072 103424\n'])
    group.append(k)
    assert len(group)==20
    cfg+=''.join(f'    - {tag}.dla\n' for tag in group)
assert len(manifest)==(38 if compact else 39)
for tag in manifest:
    m=json.loads((out/'logs'/f'{tag}.json').read_text())
    assert m['sha256']==hashlib.sha256((out/'stage'/f'{tag}.dla').read_bytes()).hexdigest()
(out/'stage/graphs').write_text(''.join(manifest.values()))
(out/'stage/qwen35.yaml').write_text(cfg)
for name in ['params','emb.bf16','text.f32']:
    path=out/'stage'/name
    if not path.exists():path.symlink_to(Z/'stage'/name)
print(len(manifest),'graphs',len(group),'calls',rows['h0_1'][4:])
