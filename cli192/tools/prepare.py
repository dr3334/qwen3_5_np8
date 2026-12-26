"""生成 1.9.2 YAML 和运行时清单，支持三类融合独立对照。"""
from pathlib import Path
import os,json,hashlib,math
W=Path.cwd()
A=Path(os.environ['A'])
Z=Path(os.environ['Z'])/'off'
rows={r.split()[0]:r.split() for r in (A/'graphs').read_text().splitlines()}
yaml=(A/'qwen35.yaml').read_text().split('  dlaPromptPaths:')[0]
layers=list(map(int,(Z/'stage/params').read_text().split()[24:]))
assert len(layers)==24 and sum(layers)==18
def row(tag,mode='sum'):
    stem,t=tag.split('_')
    t=int(t)
    op=stem[-1]
    branch=0
    root=W/'master' if mode=='master' and op in 'pf' else W
    def old(k):return rows[stem[:-1]+k+'_'+str(t)]
    if op in 'cpf':
        q=old(dict(c='q',p='o',f='a')[op])
        meta=json.loads((root/'logs'/f'{tag}.json').read_text())
        assert meta['mode']==('master' if root!=W else 'sum')
        sizes=lambda k:[math.prod(x['dims'])*2 for x in meta[k]]
        ins,outs=sizes('inputs'),sizes('outputs')
        if mode=='master' and op in 'pf':branch=old('g')[5]
        if op=='c':
            assert rows[stem[:-1]+'q_128'][5]==rows[stem[:-1]+'q_1'][5]
    else:
        q=rows[tag]
        ins,outs=[2*t*int(q[2])],[2*t*int(q[3])]
        if op=='a':
            ins.extend([1024*(1024-t)]*2+[8192*t,64*t,64*t])
            outs.extend([1024*t]*2)
    return ' '.join(map(str,[tag,*q[1:],branch,len(ins),len(outs),*ins,*outs]))+'\n'
def gen(out,opts,mode):
    out.mkdir(exist_ok=True,parents=True)
    cfg=yaml
    tags=[]
    for t,role in [(128,'Prompt'),(1,'Gen')]:
        cfg+=f'  dla{role}Paths:\n'
        group=[]
        for i,linear in enumerate(layers):
            kinds=(('c' if 'c' in opts else 'q')+('p' if 'p' in opts else 'og')) if linear else ('f' if 'f' in opts else 'ag')
            group.extend(f'l{i}{s}_{t}' for s in kinds)
        group.extend(f'h{i}_1' for i in range(4))
        assert len(group)==70-18*('p' in opts)-6*('f' in opts)
        cfg+=''.join(f'    - {k}.dla\n' for k in group)
        tags.extend(group)
    (out/'graphs').write_text(''.join(row(k,mode) for k in dict.fromkeys(tags)))
    (out/'qwen35.yaml').write_text(cfg)
    print(out,mode,len(group),len(set(tags)))
if __name__=='__main__':
    for op in ['c','p','f','pf','cp','cf','cpf','base','master']:
        gen(W/'profiles'/op,{'base':'','master':'cpf'}.get(op,op),'master' if op=='master' else 'sum')
    gen(W/'stage','cpf','sum')
    for name in ['params','emb.bf16','text.f32']:
        path=W/'stage'/name
        if not path.exists():path.symlink_to(Z/'stage'/name)
    for p in (W/'logs').glob('l*.json'):
        d=json.loads(p.read_text())
        assert d['sha256']==hashlib.sha256((W/'stage'/(d['tag']+'.dla')).read_bytes()).hexdigest()
