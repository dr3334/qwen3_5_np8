"""从已登记 8.16 W4A16 静态图重建 LFM2.5-230M 独立设备包。WSL，原包只读。"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
from time import monotonic

from shared_np8 import (ROOT, TARGET, CLI, NP, META, STORY, SUMS, check, digest,
                        dump, inspect_ports, verify)

R=Path('/qwen3_5_np8')
PY=R/'environment/sdk342-venv/bin/python'
S=CLI.parent/'sdk342/scripts'
T=CLI/'tools'
FLAGS='''--arch=mdla5.0 --opt=3 --opt-footprint --opt-aggressive --stable-linearize
--gno=LTS --gno-exp --gno-non-4d-tiling --fc-to-conv --split-16a4w-conv-oc --mdla-int16-lut
--l1-size-kb=3072 --num-mdla=2 --suppress-input --suppress-output --show-memory-summary
--show-exec-plan --disallow-bridge'''.split()


def ports(log,count,t,group=True,cache=1024):
    inputs,outputs=inspect_ports(log)
    check([int(k) for k,_,_ in inputs]==list(range(34)) and
          [int(k) for k,_,_ in outputs]==list(range(29)),'端口数或序号错误')
    check(inputs[-1]==('33',str(count),'0'),'共享权重端口错误')
    check(int(outputs[0][2])==(108 if group else 131072),'输出大小错误')
    check(int(inputs[0][2])==2048*t and int(inputs[3][2])==(16640 if t==128 else 128),'位置或嵌入长度错误')
    for i in range(28):
        short=(i//2==0 or i//2%2==1)
        shape,sz=inputs[5+i][1:]
        check((shape,int(sz))==(('1 x 1 x 2 x 512',2048) if short else (f'1 x 8 x {cache} x 64',cache*1024)),
              f'输入缓存布局错误 {i}')
        shape,sz=outputs[i+1][1:]
        check(int(sz)==1024*t and shape==(f'1 x 1 x {t} x 512' if short else f'1 x 8 x {t} x 64'),
              f'输出缓存布局错误 {i}')
    return dict(inputs=len(inputs),outputs=len(outputs),scores_bytes=int(outputs[0][2]),
                cache_input_bytes=sum(int(i[2]) for i in inputs[5:33]),shared_bytes=count)


def pack(work,dest,files):
    check(not dest.exists(),'拒绝替换已交付的目录')
    dest.parent.mkdir(parents=True,exist_ok=True)
    package=TARGET/'device'
    src={k:package/k for k in files}
    src.update({'main':work/'build/main_lfm192','libmtk_llm.so':work/'build/compact_group.so',
                'config.yaml':CLI/'config.fast.yaml','story128.ids':STORY})
    src.update({n:work/'build/group'/n for n in ('prefill.dla','decode.dla','shared.bin')})
    check(src['config.yaml'].read_text()==(package/'config.yaml').read_text().replace(
        'modelOutputType: INT16','modelOutputType: INT32'),'配置差异不符')
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='assemble-') as tmp:
        stage=Path(tmp)/'device'
        stage.mkdir()
        for name,path in src.items():
            shutil.copyfile(path,stage/name)
            check(digest(path)==digest(stage/name),'复制失败 '+name)
        (stage/SUMS).write_text(''.join(digest(stage/k)+'  '+k+'\n' for k in sorted(src)))
        stage.rename(dest)
    return digest(dest/SUMS)


def run(a):
    _,files=verify()
    work=a.work.resolve()
    check(work.is_relative_to(R/'work') and work!=(R/'work') and not work.exists(),
          '工作目录必须是 /qwen3_5_np8/work 下的新目录')
    check(not a.dest.exists(),'设备交付目录已存在')
    work.mkdir(parents=True)
    (work/'logs').mkdir()
    env=dict(os.environ,LFM_WORK=str(work),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',MTKCVTR_DISABLE_DELEGATOR='1',HF_HUB_OFFLINE='1',
             PYTHONPATH=str(work/'release-overlay'))
    env.pop('LD_LIBRARY_PATH',None)
    info=dict(sdk='3.4.2',converter='8.16.0',cli='1.9.2',np8='8.0.11 build20260211',ncc='8.2.31',
              model='LFM2.5-230M',precision='W4A16',ncc_sha256=digest(NP/'bin/ncc-tflite'),
              base=digest(TARGET/'device'/SUMS),flags=FLAGS,graphs={},records=[])
    def command(log,cmd,tool=False,expected=0):
        path=work/log
        start=monotonic()
        cmd=list(map(str,cmd))
        proc=sp.run(cmd,cwd=work,env=env if not tool else dict(env,LD_LIBRARY_PATH=str(NP/'lib')),
                    stdout=sp.PIPE,stderr=sp.STDOUT,timeout=360,stdin=sp.DEVNULL)
        path.write_bytes(proc.stdout)
        info['records'].append(dict(log=log,cmd=cmd,exit=proc.returncode,seconds=monotonic()-start))
        dump(work/'build.json',info)
        print(log,proc.returncode,round(info['records'][-1]['seconds'],3),flush=True)
        text=proc.stdout.decode(errors='replace')
        check(proc.returncode==expected if expected==0 else proc.returncode!=0,log+'\n'+text[-1500:])
        return text
    command('logs/overlay.log',[sys.executable,ROOT/'environment/overlay.py',ROOT,work,CLI.parent])
    command('logs/converter.log',[PY,ROOT/'environment/check-converter.py'])
    check('Version: 8.2.31' in command('logs/ncc.log',[NP/'bin/ncc-tflite','--version'],True),'NCC 错误')
    meta=json.loads(META.read_text())
    for k,t in [('decode',1),('prefill',128)]:
        file,=(a.source/'fixed/llm'/f'llm_{t}t1024c').glob('*.tflite')
        check(digest(file)==meta['graphs'][k+'.dla']['tflite_sha256'],'需使用已登记的 8.16.0 原图')
    for mode in (['group','raw'] if a.controls else ['group']):
        path=work/mode
        out=work/'build'/mode
        out.mkdir(parents=True)
        command(f'logs/graph-{mode}.log',[PY,'-u',S/'lfm_fast_graph.py',a.source.resolve(),path,
                '--short','--select','--pick',mode])
        info['graphs'][mode]={}
        for key in ('decode','prefill'):
            graph=json.loads((path/(key+'.json')).read_text())
            log=command(f'{mode}/{key}.compile',[NP/'bin/ncc-tflite',*FLAGS,'-d',path/(key+'.dla'),
                                                 path/(key+'.tflite')],True)
            check(log.count('has 1 Execution Step(s)')==log.count('Target: MDLA_5_0')==1 and
                  log.count('ArgMaxLayer')==(2 if mode=='group' else 0),'非预期 MDLA 执行计划')
            graph.update(steps=1,compile_seconds=info['records'][-1]['seconds'])
            info['graphs'][mode][key]=graph
        pair='prefill.dla','decode.dla'
        command(f'{mode}/extract.log',[NP/'bin/extract-shared','-e','intersection','-v','-i',
                ','.join(str(path/k) for k in pair),'-o',','.join(str(out/k) for k in pair),
                '-s',out/'shared.bin'],True)
        for key,t in [('prefill',128),('decode',1)]:
            log=command(f'{mode}/{key}.ports',[NP/'bin/neuronrt','-m','null','-d','-c','0',
                        '--use-random-inputs=0','-a',out/(key+'.dla')],True)
            info['graphs'][mode][key]['ports']=ports(log,(out/'shared.bin').stat().st_size,t,mode=='group')
        command(f'logs/lib-{mode}.log',[sys.executable,T/'build_compact.py',mode])
        if mode=='group':
            command('logs/main.log',[sys.executable,T/'build_compact.py',mode,'--entry'])
    if a.controls:
        for kind in ('release','main_fast','profile_opt','profile'):
            command(f'logs/{kind}.log',[sys.executable,T/'build_fast.py',kind])
        command('logs/profile_group.log',[sys.executable,T/'build_compact.py','group','--profile'])
        for mode in ['single','group']:
            sub=work/'probe'/('g' if mode=='group' else 's')
            command(f'logs/probe-{mode}.log',[PY,S/'lfm_fast_graph.py',a.source.resolve(),sub,
                    '--probe','--pick',mode])
            log=command(f'logs/probe-{mode}.compile',[NP/'bin/ncc-tflite',*FLAGS,'-d',sub/'probe.dla',
                        sub/'probe.tflite'],True,0 if mode=='group' else 1)
            check(('8192' in log) if mode=='single' else (log.count('ArgMaxLayer')==2),'子图行为与预期不同')
    info['package_sha256']=pack(work,a.dest,files)
    dump(work/'build.json',info)
    print('PASS',a.dest,info['package_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='已核验的 8.16 np8 目录')
    p.add_argument('work',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--controls',action='store_true',help='另建完整分数对照、分段诊断及 ArgMax 子图')
    run(p.parse_args())
