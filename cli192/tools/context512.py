"""从既有 W4A16 PTQ 定形 LFM2.5 的 512c 专用 A/B 候选，不覆盖 1024c。"""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

from stream_job import Experiment, FAST, STREAM, MODEL, verify, inventory, read, existing
from experiment import locations, work_lock
from release816 import files
from build_np8_fast import FLAGS, S, PY, NP, ports
from shared_np8 import ROOT, CLI, SUMS, check, digest, dump
from tune_np8 import FILES

T=CLI/'tools'
RELEASE=ROOT/'outputs/LFM816-512'
LOCK=CLI/'evidence/context512.json'
CHANGED={'main','libmtk_llm.so','config.yaml',*FILES}
CACHE=512
# 现有 8.16 NP8 校准源在归档中登记，量化参数和 W4 再与 1024c 正式图逐项核验。
SOURCE_LOCK='b6b25d6c3abc19325b47e8a79e9c706c794f6a03309b046ff6523498ca57eb97'


def compile_pair(source, extra):
    version='c512bw' if extra else 'c512'
    flags=FLAGS+(['--opt-bw'] if extra else [])
    with Experiment(MODEL,'context512',['fast'],keep=True) as job:
        verify(MODEL,'fast')
        orig=read(FAST.parent/'host/build.json')
        check(digest(source/'sha256.txt')==SOURCE_LOCK and digest(NP/'bin/ncc-tflite')==orig['ncc_sha256'],
              'PTQ 和 NCC 来源不符')
        source_files={name:h for h,name in (s.split() for s in (source/'sha256.txt').read_text().splitlines())
                      if name.startswith('quant/') and name.endswith('.tflite')}
        check(len(source_files)==15 and all(digest(source/p)==h for p,h in source_files.items()),'PTQ 文件不符')
        job.data.update(packages=[inventory(MODEL,'fast')],source_graphs=str(source),source_lock=SOURCE_LOCK,
                        source_files=source_files,cache=CACHE,ncc_sha256=orig['ncc_sha256'])
        work=job.work
        job.command('overlay',[sys.executable,ROOT/'environment/overlay.py',ROOT,work,CLI.parent])
        env=dict(PYTHONPATH=str(work/'release-overlay'),LFM_WORK=str(work),LD_LIBRARY_PATH='',
                 HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MTKCVTR_DISABLE_DELEGATOR='1')
        job.command('converter',[PY,ROOT/'environment/check-converter.py'],env)
        job.command('shape',[PY,'-u','-m','mtk_llm_sdk.shape_fixer',source/'quant','128t512c','1t512c',
                             '--np_compat','8','-o',work/'fixed'],env,in_work=True)
        g=work/'graph'
        job.command('compact',[PY,S/'lfm_fast_graph.py',work,g,'--short','--select','--pick','group','--cache','512'],env,in_work=True)
        for key in ('decode','prefill'):
            ref=orig['graphs']['group'][key]
            meta=read(g/(key+'.json'))
            check(all(meta[k]==ref[k] for k in ('nodes','w4','w4_sha256','cache_sha256','tokens')),
                  '改形改变了 W4、缓存量化或图结构 '+key)
            shutil.copyfile(g/(key+'.json'),job.out/(key+'.json'))
        job.command('main',[sys.executable,T/'build_stream.py','entry','--cache','512'],env)
        job.command('shadow',[sys.executable,T/'build_stream.py','shadow','--cache','512'],env)
        out=job.out/'bin'
        out.mkdir()
        for n in ('main_stream512','main_stream512.json','shadow512.so'):
            shutil.copyfile(work/'build'/n,out/n)
        d=work/version
        d.mkdir()
        def tool(label, program, *argv):
            job.command(label,[NP/'bin'/program,*argv],dict(LD_LIBRARY_PATH=str(NP/'lib')))
            return (job.out/'logs'/(label+'.log')).read_text(errors='replace')
        for k in ('decode','prefill'):
            log=tool(k,'ncc-tflite',*flags,'-d',d/(k+'.orig'),g/(k+'.tflite'))
            check(log.count('has 1 Execution Step(s)')==log.count('Target: MDLA_5_0')==1
                  and log.count('ArgMaxLayer')==2, '非预期执行计划')
        tool('pair','extract-shared','-e','intersection','-v',
             '-i',','.join(str(d/(k+'.orig')) for k in ('prefill','decode')),
             '-o',','.join(str(d/n) for n in FILES[:2]),'-s',d/'shared.bin')
        result=dict(flags=flags,files={n:digest(d/n) for n in FILES},accepted=True)
        for k,t in [('decode',1),('prefill',128)]:
            desc=tool(k+'-ports','neuronrt','-m','null','-d','-c','0','--use-random-inputs=0','-a',d/(k+'.dla'))
            result[k]=ports(desc,(d/'shared.bin').stat().st_size,t,cache=CACHE)
        dump(job.out/'candidates.json',{version:result})
        job.data.update(candidates={version:result})
        print('CANDIDATES',job.run,version,flush=True)


def package_files(package,base):
    ref=inventory(MODEL,'stream')
    names=files(package/SUMS)
    check(base==ref['manifest_sha256'] and set(names)==set(ref['files']) and
          {k for k,h in names.items() if h!=ref['files'][k]}==CHANGED,'短包来源或变更范围不符')
    check(all(digest(package/n)==h for n,h in names.items()),'短包文件与清单不符')
    return names


def publish(a):
    check(not RELEASE.exists(),'已有 512c 成品，拒绝覆盖')
    build,source=existing(a.build,'context512')
    _,work=locations(MODEL,a.build)
    candidate=source['candidates']['c512']
    matched={}
    for key,kind in [('timing','board-timing'),('edges','board-edges512'),('series','board-sustained')]:
        run=getattr(a,key)
        folder,m=existing(run,kind)
        proof={'c512/'+n:h for n,h in candidate['files'].items()}
        proof.update(main_stream512=digest(build/'bin/main_stream512'),
                     **{'c512/libmtk_llm.so':digest(build/'bin/shadow512.so')})
        check(m.get('graph_run')==a.build and m['device_cleaned'] and {'shadow','c512'}==set(m['arms']) and
              all(m['overlay'].get(n)==h for n,h in proof.items()),'成品未通过同版本的板测 '+key)
        data=read(folder/'summary.json')
        if key=='timing':
            check(m['rounds']>=10 and data['stats']['c512']['decode_tps']>data['stats']['shadow']['decode_tps'],
                  '512c 未达到同批吞吐提升')
        if key=='edges':
            check(data['cases']['over-limit']['rejected'],'缺少超窗记录')
        matched[key]=dict(run=run,sha256=digest(folder/'summary.json'))
    ref=inventory(MODEL,'stream')
    with work_lock(work), Experiment(MODEL,'context512-publish',['stream']) as job:
        job.data.update(build_run=a.build,packages=[ref],proof=matched,cache=CACHE,serial=a.serial)
        with tempfile.TemporaryDirectory(dir=RELEASE.parent,prefix='lfm-512-') as tmp:
            stage=Path(tmp)/'release'
            pkg=stage/'device'
            pkg.mkdir(parents=True)
            paths={n:STREAM/'device'/n for n in ref['files'] if n not in CHANGED}
            paths.update(main=build/'bin/main_stream512',**{'libmtk_llm.so':build/'bin/shadow512.so'})
            paths.update({n:work/'c512'/n for n in FILES})
            check(all(digest(paths[n])==candidate['files'][n] for n in FILES),'临时编译图变化')
            for n,p in paths.items():
                shutil.copyfile(p,pkg/n)
            cfg=(STREAM/'device/config.yaml').read_text()
            (pkg/'config.yaml').write_text(cfg.replace('cacheSize: 1024','cacheSize: 512')
                                            .replace('maxTokenLength: 1024','maxTokenLength: 512'))
            paths['config.yaml']=pkg/'config.yaml'
            (pkg/SUMS).write_text(''.join(f'{digest(pkg/n)}  {n}\n' for n in sorted(paths)))
            names=package_files(pkg,ref['manifest_sha256'])
            job.acquire_board()
            cmd=[sys.executable,T/'test_release.py','--path',pkg,'--reference',STREAM/'device',
                 '--capacity','512','--serial',a.serial]
            job.command('smoke',cmd)
            folder,=(job.out/'runs').iterdir()
            smoke=read(folder/'summary.json')
            identity=digest(pkg/SUMS)
            check(smoke['release_sha256']==identity and smoke['reference_sha256']==ref['manifest_sha256']
                  and smoke['text_equal']==5 and smoke['chat_equal'] and smoke['long_equal']
                  and smoke['rejected_513'] and smoke['fast']['steps']==384
                  and 'Filesystem' in (folder/'cleanup.log').read_text(),'独立短包未通过')
            matched['release']=dict(run=folder.name,sha256=digest(folder/'summary.json'))
            final=dict(build=a.build,source_stream=ref['manifest_sha256'],package_sha256=identity,files=names,
                       cache=CACHE,publish=job.run,proof=matched,compile=candidate)
            dump(stage/'manifest.json',final)
            dump(job.out/'release.json',final)
            job.data.update(package_sha256=identity)
            stage.rename(RELEASE)
        print('RELEASE',RELEASE,identity,flush=True)


def verify_release(replay=False):
    data=read(LOCK)
    pkg=RELEASE/'device'
    check(data==read(RELEASE/'manifest.json') and digest(pkg/SUMS)==data['package_sha256'] and
          package_files(pkg,data['source_stream'])==data['files'] and data['cache']==512,'短包未登记')
    check(all(data['files'][n]==data['compile']['files'][n] for n in FILES),'发布图与编译指纹不同')
    if replay:
        from bench_stream import replay as verify_bench
        for k in ('timing','edges','series'):
            proof=data['proof'][k]
            folder,_=locations(MODEL,proof['run'])
            check(digest(folder/'summary.json')==proof['sha256'],'短包实测证据变化 '+k)
            verify_bench(proof['run'])
        root,_=existing(data['publish'],'context512-publish')
        proof=data['proof']['release']
        path=root/'runs'/proof['run']/'summary.json'
        check(digest(path)==proof['sha256'] and read(path)['release_sha256']==data['package_sha256'],'短包验收变化')
    print('[PASS] LFM 512c 两张 MDLA 图、容量护栏、贪心运行库与归档指纹')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='action',required=True)
    b=commands.add_parser('build')
    b.add_argument('source',type=Path)
    b.add_argument('--bw',action='store_true')
    r=commands.add_parser('publish')
    for k in ('build','timing','edges','series'):
        r.add_argument('--'+k,required=True)
    r.add_argument('--serial',default='YOUR_ADB_SERIAL')
    v=commands.add_parser('verify')
    v.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.action=='build':
        compile_pair(a.source.resolve(),a.bw)
    elif a.action=='publish':
        publish(a)
    else:
        verify_release(a.replay)
