"""构建、发布或复核 LFM2.5 流式版。复用已核验 W4A16 图和 SKU 专用 uSDK。"""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

from shared_np8 import CLI, ROOT, SUMS, check, digest, dump

sys.path.insert(0,str(ROOT/'environment'))
from experiment import Experiment, locations, verify_archive, read
from runs import verified
from release816 import files, inventory, verify

MODEL='lfm2.5'
TOOLS=CLI/'tools'
FAST=ROOT/'outputs/LFM816-Fast/device'
STREAM=ROOT/'outputs/LFM816-Stream'
LOCK=CLI/'evidence/stream816.json'


def existing(run,kind):
    return verified(MODEL,run,kind)


def compile_job(controls):
    with Experiment(MODEL,'cli-build',['fast']) as job:
        job.data.update(packages=[inventory(MODEL,'fast')],controls=controls,
                        scripts={p.name:digest(p) for p in TOOLS.glob('build_*.py')})
        verify(MODEL,'fast')
        out=job.out/'bin'
        out.mkdir()
        env=dict(LFM_WORK=str(job.work))
        def compile_one(name,args):
            job.command(name,[sys.executable,TOOLS/args[0],*args[1:]],env)
            shutil.copyfile(job.work/'build'/name,out/name)
        compile_one('main_stream',['build_stream.py','entry'])
        for tag in ('dispatch','shadow'):
            compile_one(tag+'.so',['build_stream.py',tag])
            if controls:
                compile_one('profile_'+tag+'.so',['build_stream.py',tag,'--profile'])
        shutil.copyfile(job.work/'build/main_stream.json',out/'main_stream.json')
        if controls:
            compile_one('profile_compact_group.so',['build_compact.py','group','--profile'])
        print('BUILD',job.run,flush=True)


def pair(package,reference):
    names=files(package/SUMS)
    ref=inventory(MODEL,'fast')
    check(set(names)==set(ref['files']) and
          set(n for n,h in names.items() if h!=ref['files'][n])=={'main','libmtk_llm.so'},'流式包存在未预期改动')
    check(all(digest(package/n)==h for n,h in names.items()),'设备包文件与清单不符')
    check(reference==ref['manifest_sha256'],'流式包的来源指纹变化')
    return names


def publish(args):
    check(not STREAM.exists(),'已有流式包，拒绝覆盖')
    build,source=existing(args.build,'cli-build')
    matched={}
    for category,kind in [('timing','board-timing'),('edges','board-edges'),('series','board-sustained')]:
        run=getattr(args,category)
        folder,m=existing(run,kind)
        check(m['build_run']==args.build and m['build_sha256']==digest(build/'manifest.json') and
              'shadow' in m['arms'] and m['overlay']['main_stream']==digest(build/'bin/main_stream') and
              m['overlay']['shadow/libmtk_llm.so']==digest(build/'bin/shadow.so') and
              m.get('device_cleaned'),'未实测本次编译的流式版 '+category)
        if category=='timing':
            check('fast' in m['arms'] and m['rounds']>=10,'缺正式 A/B')
        matched[category]=dict(run=run,sha256=digest(folder/'summary.json'))
    check(source['packages'][0]==inventory(MODEL,'fast'),'流式包依赖变化')
    with Experiment(MODEL,'stream-publish',['fast']) as job:
        job.data.update(build_run=args.build,serial=args.serial,proof=matched)
        with tempfile.TemporaryDirectory(dir=STREAM.parent,prefix='lfm-stream-') as tmp:
            stage=Path(tmp)
            pkg=stage/'device'
            pkg.mkdir()
            paths={n:FAST/n for n in source['packages'][0]['files']}
            paths.update(main=build/'bin/main_stream',**{'libmtk_llm.so':build/'bin/shadow.so'})
            for n,p in paths.items():
                shutil.copyfile(p,pkg/n)
            (pkg/SUMS).write_text(''.join(f'{digest(pkg/n)}  {n}\n' for n in sorted(paths)))
            base=source['packages'][0]['manifest_sha256']
            names=pair(pkg,base)
            job.acquire_board()
            job.command('smoke',[sys.executable,TOOLS/'test_release.py','--path',pkg,
                                 '--reference',FAST,'--serial',args.serial])
            folder,=(job.out/'runs').iterdir()
            smoke=read(folder/'summary.json')
            digest_manifest=digest(pkg/SUMS)
            check(smoke['release_sha256']==digest_manifest and smoke['reference_sha256']==base and
                  smoke['text_equal']==5 and smoke['chat_equal'] and smoke['long_equal'] and
                  smoke['rejected_1025'] and 'Filesystem' in (folder/'cleanup.log').read_text(),'成品包未通过')
            matched['release']=dict(run=folder.name,sha256=digest(folder/'summary.json'))
            data=dict(build=args.build,source_fast=base,package_sha256=digest_manifest,files=names,
                      publish=job.run,proof=matched)
            dump(stage/'manifest.json',data)
            dump(job.out/'release.json',data)
            # 归档完成后一次性移动目录，避免读取只复制了一半的设备包。
            job.data.update(package_sha256=digest_manifest)
            final=stage/'release'
            final.mkdir()
            (stage/'device').rename(final/'device')
            (stage/'manifest.json').rename(final/'manifest.json')
            final.rename(STREAM)
    print('RELEASE',STREAM,digest_manifest,flush=True)


def verify_release(replay=False):
    release=read(LOCK)
    check(release==read(STREAM/'manifest.json'),'流式登记文件与发布不符')
    check(digest(STREAM/'device'/SUMS)==release['package_sha256'] and
          pair(STREAM/'device',release['source_fast'])==release['files'],'流式包校验失败')
    if replay:
        from bench_stream import replay as verify_bench
        for category in ('timing','edges','series'):
            proof=release['proof'][category]
            root,_=locations(MODEL,proof['run'])
            check(digest(root/'summary.json')==proof['sha256'],'证据摘要变化 '+category)
            verify_bench(proof['run'])
        root,_=existing(release['publish'],'stream-publish')
        proof=release['proof']['release']
        path=root/'runs'/proof['run']/'summary.json'
        check(digest(path)==proof['sha256'] and read(path)['release_sha256']==release['package_sha256'],'实测成品包变化')
    print('[PASS] 流式版复用原 fast 的 20 个文件，仅替换入口与运行库')
    return release


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    b=sub.add_parser('build')
    b.add_argument('--controls',action='store_true')
    r=sub.add_parser('publish')
    for key in ('build','timing','edges','series'):
        r.add_argument('--'+key,required=True)
    r.add_argument('--serial',default='YOUR_ADB_SERIAL')
    v=sub.add_parser('verify')
    v.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.action=='build':
        compile_job(a.controls)
    elif a.action=='publish':
        publish(a)
    else:
        verify_release(a.replay)
