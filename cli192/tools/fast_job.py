"""重建快速版并自动归档。只有显式指定 --device 才会连接 Titan 1。"""
import argparse
from pathlib import Path
import shutil
import sys

from shared_np8 import CLI, ROOT, SUMS, check, digest, dump
from build_np8_fast import FLAGS
from bench_fast import REF
sys.path.insert(0,str(ROOT/'environment'))
from experiment import Experiment, read
from release816 import inventory

T=CLI/'tools'
MODEL='lfm2.5'


def run(a):
    with Experiment(MODEL,'fast-rebuild',['fast'],a.keep) as job:
        work=job.work/'build-fast'
        out=job.out
        job.data.update(reference=REF.name,source_graphs=str(a.source.resolve()),compile_flags=FLAGS,
                        packages=[inventory(MODEL,'shared')],device=a.device,serial=a.serial if a.device else None,
                        scripts={k.name:digest(k) for k in T.glob('*.py')},runs={})
        env={'LFM_WORK':str(work)}
        args=[sys.executable,T/'build_np8_fast.py',a.source.resolve(),work,out/'device']
        if a.device:
            args.append('--controls')
        job.command('compile',args,env)
        host=out/'host'
        host.mkdir()
        for name in ('build.json','build/main_lfm192.json','build/main_fast.json'):
            if (work/name).is_file():
                shutil.copyfile(work/name,host/Path(name).name)
        for name in ('group','raw','logs'):
            if (work/name).is_dir():
                shutil.copytree(work/name,host/name,ignore=shutil.ignore_patterns('*.tflite','*.dla','*.bin'))
        meta=read(host/'build.json')
        job.data.update(package_sha256=digest(out/'device'/SUMS),ncc_sha256=meta['ncc_sha256'])
        check(job.data['package_sha256']==meta['package_sha256'],'发布包编译指纹有误')
        job.save()
        if not a.device:
            return
        job.acquire_board()
        job.command('formal-pick',[sys.executable,T/'test_pick.py','--serial',a.serial],env)
        for stage,options in [
            ('diagnostic','base debug opt audit neon --rounds 3'),
            ('timing','base release raw group --rounds 10'),
            ('profile','opt gprof --rounds 5'),
            ('edges','base group --edges'),
            ('series','group --series'),
            ('release','')]:
            # 本批独占 runs，每步只能新增一个已回收且有摘要的实验。
            before=set((out/'runs').glob('*'))
            extra=[T/'bench_fast.py',*options.split()] if options else [T/'test_release.py','--path',out/'device']
            job.command(stage,[sys.executable,*extra,'--serial',a.serial],env)
            folder,=set((out/'runs').iterdir())-before
            check(read(folder/'summary.json')['run']==folder.name and
                  'Filesystem' in (folder/'cleanup.log').read_text(),stage+' 缺少摘要或回收证据')
            job.data['runs'][stage]=folder.name
            job.save()
        dump(out/'runs.json',job.data['runs'])
        report=[sys.executable,T/'report_fast.py','--root',out]
        job.command('report',report+['--save'])
        job.command('replay',report)
        print('已完成闭环',job.run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='包含 fixed/llm 的 8.16 原图目录')
    p.add_argument('--device',action='store_true')
    p.add_argument('--keep',action='store_true')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    run(p.parse_args())
