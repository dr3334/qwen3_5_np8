"""统一验收，离线各等级与显式真机任务共用独立记录。"""
import argparse
import csv
import errno
import time
import sys

from experiment import Experiment
from ptq_registry import TAGS, dataset
from release816 import inventory, variants, PTQ, CHOICES
from study import MODELS, ROOT, read, require


def check_tables(folder,stem,report):
    expected={'.md','.csv','.json'}
    lengths={'.csv':1+len(report['groups'])}
    if 'fp32' in report:
        lengths.update({'.questions.csv':200,'.positions.csv':2626,'.long.csv':72,'.rounds.csv':33})
        expected.update(lengths)
    names=sorted(p.name for p in folder.glob(stem+'.*') if p.is_file() and p.stat().st_size)
    require({stem+ext for ext in expected}==set(names),stem+' 报告缺失或多余')
    for ext,count in lengths.items():
        with (folder/(stem+ext)).open(encoding='utf-8-sig',newline='') as f:
            require(sum(1 for _ in csv.DictReader(f))==count,stem+ext+' 报告行数不符')
    return names


def read_reports(folder,stem):
    # 子进程刚关闭 D 盘文件后，WSL 偶发 EACCES。只重读本次新报表，不重跑任务或修改权限。
    for attempt in range(3):
        try:
            report=read(folder/(stem+'.json'))
            return report,check_tables(folder,stem,report)
        except PermissionError as exc:
            if exc.errno!=errno.EACCES or attempt==2:
                raise
            print('[RETRY] 暂时无法读入新报告',exc.filename,flush=True)
            time.sleep((0.2,0.8)[attempt])


def accept(a):
    lfm = a.model == 'lfm2.5'
    targets = variants(a.model,a.variant,a.device)
    ptq=[tag for tag in targets if tag in PTQ]
    require(not a.device or a.level=='L3', '只有 L3 能上板')
    require(not lfm or (a.vision=='off' and not a.base_run), 'LFM 仅支持独立文本包')
    branch = ROOT/'branches'/a.model
    tools = branch/'cli192/tools'
    levels = ['L1','L2','L3'] if a.level=='all' else [a.level]
    with Experiment(a.model,'device' if a.device else 'offline',targets,a.keep) as job:
        job.data.update(levels=levels,vision=a.vision,argv=sys.argv[1:])
        print('[SCOPE]',a.model,','.join(levels),','.join(targets),flush=True)
        if 'L2' in levels or 'L3' in levels:
            job.data['packages']=[inventory(a.model,v) for v in targets]
            if lfm and 'fast' in targets:
                job.data['compile_flags']=read(ROOT/'outputs/LFM816-Fast/host/build.json')['flags']
        if 'L1' in levels:
            job.command('guard',[sys.executable,'environment/test_experiment.py'])
            job.command('L1',['bash','environment/verify.sh',a.model,'L1'])
            if lfm:
                job.command('metrics',[sys.executable,tools/'test_metrics.py'])
                if not ('L3' in levels and len(ptq)>1):
                    job.command('ptq-tests',[sys.executable,tools/'test_ptq.py'])
        if 'L2' in levels:
            job.command('L2',[sys.executable,'environment/inspect_np8.py','verify-lfm' if lfm else 'verify-qwen'])
            job.command('packages',[sys.executable,'environment/release816.py',a.model,'--variant',a.variant])
        if 'L3' in levels:
            hist={}
            if 'base' in targets:
                job.command('L3',['bash','environment/verify.sh',a.model,'L3'])
                hist['base']=read(branch/'experiments/evidence/converter816.json')['run']
            if 'shared' in targets:
                job.command('shared',[sys.executable,tools/'report_shared.py','registered'])
                hist['shared']=read(branch/'experiments/evidence/shared-window.json')['big']['run']
            if 'fast' in targets:
                job.command('fast',[sys.executable,tools/'report_fast.py'])
                hist['fast']=read(branch/'cli192/evidence/fast816.json')['runs']
            if 'stream' in targets:
                job.command('stream',[sys.executable,tools/'stream_job.py','verify','--replay'])
                hist['stream']=read(branch/'cli192/evidence/stream816.json')['proof']
            if 'short' in targets:
                job.command('short',[sys.executable,tools/'context512.py','verify','--replay'])
                hist['short']=read(branch/'cli192/evidence/context512.json')['proof']
            if ptq:
                legacy=[tag for tag in ptq if tag in TAGS]
                batches=['ptq2048'] if len(legacy)>1 else legacy
                batches.extend(tag for tag in ptq if tag not in TAGS)
                if 'ptq2048' in batches:
                    job.command('ptq-tests',[sys.executable,tools/'test_ptq.py','--integration'])
                pins={}
                job.data['reports']={}
                for tag in batches:
                    stem='ptq2048' if tag in TAGS else tag
                    dest=job.out/(stem+'.json')
                    job.command(stem,[sys.executable,tools/'verify_ptq.py','--variant',tag,'--output',dest,'--tables'])
                    report,reports=read_reports(job.out,stem)
                    _,_,expected=dataset(tag)
                    require(report['mode']=='offline' and {k:v['sources'] for k,v in report['groups'].items()}==expected,
                            tag+' 验收范围或来源不完整')
                    for run,digest in report['verified_manifests'].items():
                        require(pins.setdefault(run,digest)==digest,run+' 多批次清单指纹冲突')
                    job.data['reports'][tag]=reports
                    # 同包同名的旧 32 条成绩保留，配对重测编号放在自己的批次。
                    if tag in TAGS or tag=='ptq2048':
                        hist.update(expected)
                    else:
                        hist[tag]=expected
                job.data.update(dependencies=sorted(pins),dependency_pins=pins)
            job.data['replayed']=hist
        if a.device:
            job.data.update(serial=a.serial,target=targets[0],base_run=a.base_run)
            cmd=[sys.executable,'environment/doctor.py','live',a.model,'--variant',targets[0],
                 '--serial',a.serial,'--vision',a.vision]
            if a.base_run:
                cmd.extend(['--base-run',a.base_run])
            # 2048c 的 bench_context 会为实测另开带设备锁的实验，父进程不重复申请。
            if not ptq:
                job.acquire_board()
            job.command('device',cmd)
            if ptq:
                capture=read(job.out/'device2048.json')
                require(capture['cleaned'] and capture['manifest_sha256']==job.data['packages'][0]['manifest_sha256']
                        and capture['variant']==targets[0] and capture['serial']==a.serial,
                        '2048c 设备实测来源与所选包不符')
                job.data['device_run']=capture
                job.data['dependencies'].append(capture['run'])
            elif lfm:
                folder, = (job.out/'runs').iterdir()
                proof = read(folder/('result.json' if targets[0]=='base' else 'summary.json'))
                actual = (proof['package'] if targets[0]=='base' else proof['release_sha256']
                          if targets[0] in ('fast','stream','short') else read(folder/'meta.json')['manifests']['B'])
                require(actual==job.data['packages'][0]['manifest_sha256'], '上板清单与选定版本不符')
                require('Filesystem' in (folder/'cleanup.log').read_text(), '缺少板端回收证据')
                job.data['device_run']=dict(run=folder.name,manifest_sha256=actual,cleaned=True)
                print('[PASS] Titan 1',targets[0],actual,folder.name)
        job.save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=MODELS)
    p.add_argument('--variant',choices=CHOICES,default='auto')
    p.add_argument('--level',choices=['L1','L2','L3','all'],required=True)
    p.add_argument('--device',action='store_true')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--base-run')
    p.add_argument('--vision',choices=['off','on'],default='off')
    p.add_argument('--keep',action='store_true',help='保留本次成功任务的 WSL 工作副本')
    accept(p.parse_args())
