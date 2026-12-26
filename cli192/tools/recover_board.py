"""只读检查 2048c 板测采集记录，使用新编号恢复主机分析。不会执行 ADB。"""
import argparse
from pathlib import Path
import re
import shutil
import sys

from bench_context import package, replay, write_rows
from shared_np8 import CLI, SUMS, check, digest, dump
from stream_job import Experiment, MODEL, existing, read
from runs import metadata, verified
from ptq_registry import VERSIONS

FIXTURE=CLI/'evidence/recovery2048.json'
OUTPUTS={'lfm-teacher':'positions.csv','lfm-natural':'passages.csv','lfm-board-context':'samples.csv'}


def device_proof(root,m,build):
    """验证采集、卸载、输入与包的对应关系，旧报告复核和断点恢复共用。"""
    check(m.get('device_cleaned') is True and m.get('cache')==2048 and m['versions']==VERSIONS and
          m['precision']=='W4A16' and m['board']=='Titan 1\nmt6897\nMT8792' and m['cpu']=='f0'
          and m['powerhal_ms']==[30000,25000], '缺少清理记录或设备条件变化')
    remote=m['remote']
    check(re.fullmatch(r'/data/local/tmp/lfm_stream\.[a-zA-Z0-9]{6}',remote),'临时目录来源异常')
    check(m['build_run']==build['run'] and m['package_sha256']==build['manifest_sha256'] and
          build['cache']==2048 and m.get('source_run',build['source'])==build['source'],'部署包与构建不匹配')
    clean=(root/'board-cleanup.log').read_text()
    check('Filesystem' in clean and clean.splitlines()[0].split()[-1]==remote,'清理回执不完整')
    deployed=(root/'verify.log').read_text().splitlines()
    check(deployed and deployed[0].split()==[m['package_sha256'],SUMS] and
          sorted(deployed[1:])==sorted(n+': OK' for n in build['files']),'板端包文件校验不符')
    adb=(root/'adb.log').read_text()
    check('test ! -e '+remote in adb and adb.rstrip().endswith('board-cleanup.log'),'设备清理命令不完整')
    codes=m.get('device_exit_codes')
    expected={'verify.log':0,'status.log':0,'board-cleanup.log':0}
    if m['kind']=='lfm-board-context':
        expected.update({name+'.log':0 for name in m['tests']})
        if m['full']:
            expected['overflow.log']=2
        for name,spec in m['tests'].items():
            filename=spec['file']
            check(Path(filename).name==filename and filename not in ('.','..'),'非法输入名称')
            if filename in build['files']:
                check(spec['sha256']==build['files'][filename],'设备内置输入不符')
            else:
                p=root/filename
                check(digest(p)==spec['sha256'] and spec['sha256']+'  '+remote+'/'+filename in adb,
                      '独立输入或板端指纹不符 '+name)
                check([len(s.split()) for s in p.read_text().splitlines()]==spec['lengths'],'输入长度不符')
    else:
        log='teacher.log' if m['kind']=='lfm-teacher' else 'natural.log'
        expected[log]=0
        check(m['entry_sha256']+'  '+remote+'/main_teacher' in adb,'诊断入口板端指纹不符')
    if codes is not None:
        check(codes==expected,'板端采集返回码不完整或异常')
    for name in expected:
        check(name in m['artifacts'] and (root/name).is_file() and '\n'+name+'\n' in adb,
              '缺少采集日志 '+name)


def eligible(folder,m):
    check(m['kind'] in OUTPUTS and m['state'] in ('failed','cancelled')
          and not m.get('recovered_from'),'只能恢复已结束且未通过的原始采集任务')
    if 'device_exit_codes' in m:
        stages=m.get('stages',{})
        check('captured' in stages and 'cleaned' in stages and
              stages['captured']['logs']==sorted(m['device_exit_codes']) and
              stages['cleaned']['remote']==m['remote'],'设备阶段未完成')
    else:
        # 此前版本未逐条保存退出码。只接收复盘中逐位置对齐的这一份历史失败清单。
        approved=read(FIXTURE)
        check(m['run']==approved['run'] and digest(folder/'manifest.json')==approved['manifest_sha256']
              and m['kind']=='lfm-teacher' and 'Errno 12' in m['error'],'旧实验缺少可信的采集完成证明')


def analyze(folder,m):
    _,build=package(m['build_run'])
    device_proof(folder,m,build)
    if m['kind']=='lfm-board-context':
        check(m['tests'] and (m['full'] or 'evaluation' in m['tests']),'缺少有效测试')
        if 'warm' in m['tests']:
            from report_shared import ids
            baseline=ids((folder/'warm.log').read_text(errors='replace'))
            check(m['rounds']>0 and all(ids((folder/f'timed-{i:02}.log').read_text(errors='replace'))==baseline
                  for i in range(1,m['rounds']+1)),'预热和实测输出不同')
        return replay(folder,m)
    adb=(folder/'adb.log').read_text()
    if m['kind']=='lfm-teacher':
        from ptq_teacher import analyze as teacher
        base=folder
        check(digest(folder/'main_teacher')==m['entry_sha256'],'诊断入口文件发生变化')
        result=teacher(folder,m)
    else:
        from ptq_natural import analyze as natural
        base,ref=existing(m['reference'],'lfm-natural')
        check(ref['precision']=='FP32' and ref['registered_weights']==m['registered_weights'],'原文参考错误')
        result=natural(base,folder)
    if m.get('entry_source'):
        entry,em=existing(m['entry_source'],'lfm-teacher')
        check(digest(entry/'main_teacher')==em['entry_sha256']==m['entry_sha256'],'入口来源错误')
    for name in ('evaluation.ids','history.ids'):
        check(digest(base/name)+'  '+m['remote']+'/'+name in adb,'设备输入变化 '+name)
    return result


def recover(run,check_only=False):
    folder,meta=metadata(MODEL,run,states=('failed','cancelled'))
    eligible(folder,meta)
    before=digest(folder/'manifest.json')
    _,m=verified(MODEL,run,meta['kind'],states=('failed','cancelled'),pin=before)
    rows,summary=analyze(folder,m)
    check(digest(folder/'manifest.json')==before,'恢复过程中来源变化')
    if check_only:
        print('[CHECK]',run,m['kind'],len(rows),'条记录，可离线恢复')
        return
    with Experiment(MODEL,m['kind'],m['variants']) as job:
        check(job.data['versions']==m['versions'] and job.data['registered_weights']==m['registered_weights'],
              '工具链或权重已变更')
        for key in ('board','serial','cpu','powerhal_ms','remote','device_cleaned','device_exit_codes',
                    'build_run','source_run','package_sha256','cache','precision','reference','board_run',
                    'entry_source','entry_sha256','tests','rounds','full','tokens','lengths'):
            if key in m:
                job.data[key]=m[key]
        job.data.update(recovered_from=run,source_manifest_sha256=before,argv=sys.argv,
                        recovery='offline',capture_stages=m.get('stages',{}))
        # 只复制源日志、输入、诊断入口和时间戳，不继承失败任务的统计结果。
        for name,h in m['artifacts'].items():
            if '/' in name or not (name.endswith(('.log','.ids')) or name in ('main_teacher','wall.json')):
                continue
            shutil.copyfile(folder/name,job.out/name)
            check(digest(job.out/name)==h,'恢复文件发生变化 '+name)
        job.checkpoint('verified_capture',original=run)
        write_rows(job.out/OUTPUTS[m['kind']],rows)
        dump(job.out/'summary.json',summary)
        job.checkpoint('analyzed',rows=len(rows))
    print('[RECOVERED]',run,'->',job.run,len(rows),'条记录，无新增板测')
    return job.run


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('--check',action='store_true',help='只验证来源并尝试复算，不创建新编号')
    args=p.parse_args()
    try:
        recover(args.run,args.check)
    except (KeyError,ValueError,OSError,IndexError) as exc:
        sys.exit(f'[REJECT] {args.run} {exc}')
