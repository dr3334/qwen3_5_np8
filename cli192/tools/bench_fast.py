"""Titan 1，独立临时部署。A 为已核验共享包，候选仅覆盖单独目录中的指定文件。"""
from board_np8 import new_run
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time

from bench_shared import ADB, win, tokens
from shared_np8 import TARGET, SUMS, STORY, ROOT, EVIDENCE, digest, check, dump, verify
from report_shared import parse, series
from lfm_metrics import detail, aggregate

OUT = ROOT / 'outputs/LFM816-Fast'
BASE = TARGET/'device'
REFERENCE = json.loads((Path(__file__).resolve().parents[2]/'experiments/evidence/shared-window.json').read_text())['big']
REF = EVIDENCE/'runs'/REFERENCE['run']
# label: (入口，运行库，图，命令行开关)
ARMS = {
    'base': ('main', '', '', ''),
    'group': ('main_lfm192', 'compact_group', 'group', ''),
    'gprof': ('main_lfm192', 'profile_compact_group', 'group', 'LFM_PROFILE=1'),
    'raw': ('main_fast', 'compact_raw', 'raw', ''),
    'debug': ('main_fast', 'profile', '', 'LFM_PROFILE=1'),
    'opt': ('main_fast', 'profile_opt', '', 'LFM_PROFILE=1'),
    'audit': ('main_fast', 'profile_opt', '', 'LFM_PROFILE=1 LFM_NEON=1 LFM_CHECK=1'),
    'neon': ('main_fast', 'profile_opt', '', 'LFM_PROFILE=1 LFM_NEON=1'),
    'release': ('main_fast', 'release', '', ''),
    'fast': ('main_fast', 'release', '', 'LFM_NEON=1'),
}


def get_ids(path):
    return tokens(path.read_text(errors='replace'))


def run(args):
    build = Path(os.environ['LFM_WORK']).resolve() / 'build'
    arms = args.arms
    check(len(set(arms))==len(arms) and args.rounds>0, '重复方案或空轮次')
    _, files = verify()
    folder = new_run(OUT)
    print(folder, flush=True)
    ref = get_ids(REF/'single128-01-B.log')
    cases = get_ids(REF/'cases-B.log')
    check(len(ref)==1 and len(ref[0])==129 and len(cases)==5, '基准无效')

    def adb(*argv, raw=None):
        p = sp.run([str(ADB),'-s',args.serial,*argv], stdin=sp.DEVNULL, stdout=sp.PIPE,
                   stderr=sp.STDOUT,timeout=185)
        out = p.stdout.decode(errors='replace').replace('\r','')
        with (folder/'adb.log').open('a') as f:
            f.write(' '.join(argv)+'\n'+(out if not raw else str(raw))+'\n')
        if raw:
            (folder/raw).write_bytes(p.stdout)
        check(p.returncode==0, 'ADB '+out[-800:])
        return out.strip()

    def shell(cmd, raw=None):
        return adb('shell',cmd,raw=raw)

    def push(src, dest):
        adb('push',win(src),dest)
        check(shell('sha256sum '+dest).split()[0]==digest(src),'文件校验失败 '+dest)
        return digest(src)

    board = shell('getprop ro.product.model; getprop ro.board.platform; getprop ro.soc.model')
    check(board.splitlines()==['Titan 1','mt6897','MT8792'] and not shell('getprop debug.llm.loglevel'),'设备或日志配置不符')
    check(shell('taskset f0 cat /proc/self/status | grep Cpus_allowed_list').split()[-1]=='4-7','亲和性错误')
    free = int(shell('df -k /data/local/tmp').splitlines()[-1].split()[3])*1024
    check(free > (512 + 150*len(arms))*(1<<20), '空间不足')
    wall = {}
    meta = dict(run=folder.name, serial=args.serial, cpu='f0', board=board, sdk='3.4.2', converter='8.16.0',
                cli='1.9.2', precision='W4A16', arms={k:ARMS[k] for k in arms}, rounds=args.rounds,
                sustained=args.series, manifests={'B':digest(BASE/SUMS)}, input_sha256=digest(STORY),
                overlay={}, complete=False, reference=REF.name)
    remote=shell('mktemp -d /data/local/tmp/lfm_fast.XXXXXX')
    check(re.fullmatch(r'/data/local/tmp/lfm_fast\.[a-zA-Z0-9]{6}',remote),'临时目录错误')
    meta['remote']=remote
    rows=[]
    def infer(tag,name,cmd):
        exe,lib,graph,env = ARMS[tag]
        cfg = tag+'/config.yaml' if graph else 'config.yaml'
        command = f'cd {remote} && export LD_LIBRARY_PATH=$PWD/{tag}:$PWD:$LD_LIBRARY_PATH && {env} taskset f0 ./{exe} {cfg} {cmd} 2>&1'
        start=time.perf_counter()
        log=shell(command, name+'.log')
        wall[name]=(time.perf_counter()-start)*1000
        dump(folder/'wall.json',wall)
        check('PowerHAL Enable' in log and 'PowerHAL Free' in log and tokens(log) and
              not any(x in log for x in ('NeuroPilot API error','ERROR ','FATAL ')),name+' CLI 错误')
        return log

    try:
        dump(folder/'meta.json',meta)
        adb('push',*[win(BASE)+chr(92)+n for n in [*files,SUMS]],remote+'/')
        proof=shell(f'cd {remote} && chmod u+x main && sha256sum {SUMS} && sha256sum -c {SUMS}','base.verify')
        check(proof.split()[0]==meta['manifests']['B'] and proof.count(': OK')==len(files),'基准包不符')
        push(STORY,remote+'/story.txt')
        for tag in arms:
            exe,lib,graph,env = ARMS[tag]
            dst=remote+'/'+tag
            shell('mkdir '+dst)
            lock=meta['overlay'][tag]={}
            if exe!='main':
                lock[exe]=push(build/exe,remote+'/'+exe)
                shell('chmod u+x '+remote+'/'+exe)
            if lib:
                lock['libmtk_llm.so']=push(build/(lib+'.so'),dst+'/libmtk_llm.so')
            if graph:
                cfg=(BASE/'config.yaml').read_text()
                if exe=='main_lfm192':
                    cfg=cfg.replace('modelOutputType: INT16','modelOutputType: INT32')
                for key in ('prefill.dla','decode.dla','shared.bin'):
                    lock[key]=push(build/graph/key,dst+'/'+key)
                    cfg=cfg.replace('./'+key,'./'+tag+'/'+key)
                tmp=folder/(tag+'.yaml')
                tmp.write_text(cfg)
                lock['config.yaml']=push(tmp,dst+'/config.yaml')
        dump(folder/'meta.json',meta)
        if args.edges:
            check(arms[0]=='base' and len(arms)>1, '边界对照要求首组为 base')
            data=STORY.read_text().strip().split()*8
            records=[]
            for depth,lengths in [(31,[1,2,3,7,31,63,64,65,125,126,127,128,129,130,191,255,
                                      256,257,383,384,385,511,512,513,767,768,769,895,896,897,992]),
                                  (1,[993,1000,1008,1019,1022])]:
                prompts=folder/f'edges-{depth}.txt'
                prompts.write_text(''.join(' '.join(data[:i])+'\n' for i in lengths))
                push(prompts,remote+'/'+prompts.name)
                gold=None
                for tag in arms:
                    raw=infer(tag,f'edges-{depth}-{tag}',f'-i {prompts.name} --one-prompt-per-line --read-tokens -m {depth}')
                    seq=tokens(raw)
                    check([int(x) for x in re.findall(r'Num prompt tokens: (\d+)',raw)]==lengths and
                          len(seq)==len(lengths) and all(len(z)>0 for z in seq), '边界提示长度错误')
                    if gold is None:
                        gold=seq
                        continue
                    for n,a,b in zip(lengths,gold,seq):
                        first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
                        records.append(dict(arm=tag,tokens=n,limit=depth,equal=a==b,compared=len(a),
                                            first_difference=None if a==b else first+1))
                    print(tag,depth,'equal',sum(a==b for a,b in zip(gold,seq)),'/',len(seq),flush=True)
            # CLI 1.9.2 原版在已消费数等于 1024 时终止。优化版测满窗和零步。
            full=folder/'full.txt'
            full.write_text(''.join(' '.join(data[:i])+'\n' for i in [993,1023,1024]))
            push(full,remote+'/'+full.name)
            for tag in arms[1:]:
                raw=infer(tag,'full-'+tag,'-i full.txt --one-prompt-per-line --read-tokens -m 31')
                check([len(x) for x in tokens(raw)]==[32,2,1], '满窗计数异常')
                check('nan' not in raw.lower().split('[Latency]')[-1],'空 Decode 返回非法速度')
                check(tokens(raw)[0][:2]==gold[0], '满窗可对照前缀变化')
            with (folder/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=records[0].keys())
                w.writeheader()
                w.writerows(records)
            bad=[r for r in records if not r['equal']]
            dump(folder/'summary.json',dict(run=folder.name,tests=len(records),matching=len(records)-len(bad),
                 compared=sum(r['compared'] for r in records),bad=bad))
            print('mismatch',bad,flush=True)
            meta.update(complete=True, edges=True, aligned=not bad)
            check(not bad,'边界输出不一致')
            return
        for i in range(1 if args.series else args.rounds+1):
            order=arms if not i or i%2 else list(reversed(arms))
            for tag in order:
                name='warm' if args.series else ('warm' if not i else 'single')+f'-{i:02}-{tag}'
                log=infer(tag,name,'-i story.txt --read-tokens -m 128')
                check(tokens(log)==ref,'生成 ID 与历史基准不匹配 '+name)
                row=parse(folder/(name+'.log'),wall[name])
                row['variant']=tag
                detail(log,tag,row)
                print(name,round(row['prefill_ms'],3),row['decode_tps'],{k:round(v,1) for k,v in row.items() if k.endswith('_us')},flush=True)
                rows.append(row)
        if args.series:
            tag=arms[0]
            shell(f'cd {remote} && i=0; while [ $i -lt 48 ]; do cat story.txt; i=$((i+1)); done > series.txt')
            log=infer(tag,'series','-i series.txt --one-prompt-per-line --read-tokens -m 128')
            check(tokens(log)==ref*48,'持续运行未对齐')
            meta.update(complete=True)
            dump(folder/'meta.json',meta)
            return series(folder)
        if not args.no_cases:
            for tag in arms:
                log=infer(tag,'cases-'+tag,'-i cases.txt --one-prompt-per-line --read-tokens -m 31')
                check(tokens(log)==cases,'五题未对齐 '+tag)
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (folder/'samples.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        result=dict(run=folder.name, aligned=True, cases=0 if args.no_cases else 5, rounds=args.rounds,
                    id_sha256=rows[0]['id_sha256'], stats={})
        for tag in arms:
            result['stats'][tag]=aggregate([r for r in rows if r['variant']==tag],args.rounds)
        dump(folder/'summary.json',result)
        print(json.dumps(result,indent=2))
        meta.update(complete=True)
    finally:
        dump(folder/'meta.json',meta)
        shell(f'du -sk {remote} || true; rm -r {remote} && test ! -e {remote} && df -k /data/local/tmp','cleanup.log')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--series',action='store_true')
    p.add_argument('--edges',action='store_true')
    p.add_argument('--no-cases',action='store_true')
    a=p.parse_args()
    if a.series and len(a.arms)!=1:
        p.error('持续运行使用单组')
    run(a)
