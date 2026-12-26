"""同一套 LFM Fast W4A16 图和输入，交替测试 CLI 1.9.2 候选。共用静态文件，独立入口和库。"""
import argparse
import csv
from contextlib import nullcontext
import json
from pathlib import Path
import re
import statistics
import subprocess as sp
import sys
import time

from stream_job import Experiment, FAST, MODEL, locations, verify_archive, inventory, verify
from experiment import work_lock
from bench_fast import REF, get_ids
from bench_shared import ADB, win
from lfm_metrics import detail, aggregate
from report_shared import parse, ids
from shared_np8 import SUMS, STORY, check, digest, dump
from tune_np8 import RECIPES, FILES
from build_np8_fast import FLAGS

# 入口、动态库、是否采计时。原版指登记的 fast，保持其 108 字节分组选择输出。
ARMS = {'fast':('main','',False), 'early':('main_stream','',False),
        'dispatch':('main_stream','dispatch',False), 'shadow':('main_stream','shadow',False),
        'refprof':('main','profile_compact_group',True), 'disprof':('main_stream','profile_dispatch',True),
        'shprof':('main_stream','profile_shadow',True)}


GRAPH_FLAGS = dict(RECIPES,c512=FLAGS,c512bw=FLAGS+['--opt-bw'])
SHORT = {'c512','c512bw'}
ARMS.update({name:('main_stream','shadow',False) for name in RECIPES})
ARMS.update({name:('main_stream512','shadow512',False) for name in SHORT})


def emits_first(tag):
    return ARMS[tag][0]!='main'


class Board:
    def __init__(self, job, serial):
        self.job = job
        self.root = job.out
        self.serial = serial
        self.wall = {}
        self.meta = job.data

    def adb(self,*args,log=None,timeout=180,code=0):
        p=sp.run([str(ADB),'-s',self.serial,*args],stdout=sp.PIPE,stderr=sp.STDOUT,
                 timeout=timeout,stdin=sp.DEVNULL)
        out=p.stdout.decode(errors='replace').replace('\r','')
        with (self.root/'adb.log').open('a') as f:
            f.write(' '.join(args)+'\n'+(log or out)+'\n')
        if log:
            with (self.root/log).open('xb') as f:
                f.write(p.stdout)
            self.meta.setdefault('device_exit_codes',{})[log]=p.returncode
        check(p.returncode==code,'ADB 退出码 '+str(p.returncode)+' '+out[-500:])
        return out.strip()

    def shell(self,cmd,**kw):
        return self.adb('shell',cmd,**kw)

    def __enter__(self):
        board=self.shell('getprop ro.product.model; getprop ro.board.platform; getprop ro.soc.model')
        check(board.splitlines()==['Titan 1','mt6897','MT8792'],'设备不符')
        check(not self.shell('getprop debug.llm.loglevel'),'需默认日志级别')
        check(self.shell('taskset f0 cat /proc/self/status | grep Cpus_allowed_list').split()[-1]=='4-7',
              '亲和性不符')
        check(int(self.shell('df -k /data/local/tmp').splitlines()[-1].split()[3])>512*1024,'空间不足')
        self.remote=self.shell('mktemp -d /data/local/tmp/lfm_stream.XXXXXX')
        check(re.fullmatch(r'/data/local/tmp/lfm_stream\.[a-zA-Z0-9]{6}',self.remote),'临时路径异常')
        self.meta.update(remote=self.remote,serial=self.serial,board=board,cpu='f0',powerhal_ms=[30000,25000])
        return self

    def __exit__(self,*exc):
        s=self.remote
        self.shell(f'du -sk {s} || true; rm -r {s} && test ! -e {s} && df -k /data/local/tmp',log='board-cleanup.log')
        self.meta['device_cleaned']=True
        self.job.release_board()
        if exc[0] is None:
            self.job.checkpoint('captured',logs=sorted(self.meta['device_exit_codes']))
        self.job.checkpoint('cleaned',remote=s)

    def push(self,path,target):
        check(re.fullmatch(r'[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?',target)
              and '..' not in target and not target.startswith('.'),'非法相对路径')
        dest=self.remote+'/'+target
        self.adb('push',win(path),dest)
        h=digest(path)
        check(self.shell('sha256sum '+dest).split()[0]==h,'设备文件不符 '+target)
        return h

    def install(self,bins,tags,candidates=None,candidate_bins=None):
        files = self.meta['packages'][0]['files']
        if candidates:
            extra=sum((candidates/k/n).stat().st_size for k in tags if k in GRAPH_FLAGS for n in FILES)
            check(int(self.shell('df -k /data/local/tmp').splitlines()[-1].split()[3])*1024 > extra+(512<<20),
                  '板端不足以同时运行候选')
        self.adb('push',*[win(FAST)+chr(92)+n for n in [*files,SUMS]],self.remote+'/')
        ret=self.shell(f'cd {self.remote} && chmod u+x main && sha256sum {SUMS} && sha256sum -c {SUMS}', log='package.verify')
        check(ret.split()[0]==self.meta['packages'][0]['manifest_sha256'] and ret.count(': OK')==len(files),
              '设备基础图不符')
        self.meta['overlay']={}
        for entry in {ARMS[k][0] for k in tags} - {'main'}:
            p=(candidate_bins if entry.endswith('512') else bins)/entry
            self.meta['overlay'][entry]=self.push(p,entry)
            self.shell(f'chmod u+x {self.remote}/{entry}')
        for tag in tags:
            lib=ARMS[tag][1]
            if lib:
                self.shell(f'mkdir {self.remote}/{tag}')
                name=tag+'/libmtk_llm.so'
                path=(candidate_bins if tag in SHORT else bins)/(lib+'.so')
                self.meta['overlay'][name]=self.push(path,name)
            if tag in GRAPH_FLAGS:
                cfg=(FAST/'config.yaml').read_text()
                for f in FILES:
                    name=tag+'/'+f
                    h=self.push(candidates/tag/f,name)
                    check(h==self.meta['graphs'][tag]['files'][f],'编译与部署版本不符 '+name)
                    self.meta['overlay'][name]=h
                    check(cfg.count('./'+f)==1,'未知配置')
                    cfg=cfg.replace('./'+f,'./'+name)
                if tag in SHORT:
                    cfg=cfg.replace('cacheSize: 1024','cacheSize: 512').replace('maxTokenLength: 1024','maxTokenLength: 512')
                path=self.root/(tag+'.yaml')
                path.write_text(cfg)
                self.meta['overlay'][path.name]=self.push(path,path.name)

    def infer(self,tag,label,options,timeout=180,code=0):
        entry,lib,profile=ARMS[tag]
        libpath=('$PWD/'+tag+':' if lib else '')+'$PWD'
        env='LFM_PROFILE=1 ' if profile else ''
        cfg=tag+'.yaml' if tag in GRAPH_FLAGS else 'config.yaml'
        cmd=f'cd {self.remote} && LD_LIBRARY_PATH={libpath} {env}taskset f0 ./{entry} {cfg} {options} 2>&1'
        t=time.monotonic()
        raw=self.shell(cmd,log=label+'.log',timeout=timeout,code=code)
        self.wall[label]=(time.monotonic()-t)*1000
        dump(self.root/'wall.json',self.wall)
        if code==0:
            check('PowerHAL Enable' in raw and 'PowerHAL Free' in raw and
                  not any(s in raw for s in ('NeuroPilot API error','ERROR ','FATAL')),label+' 推理失败')
        return raw


def sample(root,wall,tag,label):
    path=root/(label+'.log')
    row=parse(path,wall[label],stream=emits_first(tag))
    actual,expected=get_ids(path),get_ids(REF/'single128-01-B.log')
    if actual!=expected:
        if len(actual)==len(expected)==1:
            first=next(((i,x,y) for i,(x,y) in enumerate(zip(expected[0],actual[0]),1) if x!=y),
                       (min(len(expected[0]),len(actual[0]))+1,None,None))
            raise ValueError(f'{label} 输出 ID 分叉 {first}，基线长度 {len(expected[0])}，候选 {len(actual[0])}')
        raise ValueError(label+' 生成序列缺失或多出')

    row.update(variant=tag)
    detail(path.read_text(errors='replace'),'gprof' if ARMS[tag][2] else 'group',row)
    return row


def write_rows(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def timing(root,tags,rounds,board=None):
    wall=board.wall if board else json.loads((root/'wall.json').read_text())
    rows=[]
    for i in range(rounds+1):
        for tag in (tags if i==0 or i%2 else tags[::-1]):
            label=('warm' if i==0 else 'single')+f'-{i:02}-{tag}'
            if board:
                board.infer(tag,label,'-i story128.ids --read-tokens -m 128')
            row=sample(root,wall,tag,label)
            rows.append(row)
            if board:
                print(label,round(row['prefill_tps'],2),row['decode_tps'],row['first_output_ms'],
                      round(row['switch_ms'],3),flush=True)
    for tag in tags:
        if board:
            board.infer(tag,'cases-'+tag,'-i cases.txt --one-prompt-per-line --read-tokens -m 31')
        check(get_ids(root/f'cases-{tag}.log')==get_ids(REF/'cases-B.log'),tag+' 短题不一致')
    if board:
        write_rows(root/'samples.csv',rows)
    stats={t:aggregate([r for r in rows if r['variant']==t],rounds) for t in tags}
    return dict(rounds=rounds,warmups=1,cases=5,token_ids_per_request=129,prompt_tokens=rounds*128,
                stats=stats,order=[r['run'] for r in rows if not r['warm']])


def edges(root,tags,rounds,board=None):
    from report_fast import OUT, RUNS
    reference=OUT/'runs'/RUNS['edges']
    totals={}
    for name,depth in [('edges-31',31),('edges-1',1),('full',31)]:
        prompts=reference/(name+'.txt')
        expected=get_ids(reference/(name+'-group.log'))
        lengths=[len(s.split()) for s in prompts.read_text().splitlines()]
        if board:
            board.push(prompts,prompts.name)
        for tag in tags:
            label=name+'-'+tag
            if board:
                board.infer(tag,label,f'-i {prompts.name} --one-prompt-per-line --read-tokens -m {depth}')
            log=(root/(label+'.log')).read_text(errors='replace')
            check(list(map(int,re.findall(r'Num prompt tokens: (\d+)',log)))==lengths,label+' 输入长度不对')
            actual=ids(log)
            check(actual==expected and len(actual)==len(lengths),label+' 边界 ID 差异')
            check([len(x)-1 for x in actual]==list(map(int,re.findall(r'LFM_DECODE steps=(\d+)',log))),
                  label+' 生成 ID 与 Decode 步数不一致')
            if name=='full':
                check(lengths==[993,1023,1024] and [len(x) for x in actual]==[32,2,1]
                      and 'nan' not in log.split('[Latency]')[-1].lower(),'满窗异常')
        totals[name]=dict(inputs=len(lengths),ids=sum(map(len,expected)),prompt_sha256=digest(prompts))
    check(sum(v['inputs'] for v in totals.values())==39 and
          sum(v['ids'] for v in totals.values())==1037,'边界夹具不完整')
    return dict(reference=reference.name,arms=tags,cases=totals)


def sustained(root,tags,rounds,board=None):
    ref=get_ids(REF/'single128-01-B.log')
    wall=board.wall if board else json.loads((root/'wall.json').read_text())
    prompts=root/'sequence.ids'
    if board:
        prompts.write_text((STORY.read_text().strip()+'\n')*rounds)
        board.push(prompts,prompts.name)
    check(prompts.read_text()==(STORY.read_text().strip()+'\n')*rounds,'连续输入有变动')
    stats={}
    rows=[]
    for tag in tags:
        label='continuous-'+tag
        if board:
            board.infer(tag,'warm-'+tag,'-i story128.ids --read-tokens -m 128')
            board.infer(tag,label,'-i sequence.ids --one-prompt-per-line --read-tokens -m 128',timeout=300)
        check(get_ids(root/('warm-'+tag+'.log'))==ref,'预热生成 ID 不一致')
        raw=(root/(label+'.log')).read_text(errors='replace')
        check(ids(raw)==ref*rounds,'连续请求逐 ID 不对齐 '+tag)
        parts=re.split(r'=+ Processing the \d+-th input\. =+',raw.split('[Average Performance')[0])[1:]
        check(len(parts)==rounds,'请求数错误')
        def unique(pattern,part):
            match=re.findall(pattern,part)
            check(len(match)==1,label+' 字段缺失或重复 '+pattern)
            return float(match[0])
        requests=[]
        stream=emits_first(tag)
        for i,part in enumerate(parts):
            check(unique(r'Num prompt tokens: (\d+)',part)==128,'请求长度错误')
            elapsed=unique(r'LFM_DECODE steps=128 total_ms=([\d.]+)',part)
            rate=unique(r'Generative Mode:\s+([\d.]+)',part)
            pf=unique(r'Done analyzing prompt in ([\d.]+)s',part)*1000
            first=unique(r'LFM_FIRST id_us=\d+ print_us=(\d+)',part)/1000
            swaps=[float(s)*1000 for s in re.findall(r'Done model hot swapping\. \(Time taken: ([\d.]+)s',part)]
            if stream:
                go=unique(r'LFM_SWITCH target=1 total_ms=([\d.]+)',part)
                check(len(swaps)==int(i+1<rounds),'回切次数异常')
                back=swaps[0] if swaps else None
            else:
                go,back=swaps
            check(abs(128000/rate-elapsed)<.01 and min(elapsed,pf,first,go)>0,'CLI 计时异常')
            requests.append(dict(tag=tag,request=i+1,prefill_ms=pf,decode_ms=elapsed,first_output_ms=first,
                                 switch_ms=go,back_ms=back))
        rows.extend(requests)
        grants=re.findall(r'LFM_HAL handle=(\d+) ms=30000',raw)
        releases=re.findall(r'LFM_RELEASE handle=(\d+) ok=(\d)',raw)
        windows=list(map(int,re.findall(r'LFM_WINDOW renew=1 elapsed_ms=(\d+)',raw)))
        check(len(grants)==len(windows)==raw.count('PowerHAL Enable')==raw.count('PowerHAL Free') and
              grants==[h for h,_ in releases] and len(grants)>=2 and
              all(25000<=b-a<30000 for a,b in zip(windows,windows[1:])),'窗口记录异常')
        def tps(rs,field):
            return len(rs)*128000/sum(r[field] for r in rs)
        stats[tag]=dict(requests=rounds,steps=rounds*128,wall_ms=wall[label],
                        prefill_tps=tps(requests,'prefill_ms'),decode_tps=tps(requests,'decode_ms'),
                        groups_12=[tps(requests[i:i+12],'decode_ms') for i in range(0,rounds,12)],
                        switch_ms=statistics.mean(r['switch_ms'] for r in requests),
                        back_ms=statistics.mean(r['back_ms'] for r in requests if r['back_ms'] is not None),
                        first_output_ms=statistics.mean(r['first_output_ms'] for r in requests),
                        power_windows_ms=windows,release_callbacks=[int(x) for _,x in releases])
    if board:
        write_rows(root/'samples.csv',rows)
    return dict(stats=stats,aligned=True)


def short_edges(root,tags,rounds,board=None):
    check(tags[0]=='shadow' and all(t in SHORT for t in tags[1:]) and len(tags)>1,'需 1024c 对照')
    story=STORY.read_text().split()*5
    cases={}
    for name,lengths,depth in [
        ('short-many',[1,2,3,7,31,63,64,65,125,126,127,128,129,130,191,255,256,257,383,384,385,480],31),
        ('near-limit',[481,500,509,510,511],1),
        ('at-limit',[481,511,512],31),('over-limit',[513],1)]:
        prompts=root/(name+'.ids')
        expected=''.join(' '.join(story[:k])+'\n' for k in lengths)
        if board:
            prompts.write_text(expected)
            board.push(prompts,prompts.name)
        check(prompts.read_text()==expected,'输入夹具变化 '+name)
        gold=None
        for tag in tags:
            label=name+'-'+tag
            if tag=='shadow' and name=='over-limit':
                continue
            if board:
                board.infer(tag,label,f'-i {prompts.name} --one-prompt-per-line --read-tokens -m {depth}',
                            code=2 if name=='over-limit' else 0)
            raw=(root/(label+'.log')).read_text(errors='replace')
            if name=='over-limit':
                check('expected 1..512 input tokens' in raw and not ids(raw),'超长输入未拒绝')
                cases[name]=dict(inputs=lengths,rejected=True)
                continue
            check(list(map(int,re.findall(r'Num prompt tokens: (\d+)',raw)))==lengths,'输入长度不同 '+label)
            actual=ids(raw)
            steps=list(map(int,re.findall(r'LFM_DECODE steps=(\d+)',raw)))
            check(len(actual)==len(lengths)==len(steps) and [len(x)-1 for x in actual]==steps,
                  '缺少边界结果 '+label)
            if tag=='shadow':
                gold=actual
            else:
                expected_ids=[x[:limit+1] for x,limit in zip(gold,[min(depth,512-n) for n in lengths])]
                check(actual==expected_ids,'短上下文逐 ID 差异 '+label)
                if name=='at-limit':
                    check(list(map(len,actual))==[32,2,1],'512c 满窗长度异常')
                cases[name]=dict(inputs=lengths,compared=sum(map(len,actual)),rejected=False)
    return dict(arms=tags,cases=cases,aligned=True)


MODES={'timing':timing,'edges':edges,'edges512':short_edges,'sustained':sustained}


def replay(run):
    root,_=locations(MODEL,run)
    meta=json.loads((root/'manifest.json').read_text())
    check(meta['state']=='passed' and meta['kind'].startswith('board-'),'实验尚未有效验收')
    verify_archive(root,meta)
    mode=meta['kind'].removeprefix('board-')
    result=MODES[mode](root,meta['arms'],meta['rounds'])
    check(result==json.loads((root/'summary.json').read_text()),'离线复算与归档不符')
    print('PASS',run,mode,meta['arms'])
    return result


def main(a):
    runroot, _=locations(MODEL,a.build)
    build=json.loads((runroot/'manifest.json').read_text())
    check(build['kind']=='cli-build' and build['state']=='passed','构建未完成')
    verify_archive(runroot,build)
    check(len(set(a.arms))==len(a.arms) and 0<a.rounds<=100,'重复方案或非法轮次')
    if a.mode!='timing':
        check(not any(ARMS[t][2] for t in a.arms),'诊断计数仅用于单请求')
    if a.mode=='sustained':
        check(a.rounds>=48 and a.rounds%12==0,'持续测试至少 48 次，分段为 12 次')
    measure=MODES[a.mode]
    with Experiment(MODEL,'board-'+a.mode,['fast']) as job:
        package=inventory(MODEL,'fast')
        check(package==build['packages'][0],'构建和实测版本不匹配')
        verify(MODEL,'fast')
        job.data.update(packages=[package],build_run=a.build,build_sha256=digest(runroot/'manifest.json'),
                        command=[sys.executable,*sys.argv],
                        arms=a.arms,rounds=a.rounds,input_sha256=digest(STORY),reference=REF.name)
        names=[k for k in a.arms if k in GRAPH_FLAGS]
        candidates=candidate_bins=None
        if names:
            check(a.graphs,'缺少图构建编号 --graphs')
            archive,candidates=locations(MODEL,a.graphs)
            manifest=json.loads((archive/'manifest.json').read_text())
            verify_archive(archive,manifest)
            context=any(k in SHORT for k in names)
            check(manifest['kind']==('context512' if context else 'np8-tune') and
                  manifest['state']=='passed','编译批次未通过')
            if context:
                candidate_bins=archive/'bin'
            evidence=json.loads((archive/'candidates.json').read_text())
            check(all(evidence[n]['accepted'] and evidence[n]['flags']==GRAPH_FLAGS[n] for n in names),
                  '存在未通过的图或参数变化')
            job.data.update(graph_run=a.graphs,graphs={n:evidence[n] for n in names})
        job.acquire_board()
        with (work_lock(candidates) if candidates else nullcontext()), Board(job,a.serial) as board:
            job.save()
            board.install(runroot/'bin',a.arms,candidates,candidate_bins)
            job.save()
            result=measure(job.out,a.arms,a.rounds,board)
        dump(job.out/'summary.json',result)
        check(measure(job.out,a.arms,a.rounds)==result,'原始日志与实测结果不一致')
        print('PASS',job.run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    if len(sys.argv)==3 and sys.argv[1]=='--replay':
        replay(sys.argv[2])
        raise SystemExit
    p.add_argument('build')
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--mode',choices=MODES,default='timing')
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--graphs')
    main(p.parse_args())
