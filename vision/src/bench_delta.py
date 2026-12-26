"""CLI 1.9.2 单锁对照和 1t 递归图上板。正式包只读，每次部署均核验文件。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics

from bench_device import environment
from metrics import check, fields, parse
from run import CASES, ROOT, Titan, Tokenizer, digest, prepare, verify_816

P = ROOT/'outputs/PowerDelta192'
A = P/'artifacts'
CALLS = [19,18,6,3,2,1]


def inspect(raw, label, mode, profile, warmup, calls, duration, renew, io, prefill=19):
    rows = parse(raw,label,mode,profile,warmup,calls,prefill)
    if duration:
        locks = re.findall(r'Q35_HAL enabled=(\d+) handle=(-?\d+) ms=(\d+)',raw)
        releases = re.findall(r'Q35_RELEASE handle=(-?\d+) result=(\d+)',raw)
        windows = [fields(s) for s in re.findall(r'Q35_POWER ([^\n]+)',raw)]
        requests = [fields(s) for s in re.findall(r'Q35_REQUEST ([^\n]+)',raw)]
        check(len(locks)==len(windows)==len(releases)>0 and len(requests)==len(rows),'性能锁记录不完整')
        check(renew or len(locks)==1,'不应重复申请')
        for j,((enabled,h,ms),w,(released,status)) in enumerate(zip(locks,windows,releases),1):
            check(enabled=='1' and int(h)>0 and int(ms)==duration and h==released and status=='1',
                  f'性能锁未成功申请或释放 {h}/{released}/{status}')
            check(w['seq']==j and w['request_ms']==duration and w['renew_ms']==renew,'性能锁参数错误')
        check(all(a['elapsed_ms']<=b['elapsed_ms'] for a,b in zip(requests,requests[1:])),'单调时钟错误')
        for row,t in zip(rows,requests):
            check(1<=t['seq']<=len(windows),'窗口序号错误')
            begin=windows[int(t['seq'])-1]['elapsed_ms']
            check(abs(t['age_ms']-t['elapsed_ms']+begin)<=1,'窗口年龄错误')
            row.update(power_ms=duration,renew_ms=renew,elapsed_ms=t['elapsed_ms'],age_ms=t['age_ms'],
                       window=t['seq'],window_count=len(windows),lock_cost_us=sum(w['cost_us'] for w in windows))
    else:
        check('Q35_POWER ' not in raw,'原版 main 标识不符')
    if calls!=19:
        records = re.findall(r'Q35_RECURRENT ([^\n]+)',raw)
        decoded = [r for r in rows if r['decode']>0]
        check(len(records)==len(decoded),'递归统计不完整')
        layers = 1 if calls==18 else 18
        for row,line in zip(decoded,records):
            d = fields(line)
            feedback = layers*(row['decode']-1)
            check(d['layers']==layers and d['cpu_layers']==18-layers and d['steps']==row['decode'] and
                  d['groups']==(1 if calls==18 else calls) and f'state_io={io} ' in line and
                  d['copied_bytes']==(feedback*524288 if io=='copy' else 0) and
                  d['rebind_pairs']==(feedback if io=='swap' else 0),'递归传输错误')
            row.update(state_io=io,**d)
    return rows


class Experiment(Titan):
    def __init__(self,serial,folder,calls,io,kernel):
        super().__init__(serial,folder)
        self.calls,self.io,self.kernel = calls,io,kernel
        self.duration,self.renew,self.delay = 120000,0,0
        self.readers=1
        self.prefill=19

    def base_manifest(self,base_run):
        recent=Path(os.getenv('Q35_BENCH_OUT',P))/'runs'/base_run/'package.sha256'
        if recent.is_file():
            return recent
        archived=ROOT/'outputs/PrefillRecheck192/runs'/base_run/'package.sha256'
        if archived.is_file():
            return archived
        old=P/'runs'/base_run/'package.sha256'
        return old if old.is_file() else super().base_manifest(base_run)

    def device_files(self,mode,profile,precision):
        # 管理入口默认使用已实测的 8.16 完整包。旧对照由原实验路径显式选择。
        if os.getenv('Q35_DEVICE_816'):
            check((self.prefill, self.calls, self.kernel, profile, precision) == (1, 1, 'tile', 1, 'cal4'),
                  '8.16 包仅覆盖单图 Prefill、单图 Decode 和可选单图 cal4')
            return verify_816(mode, self.folder)
        files,manifest = super().device_files(mode,profile,precision)
        check(files['libmtk_llm.so'][1]=='c50e78860ab05e0f57a1e782b47dc495ee632e09fa054d9bd3c357b2d793ef17',
              '19 图运行库指纹不符')
        if self.calls!=19:
            d = Path(os.getenv('Q35_DELTA_OUT', A/'recurrent'))/self.kernel/f'd{self.calls}'
            change = json.loads((d/'changes.json').read_text())
            check(change['kernel']==self.kernel and change['decode']==self.calls and change['prefill']==19,'图配置错误')
            for name in change['removed']:
                check(re.fullmatch(r'l\d+[cx]_1\.dla',name) and name in files,'仅允许替换 Decode 图')
                del files[name]
            for name,h in change['sha256'].items():
                check((name in ('libmtk_llm.so','graphs','qwen35.yaml') or re.fullmatch(r'l\d+r\d+_1\.dla',name))
                      and digest(d/name)==h,'递归增量校验失败 '+name)
                files[name]=(d/name,h)
        if self.prefill==1:
            check(self.calls==1 and self.kernel=='tile','单图 Prefill 需搭配 tile 单图 Decode')
            block=Path(os.environ['Q35_BLOCK_OUT'])
            meta=json.loads((block/'block.json').read_text())
            for name in list(files):
                if re.fullmatch(r'l\d+[cx]_128\.dla',name):
                    del files[name]
            check(set(meta)=={'libmtk_llm.so','l0p18_128.dla','graphs','qwen35.yaml'},'单图清单不符')
            check(meta['l0p18_128.dla']!='e3153950810c1e8837a048a389c1c83484b79027b6f6fc039f9baba86be33906',
                  '首版递归状态溢出，禁止执行')
            for name,h in meta.items():
                check(digest(block/name)==h,'128t 单图校验失败 '+name)
                files[name]=(block/name,h)
        files['main_power']=(A/'main_power',digest(A/'main_power'))
        check(sum(k.endswith('.dla') for k in files)==self.prefill+self.calls+int(mode=='on'),'物理图数错误')
        manifest.write_text(''.join(f'{h}  {name}\n' for name,(_,h) in files.items()))
        return files,manifest

    def command(self,env,ids,steps):
        program = './main'
        if self.duration:
            env+=f' Q35_POWERHAL_MS={self.duration} Q35_POWERHAL_RENEW_MS={self.renew}'
            program='./main_power'
        if self.calls!=19:
            env+=f' Q35_STATE_IO={self.io} Q35_COPY_THREADS={self.readers}'
        cmd=f'cd {self.remote} && '
        source=ids.name
        if self.delay:
            cmd+=f'(sleep {self.delay}; cat {ids.name}) | '
            source='/proc/self/fd/0'
        return cmd+f'{env} {program} qwen35.yaml -i {source} --one-prompt-per-line --read-tokens -m {steps} 2>&1'

    def parse_result(self,raw,label,mode,profile,warmup):
        rows=inspect(raw,label,mode,profile,warmup,self.calls,self.duration,self.renew,self.io,self.prefill)
        if self.calls!=19:
            for r in rows:
                if not r['decode']:
                    continue
                check(r.get('copy_threads',1)==self.readers,'读取线程数不一致')
                hist=self.kernel=='tile_history'
                check(r.get('history_graph',0)==int(hist) and r.get('history_bytes',0)==(int(hist)*18*36864*r['decode']),
                      '卷积历史端口或长度不一致')
        return rows


def snapshot(d):
    status=environment(d)
    line=d.adb('shell','dumpsys thermalservice | sed -n "/Current temperatures from HAL:/,+10p"')
    status['thermal']={name:[float(v),int(s)] for v,name,s in
                       re.findall(r'mValue=([\d.]+), mType=\d+, mName=(\w+), mStatus=(\d+)',line)}
    return status


def execute(a):
    # 显式提供旧增量目录时按归档回放，新的 1+1 使用 8.16。
    if a.prefill == 1 and not os.getenv('Q35_BLOCK_OUT'):
        root = ROOT/'outputs/Converter816/qwen3.5-dense'
        os.environ.setdefault('Q35_DEVICE_816', str(root/'device'))
        os.environ.setdefault('Q35_BENCH_OUT', str(root))
    f=Path(os.getenv('Q35_BENCH_OUT',P))/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    f.mkdir(parents=True)
    print('实验目录',f,flush=True)
    d=Experiment(a.serial,f,a.calls,a.io,a.kernel)
    d.prefill=a.prefill
    on=a.vision=='on'
    meta=dict(converter='8.16.0' if os.getenv('Q35_DEVICE_816') else 'historical',prefill=a.prefill,kernel=a.kernel if a.calls!=19 else 'cpu',calls=a.calls,io=a.io,vision=a.vision,
              base_run=a.base_run,remote=d.remote,tests=[],complete=False,start=snapshot(d))
    def write():
        (f/'board.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    write()
    tok=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
    if a.prompt is not None:
        meta['input']=prepare(tok,a.prompt,a.image,a.steps,f)
        if on:
            d.image_info[f/'image.rgb']=meta['input']
        write()
    d.deploy(a.vision,1,'cal4',a.base_run)
    d.adb('shell',f'cd {d.remote} && chmod u+x main_power && test -x main_power')
    meta['package_sha256']=digest(f/'package.sha256')
    write()
    dog=CASES/'dog.rgb'
    image=CASES/'image128.ids'
    text=CASES/'text128.ids'
    reference={}

    def test(label,prompts,images,steps=32,warm=1,dump=False):
        before=snapshot(d)
        mode='on' if images else 'off'
        rows=d.run(label,mode,1,steps,prompts,images,warm,tok,'cal4',dump)
        meta['tests'].append(dict(label=label,mode=mode,steps=steps,warmups=warm,dump=dump,
                                  duration=d.duration,renew=d.renew,delay=d.delay,io=d.io,copy_threads=d.readers,
                                  start=before,end=snapshot(d),sha256=digest(f/(label+'.log'))))
        write()
        return rows

    def batch(tag,count,visual):
        rows=test(tag,[image if visual else text]*count,[dog]*count if visual else [])
        key='image' if visual else 'text'
        expected=reference.setdefault(key,rows[0]['generated'])
        check(all(r['prompt']==128 and r['decode']==32 and r['generated']==expected for r in rows),
              '基准未走满或重复生成不一致')
        print(tag,'tail',min(6,count-1),statistics.median(r['decode_tps'] for r in rows[1:][-6:]),flush=True)

    configs=[(s,t) for s in a.settings for t in a.copy_threads]
    for j,(setting,d.readers) in enumerate(configs,1):
        d.duration,d.renew,d.delay=setting
        prefix=f'b{j}_{d.duration}_{d.renew}_{d.delay}'
        if d.readers!=1:
            prefix+=f'_r{d.readers}'
        if a.prompt is not None:
            test(prefix+'_prompt',[f/'prompt.ids'],[f/'image.rgb'] if on else [],a.steps,0)
            continue
        if a.smoke:
            audit=test(prefix+'_audit',[text],[],8,0,True)
            check(audit[0]['generated'][:8]==[57590,369,264,3177,314,54207,41052,37771],
                  '固定 128t 文本前 8 个 ID 未与板端基线对齐')
            if on:
                rows=test(prefix+'_class',[CASES/'class_dog.ids']*3,[dog,CASES/'portrait.rgb',dog],4,0)
                check([r['output'].strip().lower() for r in rows]==['dog','person','dog'] and
                      rows[0]['generated']==rows[2]['generated'],'视觉判别或缓存重置失败')
                test(prefix+'_image',[image],[dog],8,0,True)
        if a.compare:
            # 单独的 logits 诊断不计入吞吐。比较自由生成首次分叉之前的同一输入历史。
            test(prefix+'_free',[text],[],32,0,True)
            for visual in ([False,True] if on else [False]):
                source=(image if visual else text).read_text().split()
                prompts=[]
                lengths=([129,151,196,197,897,1023] if visual else
                         [1,2,3,63,127,128,129,131,255,256,896,897,1016,1023])
                for n in lengths:
                    # CLI 先喂余数块。151t 的第一块只有 23 个位置，图像会跨块。
                    split=70 if visual else 54
                    tokens=source[:n] if n<128 else source[:split]+[source[split]]*(n-128)+source[split:]
                    path=f/(prefix+('_v' if visual else '_t')+str(n)+'.ids')
                    path.write_text(' '.join(tokens))
                    prompts.append(path)
                tag=prefix+('_multi_image' if visual else '_multi_text')
                rows=test(tag,prompts*2,[dog]*(2*len(prompts)) if visual else [],1,0)
                check([r['prompt'] for r in rows]==lengths*2 and
                      [r['generated'] for r in rows[:len(prompts)]]==[r['generated'] for r in rows[len(prompts):]],
                      '缓存边界复放不一致')
        if a.boundary:
            if on:
                long_input=CASES/'boundary1016.ids'
            else:
                ids=text.read_text().split()
                long_input=f/(prefix+'_long.ids')
                long_input.write_text(' '.join(ids[:54]+[ids[54]]*888+ids[54:]))
            rows=test(prefix+'_edge',[long_input]*2,[dog]*2 if on else [],8,0)
            check(all(r['cache']==1024 and r['logical']==(968 if on else 1024) and
                      r['generated']==rows[0]['generated'] for r in rows),'1024c 边界或重置失败')
        if a.rounds:
            if a.also_text:
                batch(prefix+'_text',1+a.rounds,False)
            batch(prefix+'_run',1+a.rounds,on)
    meta['complete']=True
    write()
    print('PASS',f.name,flush=True)


def setting(text):
    values=tuple(map(int,text.split(',')))
    if len(values)!=3:
        raise argparse.ArgumentTypeError('填写 窗口毫秒,续期间隔毫秒,输入等待秒')
    ms,interval,delay=values
    if (ms!=0 and not 1000<=ms<=120000) or (interval!=0 and not 1000<=interval<ms) or not 0<=delay<=180:
        raise argparse.ArgumentTypeError('时间范围不正确')
    return values


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefill',type=int,choices=[1,19],help='默认 8.16 单图，19 选历史分段 Prefill')
    parser.add_argument('--calls',choices=CALLS,type=int,help='默认单图 Decode，19 选历史 CPU 递归')
    parser.add_argument('--kernel',choices=['bmm','tile','tile_history','paired'],default='tile')
    parser.add_argument('--io',choices=['copy','swap','link'])
    parser.add_argument('--copy-threads',type=int,nargs='+',choices=range(1,9),default=[1],
                        help='同步推理返回后，复用线程池读取三帧历史和四片 logits')
    parser.add_argument('--vision',choices=['on','off'],default='off')
    parser.add_argument('--settings',type=setting,nargs='+',help='默认 8.16 使用原版 main，性能窗口按需指定')
    parser.add_argument('--serial',default='YOUR_ADB_SERIAL')
    parser.add_argument('--base-run')
    parser.add_argument('--prompt',help='自选单轮输入。省略时执行固定的对照题')
    parser.add_argument('--image',type=Path,help='配合 --prompt --vision on，输入单张 JPG 或 PNG')
    parser.add_argument('--steps',type=int,default=32,help='自选输入的最大 Decode 步数')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--boundary',action='store_true')
    parser.add_argument('--compare',action='store_true',help='导出 33 个文本 logits，复测短块、跨图像块和缓存边界')
    parser.add_argument('--also-text',action='store_true',help='视觉测试前独立测量同包纯文本')

    parser.add_argument('--rounds',type=int,default=3,help='正式轮数，额外执行一轮预热')
    args=parser.parse_args(argv)
    # 默认与 8.16 实测包一致。显式选旧图时继续采用历史对照的参数。
    if args.prefill is None:
        args.prefill=1 if args.calls in (None,1) and args.kernel=='tile' else 19
    if args.calls is None:
        args.calls=1 if args.prefill==1 else 19
    check(args.prefill!=1 or (args.calls==1 and args.kernel=='tile'),'单图 Prefill 需搭配 tile 单图 Decode')
    current=args.prefill==1 and (os.getenv('Q35_DEVICE_816') or not os.getenv('Q35_BLOCK_OUT'))
    args.io=args.io or ('swap' if current else 'copy')
    args.settings=args.settings or ([(0,0,0)] if current else [(120000,0,0)])
    check(0<=args.rounds<=512 and (args.smoke or args.boundary or args.compare or args.rounds),'运行参数有误')
    check(not args.also_text or args.vision=='on','--also-text 需开启视觉')
    if args.prompt is not None:
        check(bool(args.image)==(args.vision=='on') and args.steps>=1,'图像输入、模式或生成长度错误')
        check(not (args.also_text or args.smoke or args.boundary or args.compare),'自选输入与固定回归单独运行')
    else:
        check(not args.image,'--image 需要自选 --prompt')
    check(args.calls!=19 or args.copy_threads==[1],'19 图基线没有额外的读取线程')
    return args


if __name__=='__main__':
    execute(arguments())
