"""Titan 1 实测。复用原版 main，短测、连续运行和输出诊断分别启动进程。"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from run import CASES, E, ROOT, TEXT, Titan, Tokenizer, check, digest, encode


def environment(d):
    cmd = ("getprop ro.product.model; getprop ro.soc.model; getprop ro.board.platform; "
           "getprop ro.build.version.sdk; cat /proc/uptime; "
           "dumpsys battery | grep -E '^  (temperature|level|USB powered):'; "
           "grep MemAvailable /proc/meminfo; df -k /data/local/tmp | tail -1")
    raw = d.adb('shell', cmd)
    lines = raw.splitlines()
    check(lines[:3]==['Titan 1','MT8792','mt6897'], '指定设备型号不符')
    return dict(time=datetime.now().astimezone().isoformat(), model=lines[0], soc=lines[1],
                platform=lines[2], api=int(lines[3]), uptime_s=float(lines[4].split()[0]),
                battery=int(re.search(r'level: (\d+)',raw)[1]),
                battery_c=int(re.search(r'temperature: (\d+)',raw)[1])/10,
                available_kib=int(re.search(r'MemAvailable:\s+(\d+)',raw)[1]),
                free_kib=int(lines[-1].split()[3]))


def run(args):
    on = args.precision!='off'
    f = E/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    f.mkdir(parents=True)
    print('真机目录',f,flush=True)
    d = Titan(args.serial,f)
    meta = dict(precision=args.precision, profile=args.profile if on else 0, rounds=args.rounds,
                sustained=args.sustained, base_run=args.base_run, remote=d.remote, start=environment(d),
                tests=[], complete=False)
    def record():
        (f/'board.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    record()
    d.deploy('on' if on else 'off', args.profile, args.precision, args.base_run)
    meta['package_sha256']=digest(f/'package.sha256')
    meta['deployed']=environment(d)
    record()
    tok=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
    dog=CASES/'dog.rgb'
    portrait=CASES/'portrait.rgb'
    text=CASES/'text128.ids'
    image=CASES/'image128.ids'
    def test(label,prompts,images=(),steps=32,warm=0,dump=False):
        rows=d.run(label,'on' if images else 'off',args.profile,steps,prompts,images,warm,tok,args.precision,dump)
        meta['tests'].append(dict(name=label, steps=steps, warmups=warm, samples=len(rows)-warm,
                                  diagnostic=dump, sha256=digest(f/(label+'.log')),end=environment(d)))
        record()
        return rows

    def repeated(label,count,steps=32):
        rows=test(label,[image if on else text]*count,[dog]*count if on else [],steps,warm=1)
        check(all(r['decode']==steps and r['generated']==rows[0]['generated'] for r in rows),
              label+' 未走满或重复输出不一致')
        return rows

    if on:
        check(encode(tok,TEXT,True)==list(map(int,image.read_text().split())), '图文输入模板发生变化')
        check((CASES/'class_dog.ids').read_bytes()==(CASES/'class_portrait.ids').read_bytes(),'分类提示不一致')
        rows=test('classify',[CASES/'class_dog.ids']*3,[dog,portrait,dog],steps=4)
        meta['answers']=[r['output'].strip().lower() for r in rows]
        meta['reset_match']=rows[0]['generated']==rows[2]['generated']
        record()
        check(meta['answers']==['dog','person','dog'] and meta['reset_match'],'图像对照或重置失败')
    for cycle in range(1,args.rounds+1):
        sample=repeated(f'short{cycle}',4)
        if not on:
            check(sample[0]['generated'][:9]==[57590,369,264,3177,314,54207,41052,37771,11],
                  '与 128+8 tuned19 板端基线不一致')
    if args.extended:
        if on:
            test('describe',[image]*3,[dog,portrait,dog],steps=20)
            p=f/'without_image.ids'
            p.write_text(' '.join(map(str,encode(tok,TEXT,False))))
            test('same_text',[p]*4,steps=32,warm=1)
            ids=image.read_text().split()
            edges=[]
            for n in (129,151,196,197,897,1023):
                p=f/f'input{n}.ids'
                p.write_text(' '.join(ids[:70]+['5020']*(n-128)+ids[70:]))
                edges.append(p)
            test('edges',edges,[dog]*len(edges),steps=1)
            long_prompt=CASES/'boundary1016.ids'
        else:
            ids=text.read_text().split()
            edges=[]
            for n in (1,2,3,127,129,130,256,896,897,1023,1016):
                row=ids[:n] if n<4 else ids[:54]+[ids[54]]*(n-128)+ids[54:] if n>=128 else ids[:54]+ids[55:]
                check(len(row)==n,'边界模板异常')
                p=f/f'input{n}.ids'
                p.write_text(' '.join(row))
                edges.append(p)
            test('edges',edges[:-1],steps=1)
            long_prompt=edges[-1]
        rows=test('context',[long_prompt]*4,[dog]*4 if on else [],steps=8,warm=1)
        check(all(r['cache']==1024 and r['logical']==(968 if on else 1024) for r in rows),'上下文未走满')
    if args.diagnostics:
        if on:
            for name,picture in [('class_dog',dog),('class_portrait',portrait),('image128',dog)]:
                test('audit_'+name,[CASES/(name+'.ids')],[picture],8 if name=='image128' else 1,dump=True)
        else:
            test('audit_text128',[text],steps=8,dump=True)
    if args.sustained:
        repeated('continuous',args.sustained)
    meta['complete']=True
    meta['end']=environment(d)
    record()
    print('PASS',f.name,meta.get('answers',[]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--base-run')
    p.add_argument('--precision',choices=['off','w4','w8','mix','cal4'],default='w4')
    p.add_argument('--profile',type=int,choices=[1,4,14],default=1)
    p.add_argument('--rounds',type=int,default=1,help='各进程一轮预热、三轮正式')
    p.add_argument('--sustained',type=int,default=0,help='单进程总轮数，含首轮，另存加权和末六轮')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--diagnostics',action='store_true')
    opt=p.parse_args()
    check(opt.rounds>=1 and (opt.sustained==0 or opt.sustained>=7),'轮数异常')
    run(opt)
