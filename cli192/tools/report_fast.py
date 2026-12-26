"""从交付包、NP8 编译证据和 Titan 1 原始日志复核 LFM2.5 快速版。无需板卡。"""
import argparse
import csv
import json
from pathlib import Path
import re

from bench_fast import OUT, REF, REFERENCE, get_ids
from lfm_metrics import detail, aggregate
from build_np8_fast import ports
from report_shared import parse, series, ids
from test_release import responses
from shared_np8 import CLI, SUMS, STORY, check, digest, dump


LOCK = CLI/'evidence/fast816.json'
RUNS = json.loads(LOCK.read_text())['runs']


def read(path):
    return json.loads(path.read_text())


def text(path):
    return path.read_text(errors='replace')


def verify_package(root):
    host=root/'host'
    pkg=root/'device'
    compile_info=read(host/'build.json')
    check(compile_info['package_sha256']==digest(pkg/SUMS),'交付清单与编译记录不符')
    if root.resolve()==OUT.resolve():
        check(compile_info['package_sha256']==read(LOCK)['package_sha256'],'快速包与分支清单不符')
    baseline=read(CLI.parent/'experiments/evidence/converter816.json')
    check(compile_info['base']==read(CLI/'evidence/shared816.json')['manifest'] and
          all(compile_info[k]==baseline[k] for k in ('sdk','converter','cli','np8','ncc')),
          '基础包或工具链与登记不符')
    sums={n:h for h,n in (r.split() for r in text(pkg/SUMS).splitlines())}
    check(len(sums)==22 and all(Path(n).name==n and digest(pkg/n)==h for n,h in sums.items()),'设备包校验失败')
    check(sums['config.yaml']==digest(CLI/'config.fast.yaml') and sums['story128.ids']==digest(STORY),'配置错误')
    check('8192' in text(host/'logs/probe-single.compile'),'原始单算子错误缺失')
    check('samples=512 ties=284 mismatches=0 neon_mismatches=0' in text(root/'logs/formal-pick.log')
          and 'CLEAN' in text(root/'logs/formal-pick.log'),'未通过选择测试')
    graph=compile_info['graphs']['group']
    check(graph['decode']['w4_sha256']==graph['prefill']['w4_sha256'] and
          graph['decode']['cache_sha256']==graph['prefill']['cache_sha256'],'两图参数不匹配')
    for key,t in (('decode',1),('prefill',128)):
        log=text(host/'group'/(key+'.compile'))
        meta=graph[key]
        check(log.count('has 1 Execution Step(s)')==log.count('Target: MDLA_5_0')==1 and
              log.count('ArgMaxLayer')==2 and meta['w4']==83 and meta['tokens']==t,'编译目标错误')
        info=ports(text(host/'group'/(key+'.ports')),(pkg/'shared.bin').stat().st_size,t)
        check(info==meta['ports'] and meta['input_sha256']==baseline['graphs'][key+'.dla']['tflite_sha256'],
              '端口或静态图来源不符')
    return compile_info, sums


def verify_fast(root, runs, save=False):
    pkg=root/'device'
    compile_info,sums=verify_package(root)
    graph=compile_info['graphs']['group']
    check(set(runs) == set(RUNS) and len(set(runs.values())) == len(RUNS) and
          all(re.fullmatch(r'\d{8}_\d{6}_\d{6}', v) for v in runs.values()), '实验编号映射无效')
    check(digest(REF/'summary.json')==REFERENCE['summary_sha256'], '参考组摘要变化')
    paths={k:root/'runs'/v for k,v in runs.items()}
    for key,folder in paths.items():
        check('Filesystem' in text(folder/'cleanup.log'),'无临时目录回收证据 '+key)
        if key not in ('timing','edges','series','profile'):
            continue
        meta=read(folder/'meta.json')
        check(meta['complete'] and meta['cpu']=='f0' and meta['input_sha256']==digest(STORY)
              and meta['manifests']['B']==compile_info['base'] and meta['converter']=='8.16.0' and meta['reference']==REF.name,
              '归档配置不符 '+key)
        tag='group' if key!='profile' else 'gprof'
        for k,h in meta['overlay'][tag].items():
            if k=='config.yaml':
                cfg=folder/(tag+'.yaml')
                check(digest(cfg)==h and text(cfg).replace('./'+tag+'/','./')==text(pkg/k),'板测配置不同')
            elif key!='profile' or k!='libmtk_llm.so':
                check(sums['main' if k=='main_lfm192' else k]==h,'测试与交付包有差异 '+k)
    ref=get_ids(REF/'single128-01-B.log')
    cases=get_ids(REF/'cases-B.log')
    check(len(ref)==1 and len(ref[0])==129 and len(cases)==5,'参考组不完整')
    def timing(key,tags,rounds):
        folder=paths[key]
        wall=read(folder/'wall.json')
        result=read(folder/'summary.json')
        check(result['rounds']==rounds and result['cases']==5 and result['aligned'],'试验不完整')
        check(result['run']==folder.name and set(result['stats'])==set(tags), '批次或方案不符 '+key)
        measured={}
        for tag in tags:
            check(get_ids(folder/f'cases-{tag}.log')==cases,'短题未对齐 '+tag)
            rows=[]
            for i in range(rounds+1):
                name=('single' if i else 'warm')+f'-{i:02}-{tag}'
                path=folder/(name+'.log')
                row=parse(path,wall[name])
                check(get_ids(path)==ref,'长文未对齐 '+name)
                legacy=key=='diagnostic' and runs[key]==RUNS['diagnostic']
                rows.append(detail(text(path),tag,row,legacy=legacy))
            measured[tag]=aggregate(rows,rounds)
            check(measured[tag]==result['stats'][tag], f'{folder.name} {tag} 逐轮计时与原摘要不符')
        return measured
    rows=timing('timing',['base','release','raw','group'],10)
    diag=timing('profile',['opt','gprof'],5)
    old=timing('diagnostic',['base','debug','opt','audit','neon'],3)
    duration=series(paths['series'],save=False)
    check(duration==read(paths['series']/'summary.json') and duration['steps']==6144 and
          duration['powerhal_enable']==duration['powerhal_free']==2,'持续测试复算异常')
    log=text(paths['series']/'series.log')
    check(ids(log)==ref*48,'连续请求不匹配')
    dts=list(map(float,re.findall(r'LFM_DECODE steps=128 total_ms=([\d.]+)',log)))
    check(len(dts)==48 and abs(6144000/sum(dts)-duration['decode_tps'])<.001,'持续时钟不符')
    edges=paths['edges']
    count=total=0
    for n in (31,1):
        a,b=[get_ids(edges/f'edges-{n}-{tag}.log') for tag in ('base','group')]
        check(a==b and all(a),'边界输出不同')
        count+=len(a)
        total+=sum(map(len,a))
    check(count==36 and total==1002 and [len(x) for x in get_ids(edges/'full-group.log')]==[32,2,1],
          '长度边界异常')
    release=paths['release']
    direct=read(release/'summary.json')
    check(direct['release_sha256']==digest(pkg/SUMS) and direct['rejected_1025'] and
          'expected 1..1024 input tokens' in text(release/'fast-invalid.log'),'独立交付包验证不符')
    for tag in ('ref','fast'):
        raw=text(release/(tag+'-long.log'))
        rates=re.findall(r'Generative Mode:\s+([\d.]+) tok/s',raw.split('[Average Performance')[0])
        check(len(rates)==1 and direct[tag]==dict(steps=895,decode_tps=float(rates[0])),
              '长测步数或吞吐与日志不符 '+tag)
    check(get_ids(release/'ref-long.log')==get_ids(release/'fast-long.log') and
          len(get_ids(release/'fast-long.log')[0])==896,'895 步未对齐')
    for k,n in [('text',5),('chat',1)]:
        pairs=[]
        for tag in ('ref','fast'):
            pairs.append(responses(text(release/f'{tag}-{k}.log')))
        check(pairs[0]==pairs[1] and len(pairs[0])==n,'对话文本未对齐')
    perf=rows['group']
    result=dict(model='LFM2.5-230M',sdk='3.4.2',cli='1.9.2 extended main + uSDK',converter='8.16.0',
                np8=compile_info['np8'],ncc='8.2.31',board='Titan 1 MT8792 mt6897',cpu='f0',
                precision='W4A16',cache=1024,shape='128t/1t',runs=runs,
                package_sha256=digest(pkg/SUMS),package_bytes=sum(p.stat().st_size for p in pkg.iterdir()),
                compile={k:graph[k]['compile_seconds'] for k in graph},
                convention='one warmup, ten measurements per arm in alternating forward/reverse order, 128 prompt + 128 decode. Decode excludes model load and swap. CLI rate used for controls, checked with clock for group.',
                scores={'old_prefill':16777216,'old_decode':131072,'new':108},
                cache_bytes={'old':28*1024**2,'new':graph['decode']['ports']['cache_input_bytes']},
                checks=dict(cases=5,text=5,chat=1,edge_cases=count,edge_ids=total,matched_long_ids=896,
                            synthetic=512,tied=284,rejected_1025=True,exact_full_window=True),
                stats=rows,profile=diag,diagnostic=old,series=duration,release=direct,
                calls=dict(prefill_calls=1,decode_per_step=1,offset_inputs_before=28,offset_inputs_after=12),
                step_ms=perf['decode_total_ms']/128,
                decode_gain_pct=100*(perf['decode_tps']/rows['base']['decode_tps']-1),
                prefill_gain_pct=100*(perf['prefill_tps']/rows['base']['prefill_tps']-1),
                pick_gain_pct=100*(perf['decode_tps']/rows['raw']['decode_tps']-1),
                summary_sha256={k:digest(p/'summary.json') for k,p in paths.items()})
    if save:
        check(root.resolve()!=OUT.resolve(),'正式归档只读，生成新摘要请指定 --root')
        dump(root/'summary.json',result)
        with (root/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['variant',*perf])
            w.writeheader()
            for k,row in rows.items():
                w.writerow(dict(variant=k,**row))
    else:
        check(result==read(root/'summary.json'),'摘要已变化，需重新判断')
        if root.resolve()==OUT.resolve():
            # 课程精简证据脱敏了设备标识，并将首尾两段另存为索引字段。
            public = dict(result,release={k:v for k,v in direct.items() if k not in ('serial','remote')},
                          series=dict(duration,first_12=duration['groups_12'][0],last_12=duration['groups_12'][-1]))
            check(public==read(LOCK),'与分支已登记快速版不符')
    print('PASS',result['package_sha256'],round(result['decode_gain_pct'],3),round(result['prefill_gain_pct'],3))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=OUT)
    parser.add_argument('--runs',type=Path,help='另一批试验的编号映射 JSON')
    parser.add_argument('--save',action='store_true',help='生成该批次的 JSON、CSV 摘要')
    args=parser.parse_args()
    runs=args.runs or (args.root/'runs.json' if args.root.resolve()!=OUT.resolve() else None)
    verify_fast(args.root,read(runs) if runs else RUNS,args.save)
