"""LFM 2048c 验收登记表。L0 只读模型分支内的小文件，实际日志留给 L2/L3。"""
import argparse
import math
from pathlib import Path
import re

from archive import sha
from runs import ID, metadata, trace
from study import ROOT, encode, read, require

MODEL = 'lfm2.5'
BASE = ROOT/'branches'/MODEL
EVIDENCE = Path('experiments/evidence/calibration2048.json')
SOURCES = Path('experiments/evidence/ptq2048_sources.json')
# 沿用原始综合对照的顺序。成对分析中的“由错变对”取决于对照方向。
TAGS = {'wiki5-2048':'wiki5', 'mix32-2048':'mix32', 'mix256-2048':'mix256',
        'hessian2048':'mix32_hessian', 'long32-2048':'mix32_long'}
ROLES = {'build':'lfm-context', 'board':'lfm-board-context', 'teacher':'lfm-teacher',
         'long_board':'lfm-board-context', 'forced':'lfm-board-context',
         'retrieval':'lfm-board-context', 'natural':'lfm-natural', 'ptq':'lfm-ptq'}
VERSIONS = dict(sdk='3.4.2',converter='8.16.0',cli='1.9.2',np8='8.0.11 build20260211',ncc='8.2.31')


# 同批次 Hessian 对照以证据文件中的角色为准。相同设备包允许另测，禁止沿用旧组的分数。
PAIRS = EVIDENCE.parent/'ptq_suites'
PAIR_NAME = re.compile(r'hessian([1-9]\d*)-2048')
COMMON = dict(fp32_short='lfm-reference',fp32_64='lfm-reference',fp32_perf='lfm-fp32-timing',
              retrieval_fp32='lfm-long-probe',natural_fp32='lfm-natural',comparison='lfm-ptq-comparison',
              review='lfm-ptq-review',long_score='lfm-long-score',prior_labels='lfm-ptq-review',
              ranges='lfm-range-compare')


def suites(base=BASE):
    names=tuple(p.stem for p in sorted((base/PAIRS).glob('*.json')))
    require(all(PAIR_NAME.fullmatch(n) for n in names),'PTQ 对照索引文件名应为 hessianN-2048.json')
    return names


def evidence_file(tag):
    if tag in TAGS:
        return EVIDENCE
    match=PAIR_NAME.fullmatch(tag)
    require(match,'无效的 Hessian 对照名称 '+tag)
    return EVIDENCE.parent/f'ptq{match[1]}.json'


def roles_for(sizes):
    required=dict(COMMON)
    for n in sizes:
        for role,kind in ROLES.items():
            if role!='forced':
                required[('answer' if role=='long_board' else role)+n]=kind
        required['isolate'+n]='lfm-ptq-audit'
    return required


def parse_count(value,total):
    match=re.fullmatch(r'(0|[1-9]\d*)/'+str(total),str(value))
    require(match and int(match[1])<=total, f'计数 {value} 应在 0..{total} 且分母为 {total}')
    return int(match[1])


def pair_data(tag,base=BASE,index=None):
    """将小型对照证据转换成与五组历史实验相同的角色接口。L0 不需要访问归档。"""
    path=base/evidence_file(tag)
    doc=read(path)
    if index is None:
        index=read(base/PAIRS/(tag+'.json'))
    require(index['schema']==1 and index['variant']==tag and index['evidence_sha256']==sha(path),
            tag+' 登记名称、格式或证据指纹变化')
    size=PAIR_NAME.fullmatch(tag)[1]
    sizes=['32',size]
    runs=doc['实验']
    roles=roles_for(sizes)
    pins=index['runs']
    require(size!='32' and set(runs)==set(roles) and len(set(runs.values()))==len(runs)
            and set(pins)==set(runs.values()),tag+' 实验角色缺失、重复或多余')
    for role,kind in roles.items():
        rid=runs[role]
        pin=pins[rid]
        require(ID.fullmatch(rid) and pin['kind']==kind and valid_sha(pin['manifest_sha256']),
                tag+' 非法编号、阶段或清单指纹 '+role)
    controls=index['controls']
    require(controls['versions']==doc['环境']==VERSIONS and controls['files']['story128.ids']==doc['输入指纹']
            and all(valid_sha(doc[k]) for k in ('输入指纹','判读文件指纹','评估题指纹')),
            tag+' 工具版本或输入指纹不一致')
    require(doc['校准样本']['run']==runs['ptq'+size] and doc['校准样本']['n']==int(size)
            and 0<index['labels']<=600,tag+' 校准来源或标签数异常')
    selected={}
    results={}
    aliases={'control-32':'mix32_hessian',tag:f'mix{size}_hessian'}
    for label,n in zip(aliases,sizes):
        key=aliases[label]
        src={k:runs[('answer' if k=='long_board' else k)+n] for k in ROLES if k!='forced'}
        pair=index['groups'][key]
        cal=pair['calibration']
        require(cal['examples']==int(n) and 0<cal['max']<=1024 and cal['tokens']>=cal['max']
                and valid_sha(pair['device']) and valid_sha(pair['entry_sha256']),key+' 校准或设备指纹异常')
        if label==tag:
            require(all(cal[k]==doc['校准样本'][k] for k in ('max','tokens')),tag+' 校准规模不符')
        src.update(device=pair['device'],entry_sha256=pair['entry_sha256'],
                   logs_sha256=pins[src['board']]['manifest_sha256'])
        selected[label]=src
    require(set(index['groups'])==set(aliases.values()),'对照版本数不符')
    for n,key in zip(['',*sizes],['fp32',*aliases.values()]):
        item=doc['PTQ'+n if n else 'FP32']
        row={k:parse_count(item[k],total) for k,total in [('答对',200),('数学',40),('代码',24),('原文命中',4096)]}
        row['检索']=parse_count(item['长文查号'],24)
        require(item['正确率']==f"{row['答对']/2:.1f}%",key+' 正确率与题数不符')
        fields=['读入每秒','生成每秒','首词编号毫秒']
        if n:
            group=index['groups'][key]['calibration']
            row.update(解码相同=parse_count(item['解码一致'],2426),解码总数=2426,
                       首词相同=parse_count(item['首预测'],200),校准条数=int(n),
                       校准长度=group['tokens'],最长=group['max'],首段毫秒=item['首输出毫秒'])
            fields.append('首输出毫秒')
        require(all(math.isfinite(item[k]) and item[k]>0 for k in fields),key+' 计时异常')
        row.update({k:item[k] for k in fields})
        row['原文测试编号']=runs['natural'+(n or '_fp32')]
        results[key]=row
    e=dict(archive_root='outputs/experiments/'+MODEL,runs=pins,controls=controls,results=results,
           labels_sha256=doc['判读文件指纹'],comparison=runs['comparison'],review=runs['review'],
           retrieval=runs['long_score'],high_precision=runs['fp32_short'],pair_evidence=doc,
           aliases=aliases,source_runs={aliases[k]:v for k,v in selected.items()})
    return e,dict(extra={},long_reference=runs['fp32_64'],probe=runs['retrieval_fp32'],
                  fp32_perf=runs['fp32_perf'],labels=index['labels']),selected


def make_pair(tag,base=BASE):
    """仅按明确填写的实验编号生成登记索引，禁止按最新时间猜测依赖。"""
    path=base/evidence_file(tag)
    doc=read(path)
    runs=doc['实验']
    size=PAIR_NAME.fullmatch(tag)[1]
    roles=roles_for(['32',size])
    require(set(runs)==set(roles),'实验角色缺失或多余')
    pins,meta,groups_={},{},{}
    for role,kind in roles.items():
        run=runs[role]
        folder,m=metadata(MODEL,run,kind)
        require(m['versions']==VERSIONS,run+' 工具版本不符')
        pins[run]=dict(kind=kind,manifest_sha256=sha(folder/'manifest.json'))
        meta[role]=m
        if role=='comparison':
            comp=read(folder/'summary.json')
    for n in ('32',size):
        key='mix'+n+'_hessian'
        cal=meta['ptq'+n]['calibration']
        groups_[key]=dict(device=meta['build'+n]['package_sha256'],entry_sha256=meta['teacher'+n]['entry_sha256'],
                          calibration={k:cal[k] for k in ('examples','tokens','max')})
    index=dict(schema=1,variant=tag,evidence_sha256=sha(path),labels=meta['review']['labels'],
               controls=comp['controls'],groups=groups_,runs=pins)
    _,_,selected=pair_data(tag,base,index)
    require(comp['sources']=={k:{f:v for f,v in g.items() if f not in ('retrieval','natural')}
            for k,g in zip(groups_,selected.values())},'登记组与综合评估来源不符')
    return index


def check_registry(base):
    registry(base)
    expected={p.stem[3:] for p in (base/EVIDENCE.parent).glob('ptq*.json') if re.fullmatch(r'ptq[1-9]\d*',p.stem)}
    names=suites(base)
    require(set(names)=={'hessian'+n+'-2048' for n in expected},'PTQ 对照证据与登记清单未一一对应')
    for tag in names:
        pair_data(tag,base)


def dataset(tag,base=BASE):
    if tag!='ptq2048' and tag not in TAGS:
        return pair_data(tag,base)
    e,index=registry(base)
    refs=groups(e)
    return dict(e,aliases=TAGS),index,{k:refs[k] for k in select(tag)}


def select(variant):
    if variant=='ptq2048':
        return list(TAGS)
    require(variant in TAGS, '未知 2048c 方案 '+str(variant))
    return [variant]


def valid_sha(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) and value!='0'*64


def groups(e):
    return {tag:dict(e['source_runs'][key],natural=e['results'][key]['原文测试编号'])
            for tag,key in TAGS.items()}


def validate(e, index):
    require(e['archive_root']=='outputs/experiments/'+MODEL and e['controls']['versions']==VERSIONS,
            '2048c 归档目录或工具链不符')
    require(set(e['results'])=={'fp32',*TAGS.values()} and set(e['source_runs'])==set(TAGS.values()),
            '需要 FP32 及五组 2048c 结果')
    require(not set(e['runs']).intersection(index['extra']), '附加依赖与主索引重叠')
    pins={**e['runs'],**index['extra']}
    for run,rec in pins.items():
        require(ID.fullmatch(run) and rec['kind'] and valid_sha(rec['manifest_sha256']),
                '非法实验编号、类型或指纹 '+run)
    def expect(run,kind):
        require(run in pins and pins[run]['kind']==kind,f'缺少 {kind} 实验或类型不符 {run!r}')
    for name,kind in [('comparison','lfm-ptq-comparison'),('review','lfm-ptq-review'),
                      ('retrieval','lfm-long-score'),('high_precision','lfm-reference')]:
        expect(e[name],kind)
    for name,kind in [('long_reference','lfm-reference'),('probe','lfm-long-probe'),
                      ('fixed','lfm-fixed-prompts'),('ranges','lfm-ranges-fp32')]:
        expect(index[name],kind)
    require(e['labels_sha256']==pins[e['review']]['labels.json'],'判读标签指纹变化')
    expect(e['results']['fp32']['原文测试编号'],'lfm-natural')
    seen=set()
    for tag,src in groups(e).items():
        key=TAGS[tag]
        for role,kind in ROLES.items():
            run=src[role]
            if role=='ptq' and key=='wiki5':
                require(run=='original','原版校准来源错误')
                continue
            expect(run,kind)
            require(run not in seen,f'{tag}/{role} 同一编号被重复使用')
            seen.add(run)
        require(src['logs_sha256']==pins[src['board']]['manifest_sha256']
                and valid_sha(src['device']) and valid_sha(src['entry_sha256']),f'{tag} 清单引用错误')
        r=e['results'][key]
        require(r['解码总数']==2426 and 0<=r['解码相同']<=2426 and 0<=r['重读相同']<=2626,
                f'{tag} 解码只计 2426 步，首预测 200 个另计')
        require(all(math.isfinite(r[k]) and r[k]>0 for k in ('读入每秒','生成每秒','首段毫秒')),
                f'{tag} 缺少有效计时')
    for key,r in e['results'].items():
        require(0<=r['中文']<=100 and 0<=r['英文']<=100 and r['答对']==r['中文']+r['英文']
                and 0<=r['近满窗']<=min(6,r['检索']) and r['检索']<=24 and 0<=r['原文命中']<=4096,
                key+' 题量或统计范围不符')
    return pins


def registry(base=BASE):
    e,index=read(base/EVIDENCE),read(base/SOURCES)
    validate(e,index)
    require(sha(base/EVIDENCE)==index['evidence_sha256'], '2048c 已登记证据变化，请复算并审阅来源')
    return e,index


def make_index():
    """从已选中的历史组向上追溯。新索引只输出到标准输出，审核后再登记。"""
    e=read(BASE/EVIDENCE)
    records=trace(MODEL,e['runs'])
    for run,m in e['runs'].items():
        require(all(m[k]==records[run][k] for k in ('kind','manifest_sha256')), run+' 原始清单已变化')
    def one(kind):
        matches=[k for k,v in records.items() if v['kind']==kind and k not in e['runs']]
        require(len(matches)==1,f'不能唯一选择 {kind} 的附加来源')
        return matches[0]
    extra={k:dict(kind=m['kind'],manifest_sha256=m['manifest_sha256'])
           for k,m in records.items() if k not in e['runs']}
    index=dict(evidence_sha256=sha(BASE/EVIDENCE),long_reference=one('lfm-reference'),
               probe=one('lfm-long-probe'),fixed=one('lfm-fixed-prompts'),ranges=one('lfm-ranges-fp32'),extra=extra)
    validate(e,index)
    return index


def resolve(variant):
    """把一个方案展开成有名称的角色。所有角色须匹配模型、阶段、编号及已登记清单。"""
    e,index,picked=dataset(variant)
    pins={**e['runs'],**index['extra']}
    if variant in TAGS:
        candidates={e[k] for k in ('high_precision','comparison','review','retrieval')}
        candidates.update(index[k] for k in ('long_reference','probe','fixed'))
        candidates.add(e['results']['fp32']['原文测试编号'])
        for s in picked.values():
            candidates.update(s[r] for r in ROLES if s[r]!='original')
    else:
        candidates=set(pins)
    for run in sorted(candidates):
        meta=pins[run]
        _,m=metadata(MODEL,run,meta['kind'],pin=meta['manifest_sha256'])
        require(m['versions']==VERSIONS,run+' 工具版本变化')
        for name,value in meta.items():
            if name not in ('kind','manifest_sha256'):
                require(m['artifacts'].get(name)==value,run+' 引用指纹不一致 '+name)
    return e,index,picked


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant',default='ptq2048',help='ptq2048、单包名或 hessian128-2048 等已登记对照')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--list',action='store_true',help='列出登记方案和对应设备包')
    mode.add_argument('--index',action='store_true',help='预览从归档生成的新索引')
    mode.add_argument('--register',action='store_true',help='从已填入编号的 ptqN.json 新建对照索引，不覆盖')
    a=ap.parse_args()
    if a.list:
        check_registry(BASE)
        for tag in (*TAGS,*suites()):
            e,_,g=dataset(tag)
            print(tag,e['aliases'][tag],g[tag]['build'],'对照 '+','.join(k for k in g if k!=tag) if len(g)>1 else '')
    elif a.register or a.index:
        if a.variant=='ptq2048' and not a.register:
            print(encode(make_index()),end='')
        else:
            require(PAIR_NAME.fullmatch(a.variant),'请指定 hessianN-2048')
            body=encode(make_pair(a.variant))
            if a.register:
                path=BASE/PAIRS/(a.variant+'.json')
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('x',encoding='utf-8') as f:
                    f.write(body)
                print(path)
            else:
                print(body,end='')
    else:
        e,i,g=resolve(a.variant)
        print(encode(dict(reference=e['high_precision'],long_reference=i['long_reference'],
                          probe=i['probe'],fixed=i.get('fixed'),fp32_perf=i.get('fp32_perf'),groups=g)),end='')
