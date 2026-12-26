"""按模型、阶段和来源查询实验。依赖只沿清单里的实际引用解析，不选择时间最新的一份。"""
import argparse
import sys

from archive import sha
from experiment import ARCHIVE, ID, locations, verify_archive
from study import ROOT, MODELS, encode, read, require

# 旧实验尚无统一的 dependencies 字段。只在这些字段和命令实参里识别完整编号。
REF_FIELDS = ('reference', 'long_reference', 'board_run', 'build_run', 'entry_source',
              'audit', 'source_run', 'source_runs', 'source_calibration', 'ranges',
              'comparison', 'long_probe', 'runtime_run', 'graph_run', 'recovered_from', 'dependencies')


def metadata(model, run, kind=None, *, states=('passed',), pin=None):
    folder, _ = locations(model, run)
    path = folder/'manifest.json'
    require(path.is_file() and not path.is_symlink(), f'{run} 缺少原始清单')
    if pin is not None:
        require(sha(path)==pin, f'{run} 清单指纹不符')
    m = read(path)
    require((m['model'],m['run'])==(model,run), f'{run} 归档模型或编号不一致')
    require(not kind or m['kind']==kind, f"{run} 需要 {kind}，实际 {m['kind']}")
    require(not states or m['state'] in states, f"{run} 实验未通过，状态 {m['state']}")
    return folder, m


def verified(model, run, kind, **kwargs):
    folder, m = metadata(model,run,kind,**kwargs)
    verify_archive(folder,m)
    return folder, m


def history(model, kind=None, state='passed'):
    require(model in MODELS, '未知模型')
    for path in sorted((ARCHIVE/model).glob('*/manifest.json')):
        run = path.parent.name
        if not ID.fullmatch(run):
            continue
        folder, m = metadata(model,run,states=())
        if (not kind or kind==m['kind']) and (not state or state==m['state']):
            yield folder,m


def external_reference(m):
    # 旧版 Fast 以 shared-window.json 的大窗口实测为对照，存放在另一棵归档中。
    if m['model']=='lfm2.5' and (m['kind'].startswith('board-') or m['kind']=='fast-rebuild'):
        legacy=read(ROOT/'branches/lfm2.5/experiments/evidence/shared-window.json')['big']['run']
        if m.get('reference')==legacy:
            return 'outputs/LFM816-Shared/runs/'+legacy


def dependencies(m):
    found = {}
    def add(value, key):
        if isinstance(value, dict):
            for v in value.values():
                add(v,key)
        elif isinstance(value,(list,tuple)):
            for v in value:
                add(v,key)
        elif isinstance(value,str):
            for part in value.replace('\\','/').split('/'):
                if ID.fullmatch(part) and part != m['run']:
                    found.setdefault(part, set()).add(key)
    for key in (*REF_FIELDS, 'variants', 'argv'):
        if key=='reference' and external_reference(m):
            continue
        add(m.get(key),key)
    return {n:sorted(keys) for n,keys in sorted(found.items())}


def trace(model, seeds):
    """仅查元数据，保留每条引用的来源字段。遇到缺失或失败的上游任务立即报错。"""
    result = {}
    todo = [(n,False,None) for n in seeds]
    while todo:
        run,recovered,pin = todo.pop()
        states=('passed','failed','cancelled') if recovered else ('passed',)
        if run in result:
            require(result[run]['state'] in states and
                    (pin is None or pin==result[run]['manifest_sha256']),run+' 多处依赖状态或指纹冲突')
            continue
        folder,m=metadata(model,run,states=states,pin=pin)
        refs = dependencies(m)
        result[run] = dict(kind=m['kind'], state=m['state'],manifest_sha256=sha(folder/'manifest.json'), refs=refs)
        legacy=external_reference(m)
        if legacy:
            require((ROOT/legacy).is_dir(),run+' 缺少历史基线 '+legacy)
            result[run]['external_reference']=legacy
        for source in refs:
            recovered=source==m.get('recovered_from')
            pin=m.get('dependency_pins',{}).get(source)
            if recovered:
                pin=m.get('source_manifest_sha256')
                require(pin,run+' 缺少恢复来源指纹')
            todo.append((source,recovered,pin))
    return dict(sorted(result.items()))


def choose(items):
    require(len(items)==1, f'需要唯一实验，实际匹配 {len(items)} 个，请按编号或构建来源缩小范围')
    return items[0]['run']


def calibration_info(m):
    """构建和板测继承上游校准方法。没有这项信息时保持为空。"""
    if m['kind'] in ('lfm-context','lfm-teacher','lfm-board-context','lfm-natural'):
        source=m.get('source_run')
        if not source and m.get('build_run') and ID.fullmatch(m['build_run']):
            _,build=metadata(m['model'],m['build_run'],'lfm-context')
            source=build['source_run']
        if source=='original':
            return 5,'wiki5'
        if source and ID.fullmatch(source):
            _,m=metadata(m['model'],source,'lfm-ptq')
    if m['kind'] in ('lfm-ptq','lfm-calibration-smoke'):
        plan=m.get('resources',{}).get('plan',{})
        size=m.get('calibration',{}).get('examples',plan.get('examples'))
        return size,m.get('arm') or plan.get('arm') or 'plain'
    return None,None


def query(a):
    result=[]
    for _,m in history(a.model,a.kind,a.state):
        if (a.run and m['run']!=a.run) or (a.cache is not None and m.get('cache')!=a.cache):
            continue
        refs=dependencies(m)
        if a.source and a.source not in refs:
            continue
        size,arm=calibration_info(m)
        if (a.size is not None and a.size!=size) or (a.arm is not None and a.arm!=arm):
            continue
        result.append(dict(run=m['run'],kind=m['kind'],state=m['state'],cache=m.get('cache'),
                           size=size,arm=arm,references=refs))
    if a.one:
        print(choose(result))
    elif a.tree:
        require(result and a.state=='passed', '依赖追溯需要已通过的实验')
        print(encode(trace(a.model,[r['run'] for r in result])),end='')
    elif a.json:
        print(encode(result),end='')
    else:
        for r in result:
            print(r['run'],r['kind'],r['state'],r['cache'] or '-',r['size'] or '-',r['arm'] or '-',
                  '上游',','.join(r['references']) or '-')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=MODELS)
    p.add_argument('--kind',help='例如 lfm-ptq、lfm-context、lfm-teacher')
    p.add_argument('--state',default='passed',choices=['passed','failed','cancelled','queued','running'])
    p.add_argument('--run')
    p.add_argument('--source',help='只显示引用了该上游编号的实验')
    p.add_argument('--cache',type=int)
    p.add_argument('--size',type=int)
    p.add_argument('--arm',help='例如 wiki5、plain、hessian 或 long')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--one',action='store_true',help='只允许唯一结果，便于脚本传值')
    mode.add_argument('--tree',action='store_true',help='递归输出依赖和清单指纹')
    mode.add_argument('--json',action='store_true')
    args=p.parse_args()
    try:
        for n in (args.run,args.source):
            if n is not None:
                require(ID.fullmatch(n), '编号为空或格式错误')
        query(args)
    except (ValueError,KeyError,OSError) as exc:
        sys.exit(f'[ERROR] {exc}')
