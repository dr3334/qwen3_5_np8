"""从模型分支的实验记录生成学习文档、查询索引和决策表。只依赖 Python 标准库。"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'qwen3.5-dense': 'Qwen3.5-0.8B Dense', 'lfm2.5': 'LFM2.5-230M'}
STAGES = {'proposed': '待实验', 'host': '主机对照', 'compile': '编译', 'layer': '真机首层',
          'load': '板端加载', 'model': '真机整模', 'replay': '固定历史回放', 'continuous': '持续运行'}
DECISIONS = {'use': '采用', 'baseline': '对照', 'reject': '拒绝', 'candidate': '待验证',
             'defer': '暂缓', 'unknown': '未记录'}
ID = re.compile(r'[A-Z][A-Z0-9]{1,11}-[0-9]{3,5}')
FIELDS = ('id', 'title', 'group', 'stage', 'decision', 'why', 'change', 'verify',
          'reason', 'risk', 'question', 'answer', 'next')
STAMP = '<!-- 由 environment/study.py 从 records 生成，编辑原始记录后重新生成 -->'
PLATFORM = 'Titan 1 · MT8792 / mt6897 · NP8 · LLM SDK 3.4.2 · CLI 1.9.2'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def encode(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


def local(base, name):
    """限制证据与源码在本分支，避免将外部安装包写入学习资料。"""
    rel = Path(name)
    require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in name, f'非法相对路径 {name}')
    p = base / rel
    require(p.resolve().is_relative_to(base.resolve()) and p.is_file(), f'缺文件或越界 {p}')
    return p


def select(base, ref, cache):
    """读取 CSV 唯一匹配行或 JSON 路径。空结果、歧义或缺少指标都阻止发布。"""
    name = ref['file']
    if name not in cache:
        p = local(base, name)
        if p.suffix == '.csv':
            with p.open(encoding='utf-8-sig', newline='') as f:
                cache[name] = list(csv.DictReader(f))
        elif p.suffix == '.json':
            cache[name] = read(p)
        else:
            raise ValueError('实验数据需要 JSON 或 CSV ' + name)
    node = cache[name]
    for key in ref.get('path', []):
        node = node[key]
    if 'where' in ref:
        where = ref['where']
        rows = [r for r in node if all(str(r[k]) == str(v) for k, v in where.items())]
        require(len(rows) == 1, f'{name} {where} 匹配 {len(rows)} 次')
        node = rows[0]
    require(ref['fields'] and ref['label'].strip(), '缺少测量字段或名称')
    values = {}
    for key in ref['fields']:
        value = node[key]
        require(isinstance(value, (int, float, str)) and str(value).strip(), f'{name} 缺值 {key}')
        if isinstance(value, str) and re.fullmatch(r'-?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?', value):
            value = float(value) if any(i in value for i in '.Ee') else int(value)
        if isinstance(value, float):
            require(math.isfinite(value), '无效测量 ' + key)
        values[key] = value
    return {'label': ref['label'], 'values': values, 'source': name,
            **{k: ref[k] for k in ('path', 'where') if k in ref}}


def record_order(path):
    # 文件从 99 增到 100 后，按字符串排序会把新课挤回目录开头。
    number=re.match(r'([0-9]+)-',path.name)
    return (int(number[1]) if number else -1,path.name)


def records(base):
    cache, found = {}, set()
    for src in sorted((base / 'experiments/records').glob('*.json'),key=record_order):
        items = read(src)
        require(isinstance(items, list) and items, f'记录文件为空 {src}')
        for r in items:
            for k in FIELDS:
                require(isinstance(r.get(k), str) and r[k].strip() and '待填写' not in r[k],
                        f'{src.name} {r.get("id")} 缺少 {k}')
            key = r['id']
            require(ID.fullmatch(key) and key not in found, '编号重复或格式错误 ' + key)
            found.add(key)
            stage, decision = r['stage'], r['decision']
            require(stage in STAGES and decision in DECISIONS, '未知验证阶段或决定 ' + key)
            require(isinstance(r['aliases'], list) and all(isinstance(v, str) and v.strip()
                                                           for v in r['aliases']), '别名错误 ' + key)
            require(r['files'] and all(isinstance(v, str) and v.strip() for v in r['files'].values()),
                    '缺少逐文件修改说明 ' + key)
            for path in r['files']:
                local(base, path)
            if r.get('commit'):
                require(re.fullmatch('[0-9a-f]{7,40}', r['commit']), '提交格式错误 ' + key)
            if stage == 'proposed':
                require(decision == 'candidate' and not r.get('data'), '待实验不得登记实测或采用 ' + key)
            else:
                require(r.get('data'), '无实测证据 ' + key)
            metrics = [select(base, ref, cache) for ref in r.get('data', [])]
            for m in metrics:
                if stage in ('compile', 'layer', 'host'):
                    require(not any('tps' in k or 'tok_s' in k for k in m['values']),
                            '单层或主机记录不能登记整机吞吐 ' + key)
                for k, v in m['values'].items():
                    if k in ('state_cos', 'residual_cos'):
                        require(-1.000001 <= v <= 1.000001, '余弦无效 ' + key)
                    # 这两条历史记录在回放中证实状态错乱，不能仅按首层耗时恢复采用。
                    if k == 'state_cos' and key in ('GDN-027', 'GDN-031'):
                        require(decision == 'reject', '偏差首层必须标记为拒绝 ' + key)
            yield dict(r, metrics=metrics, record=src.relative_to(base).as_posix(),
                       lesson='experiments/lessons/' + key + '.md')
    require(found, f'没有优化记录 {base}')


def fmt(v):
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f'{v:.12g}'
    return str(v)


def summary(r):
    if not r['metrics']:
        return '没有实测数据'
    return ' · '.join(m['label'] + '  ' + '，'.join(f'{k}={fmt(v)}' for k, v in m['values'].items())
                      for m in r['metrics'])


def cell(s):
    return str(s).replace('|', '\\|').replace('\n', ' ')


def page(r, model):
    def lines(mapping):
        return '\n'.join(f'| `{k}` | {cell(v)} |' for k, v in mapping.items())
    label = STAGES[r['stage']] + ' · ' + DECISIONS[r['decision']]
    metrics = '\n'.join(f"| {cell(m['label'])} | `{cell(k)}` | {cell(fmt(v))} |"
                        for m in r['metrics'] for k, v in m['values'].items())
    refs = []
    for m in r['metrics']:
        keys = '/'.join(map(str, m.get('path', [])))
        filters = ', '.join(f'{k}={v}' for k, v in m.get('where', {}).items())
        detail = ' · '.join(v for v in (keys, filters) if v)
        refs.append('- `' + m['source'] + '`' + (f'　`{detail}`' if detail else ''))
    sources = '\n'.join(dict.fromkeys(refs))
    related = '\n'.join('- [' + key + '](' + key + '.md)' for key in r.get('related', []))
    if related:
        related = '\n## 关联课程\n\n' + related
    precision = f" · {r['precision']}" if r.get('precision') else ''
    result = ('| 对照 | 指标 | 记录值 |\n|---|---|---:|\n' + metrics) if metrics else '尚无实测数据。'
    version = f" · 关联提交 `{r['commit']}`" if r.get('commit') else ''
    return f"""{STAMP}
# {r['id']}　{r['title']}

{MODELS[model]} · {label}{version}{precision}

检索词　{' / '.join(r['aliases']) or r['id']}

## 先看现象

{r['why']}

## 动手修改

{r['change']}

| 文件 | 修改或定位方法 |
|---|---|
{lines(r['files'])}

## 如何验证

{r['verify']}

{result}

## 采用依据与边界

{r['reason']}

{r['risk']}

## 自测

{r['question']}

**参考答案**　{r['answer']}

## 继续实验

{r['next']}
{related}

## 复核记录

- {PLATFORM}
- `{r['record']}` 中的 `{r['id']}`
{sources}

[返回学习目录](../README.md) · [查看决策记录](../decisions.md)
""".rstrip() + '\n'


def navigation(course,rows):
    """教材、交接和查询共用这一份分组。近期按记录文件名及文件内追加次序，跳过计划项。"""
    by_id={r['id']:r for r in rows}
    require(len(by_id)==len(rows),'课程索引中有重复编号')
    recent=[r['id'] for r in reversed(rows) if r['stage']!='proposed' and r['metrics']][:5]
    pending=list(dict.fromkeys(course['pending']+[r['id'] for r in rows if r['stage']=='proposed']))
    result={}
    for field,ids in [('recent',recent),('current',course['current']),('pending',pending)]:
        require(all(k in by_id for k in ids),'教学入口不存在 '+field)
        result[field]=[by_id[k] for k in ids]
    require(all(r['stage']!='proposed' for r in result['current']),'待实验条目不能列入当前实测方案')
    return result


SECTIONS={'recent':'最近完成的实验与复核','current':'当前实测方案','pending':'仍需验证'}


def lesson_links(rows,field,prefix='lessons/'):
    result=[]
    for i,r in enumerate(rows,1):
        note='' if field=='start' else '　'+r['next' if field=='pending' else 'reason']
        if field=='recent':
            note=f"　**{STAGES[r['stage']]} · {DECISIONS[r['decision']]}**"+note
        key=r['id']
        result.append(f"{i}. [{key}　{r['title']}]({prefix}{key}.md){note}\n")
    return ''.join(result)


def generate(base, model):
    ex = base / 'experiments'
    course = read(ex / 'course.json')
    require(course['model'] == model, '模型与分支不一致')
    items = list(records(base))
    by_id = {r['id']: r for r in items}
    for r in items:
        for target in r.get('related', []):
            require(target in by_id and target != r['id'], '关联课程编号有误 ' + target)
    for key in course['start'] + course['current'] + course['pending']:
        require(key in by_id, '教学入口不存在 ' + key)
    result = {}
    index, menu, decisions = [], [], []
    for r in items:
        key = r['id']
        result[r['lesson']] = page(r, model)
        link = f'[{key}](lessons/{key}.md)'
        a, b = STAGES[r['stage']], DECISIONS[r['decision']]
        menu.append(f"| {cell(r['group'])} | {link} | {cell(r['title'])} | {a} | {b} |")
        decisions.append(f"| {link} | {a} | {b} | {cell(r['reason'])} | {cell(r['next'])} |")
        index.append({k: r[k] for k in ('id', 'title', 'aliases', 'group', 'stage', 'decision', 'record',
                                         'lesson', 'metrics', 'files', 'reason', 'risk', 'next')}
                     | {k: r[k] for k in ('commit', 'algorithm', 'precision', 'related') if k in r})
    result['experiments/index.json'] = encode(dict(schema=1, model=model, platform=PLATFORM, entries=index))
    intro = f"{STAMP}\n# {MODELS[model]} 优化学习目录\n\n{PLATFORM}\n\n{course['intro']}\n\n"
    intro += '## 建议阅读顺序\n\n'+lesson_links([by_id[k] for k in course['start']],'start')+'\n'
    for field,rows in navigation(course,items).items():
        intro += '## '+SECTIONS[field]+'\n\n'
        if field=='recent':
            intro += '按记录文件和条目顺序倒排，最多五项。采用情况以每项决定为准。\n\n'
        intro += lesson_links(rows,field)+'\n'
    result['experiments/README.md'] = intro + (
        '## 全部课程\n\n每个编号对应一个优化或对照方案。同一方案的重复运行保留在同一页。'
        '验证条件和测量范围以单页为准。`*_tps` 为 token/s，`*_ms` 为毫秒，`*_cos` 为余弦相似度。'
        '首层时延仅用于比较同一次回放。详情见 [决策记录](decisions.md)。\n\n'
        '| 专题 | 编号 | 学习问题 | 证据范围 | 决定 |\n|---|---|---|---|---|\n' + '\n'.join(menu) + '\n')
    result['experiments/decisions.md'] = f"""{STAMP}
# {MODELS[model]} 优化决策

“采用”指在该记录对应阶段已使用。当前方案见[学习目录](README.md)。早期没有记录的选择动机保留为未知。

| 编号 | 证据范围 | 决定 | 依据 | 何时复测 |
|---|---|---|---|---|
""" + '\n'.join(decisions) + '\n'
    return items, result


def compare(base, result, write=False, updates=None):
    root = base / 'experiments'
    extra = sorted(p.name for p in (root / 'lessons').glob('*.md') if p.relative_to(base).as_posix() not in result)
    require(not extra, '有课程未在记录中登记，请审核 ' + ', '.join(extra))
    pending = {}
    for name, body in result.items():
        p = base / name
        require(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()), '输出越界 ' + name)
        old = p.read_text(encoding='utf-8') if p.exists() else ''
        if old == body:
            continue
        if old and write:
            if p.suffix == '.md':
                require(old.startswith(STAMP), '拒绝覆盖非生成文档 ' + name)
            else:
                require(read(p).get('schema') == 1, '未知索引 ' + name)
        pending[p] = body
    if not write:
        require(not pending, '缺少或过期的学习资料 ' + ', '.join(p.name for p in list(pending)[:5]) +
                '。更新 records 后执行 study.py render')
    for p, body in pending.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body.encode('utf-8'))
    if updates is not None:
        updates.extend(p.relative_to(base).as_posix() for p in pending)
    return len(pending)


def search(rows, term):
    t = term.casefold().strip()
    hits = [r for r in rows if any(x.casefold() == t for x in [r['id'], *r['aliases']])]
    if ID.fullmatch(term.upper()) or re.fullmatch(r'v\d+', t):
        return hits
    return [r for r in rows if t in ' '.join([r['id'], r['title'], r['group'], *r['aliases']]).casefold()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['render', 'check', 'query', 'status', 'draft'])
    parser.add_argument('term', nargs='?', default='')
    parser.add_argument('--model', choices=MODELS, default='qwen3.5-dense')
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--decision', choices=DECISIONS)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    base = ROOT / 'branches' / args.model
    if args.action == 'draft':
        require(ID.fullmatch(args.term), '示例编号 GDN-101')
        require(not any(r['id'] == args.term for r in records(base)), '编号已存在')
        sample = dict.fromkeys(FIELDS, '待填写')
        sample.update(id=args.term, stage='proposed', decision='candidate', aliases=[],
                      files={'相对路径': '待填写'}, data=[])
        out = args.out or ROOT / 'scratch' / 'drafts' / (args.term + '.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf-8') as f:
            f.write(encode([sample]))
        print(out)
        return
    if args.action in ('query', 'status'):
        idx = read(base / 'experiments/index.json')
        rows = idx['entries']
        if args.action == 'status':
            guide = read(base / 'experiments/course.json')
            sections=navigation(guide,rows)
            categories={}
            for field,items in sections.items():
                for r in items:
                    categories.setdefault(r['id'],[]).append(field)
            by_id={r['id']:r for r in rows}
            rows=[dict(by_id[k],sections=fields) for k,fields in categories.items()]
        rows = [r for r in search(rows, args.term) if (not args.stage or args.stage == r['stage'])
                and (not args.decision or args.decision == r['decision'])]
        require(rows, '没有匹配记录，请检查旧编号、别名或检索范围')
        if args.json:
            print(encode(rows), end='')
        else:
            for r in rows:
                label=" / ".join(SECTIONS[k] for k in r.get("sections",[]))
                if label:
                    label="["+label+"] "
                print(f"{label}{r['id']}  {STAGES[r['stage']]} / {DECISIONS[r['decision']]}  {r['title']}")
                if len(rows) <= 8:
                    print('  ' + summary(r))
                    print('  ' + r['lesson'])
        return
    items, result = generate(base, args.model)
    changed = compare(base, result, args.action == 'render')
    print(f'{args.model}  {len(items)} 条记录，{len(items)} 篇学习文档，更新 {changed} 个文件')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
        sys.exit(f'ERROR {error}')
