"""L0 快速检查。只读源文件与课程，不导入 SDK，不启动设备。"""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

from study import MODELS, generate, compare, read, require, local

BLOCKED = {'.so', '.whl', '.a', '.bin', '.zip', '.gz', '.safetensors', '.dla', '.pt',
           '.tflite', '.onnx', '.exe', '.dll', '.pyc', '.npy', '.raw', '.f32', '.trace'}
RESERVED = {'installers', 'tools', 'models', 'artifacts', 'outputs', 'scratch', 'branches', 'delivery'}


def check_scope(paths, model, changes):
    for name in paths:
        p = Path(name)
        require(not p.is_absolute() and '..' not in p.parts and p.suffix.lower() not in BLOCKED and
                p.parts[0].lower() not in RESERVED, f'禁止提交环境、交付物或二进制 {name}')
        if model == 'lfm2.5':
            require('qwen35' not in name.lower() and not name.startswith(('vision/', 'cli192/runtime/')),
                    'LFM 分支内混入 Qwen 专用文件 ' + name)
        if model == 'qwen3.5-dense':
            require('lfm25' not in name.lower() and 'lfm2.5' not in name.lower(), 'Qwen 分支内混入 LFM 文件 ' + name)
    if model == 'main':
        require(not any(name.startswith(('sdk342/', 'cli192/')) for name in changes),
                '发行基线变更应在模型分支开发')


def check(base, model, paths, changed, staged, plan=None):
    check_scope(paths, model, changed)
    scripts = []
    for name in paths:
        p = local(base, name)
        suffix = p.suffix.lower()
        if suffix == '.py':
            ast.parse(p.read_text(encoding='utf-8-sig'), filename=name)
        elif suffix == '.json':
            read(p)
        elif suffix == '.sh' or name in ('environment/hooks/pre-commit', 'environment/hooks/post-commit'):
            require(b'\r' not in p.read_bytes(), f'Shell 必须使用 LF {name}')
            scripts.append(name)
    if scripts:
        # 单次批量调用。路径经参数数组传递，避免 Shell 解析文件名。
        subprocess.run(['bash', '-c', 'for f do bash -n "$f" || exit 1; done', 'lint', *scripts],
                       cwd=base, check=True, stdin=subprocess.DEVNULL)
    n = 0
    if model in MODELS:
        if model=='lfm2.5':
            from ptq_registry import check_registry
            check_registry(base)
        items, generated = generate(base, model)
        if plan is not None:
            require(staged and base.name=='index' and base.parent==plan.parent
                    and re.fullmatch('check-[0-9a-f]{32}',base.parent.name),'只能更新暂存校验的临时快照')
            updates=[]
            compare(base,generated,write=True,updates=updates)
            plan.write_text(json.dumps(updates))
        compare(base, generated)
        n = len(items)
        if staged:
            changes = [f for f in changed if re.match(r'^(sdk342/mtk_llm_sdk/|cli192/(runtime|jni)/)', f)
                       and not f.endswith(('_test.cpp', '.md'))]
            if changes:
                recorded = {f for r in items if r['record'] in changed for f in r['files']}
                missing = set(changes) - recorded
                if missing:
                    print('[WARN] 核心改动尚未关联更新记录，若属于优化请补课 ' + ', '.join(sorted(missing)))
    print(f'[PASS] L0 {model}  {len(paths)} 个文件，{len(scripts)} 个 Shell，{n} 篇教材')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model')
    ap.add_argument('root', type=Path)
    ap.add_argument('files', type=Path, help='由 Windows Git 提供的受管文件清单')
    ap.add_argument('--staged', action='store_true')
    ap.add_argument('--sync-lessons',type=Path)
    ap.add_argument('--variant',default='auto')
    args = ap.parse_args()
    try:
        if args.variant!='auto':
            from release816 import variants
            variants(args.model,args.variant)
        index = read(args.files)
        check(args.root, args.model, index['paths'], index['changed'], args.staged, args.sync_lessons)
    except (OSError, ValueError, IndexError, KeyError, TypeError, SyntaxError, subprocess.CalledProcessError) as err:
        sys.exit(f'L0 ERROR {err}')
