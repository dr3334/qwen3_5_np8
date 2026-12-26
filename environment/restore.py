"""从用户自备的 SDK wheel 与 CLI 源码恢复本地文件。只写入被 Git 忽略的八个固定路径。"""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('lfm2.5', 'qwen3.5-dense')
FILES = tuple('sdk342/mtk_llm_sdk/' + p for p in (
    'inference_float.py', 'ptq.py', 'shape_fixer.py',
    'utils/const.py', 'utils/quantized_model_utils.py', 'utils/utils.py',
)) + ('cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp',
      'cli192/jni/prebuilt/src/mtk_llm.cpp')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def replay(raw, spec):
    """行号以原文件第 1 行起算。只记录跳过行数与新增内容，没有删除行和上下文。"""
    require(digest(raw) == spec['before'], '原版文件与适配版本不符')
    lines = raw.splitlines(keepends=True)
    out, pos = [], 0
    for edit in spec['edits']:
        i, n = edit['line'] - 1, edit['remove']
        require(pos <= i <= i + n <= len(lines), '修改范围非法或重叠')
        out.extend(lines[pos:i])
        out.append(edit['insert'].encode('utf-8'))
        pos = i + n
    data = b''.join(out + lines[pos:])
    require(digest(data) == spec['after'], '重建文件摘要不符')
    return data


def originals(wheel, cli):
    require((cli / 'version.txt').read_text().strip() == '1.9.2', 'CLI 要求 1.9.2')
    base = read(ROOT / 'changes/base.json')
    require(set(base) == set(FILES), '原版指纹清单不完整')
    result = {}
    with zipfile.ZipFile(wheel) as z:
        info = z.read('mtk_llm_sdk-3.4.2.dist-info/METADATA').splitlines()
        require(b'Version: 3.4.2' in info, '需要 SDK 3.4.2 发行 wheel')
        for name in FILES:
            group, path = name.split('/', 1)
            b = z.read(path) if group == 'sdk342' else (cli / path).read_bytes()
            require(digest(b) == base[name], '原版文件不匹配，请保留原始换行和版本 ' + name)
            result[name] = b
    return result


def restore(models, wheel, cli, check):
    clean = originals(wheel, cli)
    expected = [(ROOT, clean)]
    for model in models:
        folder = ROOT / 'branches' / model
        require(folder.is_dir() and folder.resolve().parent == ROOT / 'branches', '请先按 SETUP.md 建立工作树 ' + model)
        plan = read(folder / 'changes/model.json')
        require(plan['model'] == model and set(plan['files']) == set(FILES), '模型清单错误 ' + model)
        files = {}
        for name, checksum in plan['files'].items():
            b = clean[name]
            if checksum != digest(b):
                spec = read(folder / 'changes' / (name + '.json'))
                require(spec['path'] == name, '增量文件与目标不符 ' + name)
                b = replay(b, spec)
            require(digest(b) == checksum, '模型指纹不匹配 ' + name)
            files[name] = b
        expected.append((folder, files))

    # 全部验证成功后再创建文件。二次执行保留一致文件，已有差异或链接时停止。
    pending = []
    for folder, files in expected:
        for name, b in files.items():
            p = folder / name
            require(not p.is_symlink() and p.resolve() == p, '目标路径含链接 ' + str(p))
            if p.exists():
                require(p.is_file() and p.read_bytes() == b, '保留已有本地修改 ' + str(p))
            else:
                pending.append((p, b))
    if check:
        require(not pending, '本地文件不完整，请先执行不带 --check 的恢复命令')
    for p, b in pending:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as out:
            out.write(b)
        require(p.read_bytes() == b, '写入后校验失败 ' + str(p))
    print(f'[PASS] {len(expected) * len(FILES)} 个文件逐字节核对成功，新建 {len(pending)} 个')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=(*MODELS, 'all'), default='all')
    parser.add_argument('--wheel', type=Path, help='LLM SDK 3.4.2 的原始 wheel')
    parser.add_argument('--cli', type=Path, default=ROOT / 'tools/llm_cmdline_tool-1.9.2')
    parser.add_argument('--check', action='store_true', help='只检查，不创建文件')
    args = parser.parse_args()
    wheels = [args.wheel] if args.wheel else list((ROOT / 'tools/wheels').glob('mtk_llm_sdk-3.4.2-cp310-*.whl'))
    require(len(wheels) == 1, '请用 --wheel 指定唯一的 SDK 3.4.2 wheel')
    restore(MODELS if args.model == 'all' else [args.model], wheels[0], args.cli, args.check)


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit('恢复失败，未覆盖已有文件。' + str(exc))
