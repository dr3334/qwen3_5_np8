"""从已验收的 8.16 LFM 设备包提取两张 DLA 共用的静态数据。仅在 WSL 运行。"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from board_np8 import ROOT, OUT, PACKAGE, check, digest

CLI = Path(__file__).resolve().parents[1]
NP = Path('/qwen3_5_np8/tools/np8/neuron_sdk/host')
WORK = Path('/qwen3_5_np8/work/lfm816-shared')
TARGET = OUT / 'shared'
EVIDENCE = ROOT / 'outputs/LFM816-Shared'
STORY = CLI / 'tools/story128.ids'
MODELS = ('prefill.dla', 'decode.dla')
SUMS = 'SHA256SUMS.txt'
META = CLI.parent / 'experiments/evidence/converter816.json'
LOCK = CLI / 'evidence/shared816.json'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def source():
    meta = json.loads(META.read_text())
    check((meta['sdk'], meta['converter'], meta['cli'], meta['ncc']) ==
          ('3.4.2', '8.16.0', '1.9.2', '8.2.31'), '基础包版本不符')
    check(digest(PACKAGE / SUMS) == meta['package_sha256'], '基础包清单变化')
    files = {n: h for h, n in (s.split() for s in (PACKAGE / SUMS).read_text().splitlines())}
    check(len(files) == 20 and all(digest(PACKAGE / k) == v for k, v in files.items()), '基础包损坏')
    check(files['main'] == digest(ROOT / 'tools/llm_cmdline_tool-1.9.2/libs/arm64-v8a/main')
          and files['libmtk_llm.so'] == meta['runtime_sha256'], 'CLI 或运行库不符')
    check(files['libneuron_adapter.8.so'] == digest(NP.parent / 'mt6897/lib/libneuron_adapter.8.so'),
          'NP8 adapter 不符')
    cfg = (PACKAGE / 'config.yaml').read_text()
    extra = '  sharedWeightsPaths:\n    - ./shared.bin\n  useLmHeadSharedWeights: false\n'
    check(cfg == (CLI / 'config.yaml').read_text() and
          cfg.replace('runtimeOptions:\n', 'runtimeOptions:\n' + extra) ==
          (CLI / 'config.shared.yaml').read_text(), 'A/B 配置差异超出共享权重')
    check(digest(STORY) == '6fb029003f63e12707fe8a34769df7dfdc4ce2c5fd6f5f9d556341f78aa9cb07'
          and len(STORY.read_text().split()) == 128, '历史长测输入变化')
    return files


def inspect_ports(log):
    parts = log.split('Output :')
    check(len(parts) == 2, 'neuronrt 未返回完整端口')
    return [re.findall(r'Handle = (\d+), <([^>]+)>, size = (\d+) bytes', p) for p in parts]


def compare(before, after, count):
    i, o = inspect_ports(before)
    ii, oo = inspect_ports(after)
    check([int(x[0]) for x in i] == list(range(33)) and [int(x[0]) for x in o] == list(range(29)),
          'LFM 常规端口布局改变')
    # NP8 8.2.31 将共享数据标为 Invalid，size 字段为 0，真实长度见一维 shape。
    check(ii == i + [('33', str(count), '0')] and oo == o, '常规端口或共享端口不匹配')
    return dict(inputs=len(i), outputs=len(o), cache_pairs=28, shared_index=33, shared_bytes=count)


def extract(output):
    files = source()
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix='extract-') as tmp:
        work = Path(tmp)
        env = dict(os.environ, LD_LIBRARY_PATH=str(NP / 'lib'))
        def run(log, tool, *args):
            cmd = [str(NP / 'bin' / tool), *map(str, args)]
            proc = subprocess.run(cmd, cwd=work, env=env, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=180)
            (work / log).write_text(proc.stdout)
            check(proc.returncode == 0, f'{tool} 失败 {proc.stdout[-700:]}')
            return proc.stdout
        check('Version: 8.2.31' in run('version.log', 'ncc-tflite', '--version'), 'NCC 版本不符')
        start = time.monotonic()
        log = run('extract.log', 'extract-shared', '-e', 'intersection', '-v', '-i',
                  ','.join(str(PACKAGE / m) for m in MODELS), '-o', ','.join(MODELS), '-s', 'shared.bin')
        seconds = time.monotonic() - start
        count = (work / 'shared.bin').stat().st_size
        items = int(re.search(r'number of exported static data: (\d+)', log)[1])
        check(count > 0 and items > 0 and f'size of exported static data: {count}' in log, '静态数据长度错误')
        ports = {}
        for model in MODELS:
            # null 后端仅解析端口，不将其视为推理或板端对齐。
            before, after = [run(f'{model}.{tag}.log', 'neuronrt', '-m', 'null', '-d', '-c', '0',
                                 '--use-random-inputs=0', '-a', folder / model)
                             for tag, folder in [('base', PACKAGE), ('shared', work)]]
            ports[model] = compare(before, after, count)
        data = dict(source_manifest=digest(PACKAGE / SUMS), converter='8.16.0', mode='intersection',
                    extract_tool=digest(NP / 'bin/extract-shared'), extract_seconds=seconds,
                    entries=items, shared_bytes=count, ports=ports,
                    before_bytes=sum((PACKAGE / m).stat().st_size for m in MODELS),
                    after_bytes=count + sum((work / m).stat().st_size for m in MODELS))
        hashes = files.copy()
        for name in (*MODELS, 'shared.bin'):
            hashes[name] = digest(work / name)
        hashes['config.yaml'] = digest(CLI / 'config.shared.yaml')
        body = ''.join(f'{hashes[n]}  {n}\n' for n in sorted(hashes))
        (work / SUMS).write_text(body)
        data['manifest'] = digest(work / SUMS)
        data['sha256'] = {n: hashes[n] for n in (*MODELS, 'shared.bin', 'config.yaml')}
        if LOCK.exists():
            check(json.loads(LOCK.read_text())['manifest'] == data['manifest'], '复提取结果与登记清单不同')
        if output.exists():
            check((output / 'device' / SUMS).read_text() == body, '拒绝覆盖旧包')
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent, prefix='assemble-') as stage:
                dest = Path(stage) / 'shared'
                device = dest / 'device'
                device.mkdir(parents=True)
                for name, h in hashes.items():
                    src = CLI / 'config.shared.yaml' if name == 'config.yaml' else (
                        work / name if (work / name).exists() else PACKAGE / name)
                    shutil.copyfile(src, device / name)
                    check(digest(device / name) == h, name + ' 复制失败')
                shutil.copyfile(work / SUMS, device / SUMS)
                for f in work.glob('*.log'):
                    shutil.copyfile(f, dest / f.name)
                dump(dest / 'build.json', data)
                dest.rename(output)
        print(f'[PASS] 提取 {items} 项，共 {count} 字节，端口核验通过，耗时 {seconds:.3f} 秒')
        return data


def verify():
    base = source()
    lock = json.loads(LOCK.read_text())
    device = TARGET / 'device'
    check(lock['source_manifest'] == digest(PACKAGE / SUMS) and
          digest(device / SUMS) == lock['manifest'], '共享包清单不匹配')
    expected = {**base, **lock['sha256']}
    check(set(expected) == set(base) | {'shared.bin'} and
          (device / SUMS).read_text() == ''.join(f'{expected[k]}  {k}\n' for k in sorted(expected)),
          '共享包文件集合变化')
    for k, h in expected.items():
        check(digest(device / k) == h, '共享包文件变化 ' + k)
    check(digest(CLI / 'config.shared.yaml') == expected['config.yaml'], '配置与共享包不一致')
    for m in MODELS:
        compare((TARGET / f'{m}.base.log').read_text(), (TARGET / f'{m}.shared.log').read_text(),
                (device / 'shared.bin').stat().st_size)
    print('[PASS] 8.16.0 NP8 W4A16，原版 main、同一 uSDK 库，20/21 个文件及两图端口已核验')
    return base, expected


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true', help='从发行设备包重新提取并复核，不覆盖旧文件')
    if p.parse_args().build:
        extract(TARGET)
    verify()
