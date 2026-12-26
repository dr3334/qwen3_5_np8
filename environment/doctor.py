"""本机 NP8 预检、版本化板测及已归档 WSL 实验回收。不会扫描删除历史部署。"""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from archive import sha
from inspect_np8 import BASE, Q, L, U
from release816 import OUT, verify, variants, CHOICES, PTQ
from study import ROOT, MODELS, read, require, encode

NP = U / 'tools/np8/neuron_sdk'
SDK = U / 'environment/sdk342-venv/bin/python'
CLI = ROOT / 'tools/llm_cmdline_tool-1.9.2'
ADB = ROOT / 'tools/platform-tools/adb.exe'
MODELDIR = {'qwen3.5-dense': 'Qwen3.5-0.8B', 'lfm2.5': 'LFM2.5-230M'}
RUN = re.compile(r'\d{8}_\d{6}_\d{6}')


def capture(*args, env=None):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                   text=True, timeout=25, env=env).strip()


def pins(path, base, suffixes):
    rows = [line.split(maxsplit=1) for line in (ROOT / 'environment' / path).read_text().splitlines()]
    for suffix in suffixes:
        hits = [(digest, file) for digest, file in rows if file.endswith(suffix)]
        require(len(hits) == 1, '指纹清单缺失或重复 ' + suffix)
        h, name = hits[0]
        require(sha(base / name) == h, '版本指纹变化 ' + name)


def board(serial, required=False):
    try:
        require(re.fullmatch(r'[\w.-]+', serial), '设备编号异常')
        available = capture(ADB, 'devices')
        require(re.search('^' + re.escape(serial) + r'\s+device\s*$', available, re.M), '目标设备当前未接入或未授权')
        raw = capture(ADB, '-s', serial, 'shell', 'getprop ro.product.model; getprop ro.board.platform; df -k /data/local/tmp')
        require(raw.splitlines()[:2] == ['Titan 1', 'mt6897'], '目标不是 Titan 1 / mt6897')
        free = int(raw.splitlines()[-1].split()[3]) / 1024
        print(f'[INFO] Titan 1 设备可用 {free:.0f} MiB，实际部署前按包与增量重新核对')
        return True
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        if required:
            raise
        print('[WARN] ADB', e, '仅进行离线检查')
        return False


def environment(model, serial, live=False, variant='auto'):
    require(os.environ.get('WSL_DISTRO_NAME') == 'Ubuntu-22.04-D', '请选用 Ubuntu-22.04-D')
    print('[PASS] Ubuntu-22.04-D，D 盘与 WSL 文件系统剩余空间分别为',
          *(f'{shutil.disk_usage(p).free/2**30:.1f} GiB' for p in (ROOT, U)), '（不可相加）')
    print(capture(SDK, ROOT / 'environment/check-converter.py'))
    converter, = (ROOT / 'tools/wheels').glob('mtk_converter-8.16.0-cp310-*.whl')
    pins('models-wheels.sha256', ROOT, [converter.name])
    pins('cli192.sha256', ROOT, ['/version.txt', '/jni/main/main.cpp', '/executor/neuron_usdk_executor.cpp'])
    require((CLI / 'version.txt').read_text().strip() == '1.9.2', 'CLI 版本变化')
    require('28.1.13356709' in (U / 'tools/android-ndk-r28b/source.properties').read_text(), 'NDK 版本变化')
    pins('np8.sha256', U, ['/host/bin/ncc-tflite', '/mt6897/lib/libneuron_adapter.8.so'])
    require('8.2.31' in capture(NP / 'host/bin/ncc-tflite', '--version',
                               env=dict(os.environ, LD_LIBRARY_PATH=str(NP / 'host/lib'))), 'NCC 版本变化')
    print('[PASS] LLM SDK 3.4.2 / Converter 8.16.0 / CLI 1.9.2 uSDK / NP8 8.0.11 build20260211 / NCC 8.2.31')
    root = ROOT / 'models' / MODELDIR[model]
    config = read(root / 'config.json')
    w = next((ROOT / 'tools/wheels').glob('mtk_llm_sdk-3.4.2-cp310-*.whl'))
    require(w.stat().st_size > 0, '未准备 SDK wheel')
    weights = ['model.safetensors']
    if model == 'qwen3.5-dense':
        require(config['model_type'] == 'qwen3_5' and not config['text_config'].get('num_experts'), '预期 Qwen3.5 Dense')
        weights = sorted(set(read(root / 'model.safetensors.index.json')['weight_map'].values()))
        require(len(weights) == 1, '0.8B 应为一个分片')
    else:
        cfg = read(L / 'sdk342/scripts/lfm25_eval.json')
        require(all(cfg[k] == config[k] for k in ('hidden_size', 'num_hidden_layers', 'layer_types', 'vocab_size')),
                'LFM2.5 配置不匹配')
    for tag in variants(model,variant,live):
        verify(model,tag)
    overlay = U / 'work/deps' / model / 'release-overlay/mtk_llm_sdk'
    source = ROOT / 'branches' / model / 'sdk342/mtk_llm_sdk'
    stale = [str(f.relative_to(source)) for f in source.rglob('*.py')
             if not (overlay / f.relative_to(source)).is_file() or sha(f) != sha(overlay / f.relative_to(source))]
    if stale:
        print('[WARN] deps 历史 overlay 与当前分支差异', ' '.join(stale),
              '。L1 从 wheel 新建隔离副本，不复用旧文件。')
    else:
        print('[PASS] deps overlay 与分支文件一致')
    pins('models-wheels.sha256', ROOT, [w.name, *[root.name + '/' + f for f in ['config.json', *weights]]])
    print('[PASS]', MODELDIR[model], '原权重、配置与发行 wheel 指纹')
    return board(serial, live)


def deployments(model):
    """使用本地记录盘点候选，绝不根据旧日志推断设备目录当前存在。"""
    rows, providers = {}, Counter()
    dirs = ['LFM25'] if model == 'lfm2.5' else ['Vision192', 'PowerDelta192', 'PrefillVision192', 'PrefillRecheck192']
    dirs.append('Converter816/' + model)
    for folder in dirs:
        for run in sorted((ROOT / 'outputs' / folder / 'runs').glob('*')):
            if not RUN.fullmatch(run.name) or not run.is_dir():
                continue
            prefix = 'lfm25' if model == 'lfm2.5' else 'q35'
            remote = f'/data/local/tmp/{prefix}_192_{run.name}'
            item = dict(run=run.name, archive=folder, remote=remote, complete=False,
                        manifest=None, base_run=None, on_device='未确认')
            for name in ('board.json', 'teacher.json', 'result.json', 'run.json'):
                if (run / name).exists():
                    meta = read(run / name)
                    if not isinstance(meta, dict):
                        continue
                    item['base_run'] = meta.get('base_run')
                    item['complete'] = bool(meta.get('complete') or meta.get('purpose') == 'runtime smoke')
                    if meta.get('remote', remote) != remote:
                        item['complete'] = False
                    item['manifest'] = meta.get('package_sha256') or meta.get('package')
                    break
            if (run / 'package.sha256').exists():
                digest = sha(run / 'package.sha256')
                if item['manifest'] and digest != item['manifest']:
                    item['complete'] = False
                item['manifest'] = digest
            if item['base_run']:
                providers[item['base_run']] += 1
            rows[run.name] = item
    pinned = set(read(BASE / 'index.json')['runs'].values()) if model == 'qwen3.5-dense' else {
        read(L / 'cli192/evidence/titan1.json')['run']}
    for name, item in rows.items():
        item['references'] = providers[name]
        item['action'] = ('保护，被其他运行引用' if providers[name] else '保护，当前回归' if name in pinned else
                          '保留，信息不完整' if not (item['complete'] and item['manifest']) else '仅可人工复查')
    return list(rows.values())


def live_run(a):
    if a.model == 'lfm2.5':
        require(a.vision == 'off' and not a.base_run, 'LFM 仅支持独立文本包')
        tag, = variants(a.model,a.variant,True)
        if tag in PTQ:
            cmd=[sys.executable,L/'cli192/tools/verify_ptq.py','--variant',tag,'--device',a.serial]
            subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL)
            return
        scripts = {'base':'board_np8.py','shared':'bench_shared.py','fast':'test_release.py','stream':'test_release.py','short':'test_release.py'}
        cmd = [sys.executable, L/'cli192/tools'/scripts[tag], '--serial', a.serial]
        if tag == 'shared':
            cmd.extend(['--cpu','f0'])
        if tag == 'stream':
            cmd.extend(['--path',ROOT/'outputs/LFM816-Stream/device',
                        '--reference',ROOT/'outputs/LFM816-Fast/device'])
        if tag == 'short':
            cmd.extend(['--path',ROOT/'outputs/LFM816-512/device',
                        '--reference',ROOT/'outputs/LFM816-Stream/device','--capacity','512'])
        print('[DEVICE]',tag,cmd[1],flush=True)
    else:
        env = dict(os.environ, U=str(U), B=str(U / 'artifacts/vision-inputs'),
                   Q35_BENCH_OUT=str(OUT / a.model), Q35_DEVICE_816=str(OUT / a.model / 'device'))
        cmd = [sys.executable, Q / 'vision/src/bench_delta.py', '--prefill', '1', '--calls', '1',
               '--kernel', 'tile', '--io', 'swap', '--vision', a.vision, '--serial', a.serial,
               '--settings', '30000,25000,0', '--rounds', '5']
        if a.base_run:
            require(RUN.fullmatch(a.base_run), '非法基础包名称')
            cmd.extend(['--base-run', a.base_run])
        if a.vision == 'on':
            cmd.extend(['--smoke', '--also-text'])
    subprocess.run(cmd, env=env if a.model == 'qwen3.5-dense' else None, check=True, stdin=subprocess.DEVNULL)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'deployments', 'live', 'cleanup'])
    p.add_argument('model', choices=MODELS)
    p.add_argument('--serial', default='YOUR_ADB_SERIAL')
    p.add_argument('--vision', choices=['off', 'on'], default='off')
    p.add_argument('--base-run')
    p.add_argument('--json', action='store_true')
    p.add_argument('--variant', choices=CHOICES, default='auto')
    p.add_argument('--run')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--completed',action='store_true')
    mode.add_argument('--failed',action='store_true',help='仅清理已归档失败任务，必须指定 --run')
    mode.add_argument('--cancelled',action='store_true',help='仅处理已归档的主动停止任务，必须指定 --run')
    a = p.parse_args()
    if a.action != 'cleanup' and (a.completed or a.failed or a.cancelled or a.dry_run or a.run):
        p.error('清理参数仅适用于 cleanup')
    try:
        if a.action == 'cleanup':
            from experiment import sweep
            print(encode(sweep(a.model,a.run,a.completed or a.failed or a.cancelled,a.failed,a.cancelled)),end='')
        elif a.action == 'deployments':
            data = deployments(a.model)
            if a.json:
                print(encode(data), end='')
            else:
                print('本地历史运行', len(data), dict(Counter(x['action'] for x in data)))
                print('仅预览。设备存在性、软链接和进程仍需现场核对。无删除操作。')
        else:
            environment(a.model, a.serial, a.action == 'live',a.variant)
            if a.action == 'live':
                live_run(a)
    except (KeyError, OSError, ValueError, StopIteration, subprocess.SubprocessError) as err:
        sys.exit(f'[FAIL] {err}')
