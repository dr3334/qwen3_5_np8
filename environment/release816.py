"""按 Titan 1 实测清单组装或复核独立的 Converter 8.16.0 板端包。"""
import argparse
from pathlib import Path
import re
import shutil
import sys
from archive import sha
from study import ROOT, MODELS, read, require
from ptq_registry import TAGS as ORIGINAL_PTQ, dataset, evidence_file, select, suites

PTQ = (*ORIGINAL_PTQ, *suites())

OUT = ROOT / 'outputs/Converter816'
QWEN = 'qwen3.5-dense'
TAGS = {QWEN: {'l0p18_128.dla', 'l0r18_1.dla', 'vgroup14_0.dla'},
        'lfm2.5': {'prefill.dla', 'decode.dla'}}
CLASSIC = ('base','shared','fast','stream','short')
CHOICES = ('auto', *CLASSIC, 'ptq2048', *PTQ)


def files(sums):
    rows = [line.split() for line in sums.read_text().splitlines()]
    result = {name: h for h, name in rows}
    require(len(result) == len(rows) and
            all(re.fullmatch('[0-9a-f]{64}', h) and re.fullmatch(r'[\w.+-]+', name)
                and name not in ('.', '..') for name, h in result.items()), '非法清单 ' + str(sums))
    return result


def variants(model, variant, live=False):
    require(model in MODELS,'未知模型')
    if model == QWEN:
        require(variant in ('auto','base'), 'Qwen 仅登记基础包')
        return ['base']
    if variant == 'auto':
        return ['fast'] if live else [*CLASSIC,*PTQ]
    if variant=='ptq2048':
        require(not live, '真机需选定一个具体的 2048c 版本')
        return select(variant)
    require(variant in CHOICES, '未知 LFM 设备包')
    return [variant]


def inventory(model, variant, *, role=None):
    # 清单来源固定在对应模型分支，拒绝从“最新目录”猜测运行库。
    branch = ROOT/'branches'/model
    package = OUT/model/'device'
    release = branch/'experiments/evidence/converter816.json'
    field = 'package_sha256'
    if variant in PTQ:
        require(model=='lfm2.5','仅 LFM 登记 2048c')
        release=branch/evidence_file(variant)
        data,_,selected=dataset(variant,branch)
        src=selected[role or variant]
        package=ROOT/data['archive_root']/src['build']/'device'
        require(package.resolve()==package,'设备包路径被重定向')
    elif variant == 'shared':
        package = OUT/model/'shared/device'
        release = branch/'cli192/evidence/shared816.json'
        field = 'manifest'
    elif variant == 'fast':
        package = ROOT/'outputs/LFM816-Fast/device'
        release = branch/'cli192/evidence/fast816.json'
    elif variant == 'stream':
        package = ROOT/'outputs/LFM816-Stream/device'
        release = branch/'cli192/evidence/stream816.json'
    elif variant == 'short':
        package = ROOT/'outputs/LFM816-512/device'
        release = branch/'cli192/evidence/context512.json'
    else:
        require(variant == 'base', '无效版本')
    lock = package/'SHA256SUMS.txt'
    digest = sha(lock)
    expected=src['device'] if variant in PTQ else read(release)[field]
    require(digest == expected, f'{variant} 设备清单与分支证据不符')
    entries = files(lock)
    require(set(p.name for p in package.iterdir()) == set(entries) | {lock.name}, '设备目录包含未登记项或缺文件')
    return dict(variant=variant, path=str(package.relative_to(ROOT)), manifest_sha256=digest,
                evidence=str(release.relative_to(ROOT)), evidence_sha256=sha(release),
                main=entries['main'], runtime=entries['libmtk_llm.so'], files=entries)


def verify(model, variant='base'):
    package = inventory(model,variant)
    print('[INFO]',variant,package['path'],'清单',package['manifest_sha256'],
          'main',package['main'][:12],'运行库',package['runtime'][:12],flush=True)
    if variant!='base':
        require(model=='lfm2.5','仅 LFM 支持此版本')
        sys.path.insert(0,str(ROOT/'branches'/model/'cli192/tools'))
        if variant in PTQ:
            from verify_ptq import verify_build
            verify_build(variant,package)
        elif variant=='shared':
            from shared_np8 import verify as verify_shared
            verify_shared()
        elif variant=='stream':
            from stream_job import verify_release
            verify_release()
        elif variant=='short':
            from context512 import verify_release
            verify_release()
        else:
            from report_fast import verify_package
            verify_package((ROOT/package['path']).parent)
            print('[PASS] 快速版 22 个文件、共享权重、W4、缓存尺度、108 字节输出及 MDLA 端口')
        return
    verify_base(model)


def verify_base(model):
    device = OUT / model / 'device'
    evidence = read(ROOT / 'branches' / model / 'experiments/evidence/converter816.json')
    sums = device / 'SHA256SUMS.txt'
    require(evidence['converter'] == '8.16.0' and sha(sums) == evidence['package_sha256'],
            '板测清单与当前包不匹配 ' + model)
    rows = files(sums)
    require({k for k in rows if k.endswith('.dla')} == TAGS[model], 'DLA 不完整')
    require(rows['main'] == sha(ROOT / 'tools/llm_cmdline_tool-1.9.2/libs/arm64-v8a/main'), 'CLI 入口已改变')
    require(rows['libmtk_llm.so'] == evidence['runtime_sha256'], '分支运行库不匹配')
    for name, digest in rows.items():
        require(sha(device / name) == digest, '文件校验失败 ' + name)
    for name in TAGS[model]:
        require(rows[name] == evidence['graphs'][name]['sha256'], '模型图与实测不匹配 ' + name)
    print(f'[PASS] {model} Converter 8.16.0 / CLI 1.9.2 / {len(rows)} 个文件 / {len(TAGS[model])} 张图')


def assemble(model, src, run):
    # 只接收已经通过板测的文件。其他输入和旧版本部署不写入目标目录。
    qwen = model == QWEN
    label = 'q816' if qwen else 'l816'
    summary = read(run / 'summary.json')
    require(summary['complete'] and summary['sdk'] == '3.4.2' and summary['cli'] == '1.9.2', '板测不完整')
    hashes = files(run / (label + '.sha256'))
    require(hashes == summary[label[0] + '_sources']['816']['files'], '板测来源不一致')
    if qwen:
        paths = [src/'qwen816/stage', src/'cal816/stage', ROOT/'outputs/PrefillRecheck192/artifacts/prefill',
                 ROOT/'outputs/PowerDelta192/artifacts', ROOT/'outputs/Vision192/device/vision1-cal4',
                 ROOT/'artifacts/tuned19/common']
        hashes = {k: v for k, v in hashes.items() if not k.startswith('b1_') and not k.endswith('.rgb')}
    else:
        paths = [src/'lfm816/np8', src/'lfm816/np8/quant/llm', ROOT/'outputs/LFM25/device']
    require({k for k in hashes if k.endswith('.dla')} == TAGS[model], '发布图数不符')
    device = OUT / model / 'device'
    device.mkdir(exist_ok=True, parents=True)
    for name, digest in hashes.items():
        target = device / name
        if not target.exists():
            source = next((d / name for d in paths if (d / name).is_file() and sha(d / name) == digest), None)
            require(source and not target.is_symlink(), '缺少板测文件 ' + name)
            with source.open('rb') as f, target.open('xb') as dest:
                shutil.copyfileobj(f, dest, 1 << 20)
        require(sha(target) == digest, '拒绝覆盖不同的文件 ' + name)
    body = ''.join(f'{hashes[n]}  {n}\n' for n in sorted(hashes))
    sums = device / 'SHA256SUMS.txt'
    if not sums.exists():
        with sums.open('x') as out:
            out.write(body)
    require(sums.read_text() == body, '拒绝覆盖已发布清单')
    print(model, len(hashes), sha(sums), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--variant', choices=CHOICES, default='base')
    p.add_argument('--assemble', nargs=2, type=Path, metavar=('WORK', 'BOARD_RUN'))
    a = p.parse_args()
    if a.assemble:
        require(a.variant=='base', '专用包应从对应构建脚本组装')
        assemble(a.model, *a.assemble)
    else:
        for variant in variants(a.model,a.variant):
            verify(a.model,variant)
