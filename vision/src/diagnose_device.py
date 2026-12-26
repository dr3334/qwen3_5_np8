"""真机专项诊断。计时对照和逐层 DMA 导出均不并入正式性能数据。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

from bench_device import environment
from run import CASES, E, Titan, check, digest, parse, save


def upload(d, paths):
    sums = d.folder/'inputs.sha256'
    sums.write_text(''.join(f'{digest(p)}  {p.name}\n' for p in paths))
    d.push(paths+[sums])
    d.adb('shell',f'cd {d.remote} && sha256sum -c {sums.name}')


def window(d):
    ids = d.folder/'paired.ids'
    ids.write_text((CASES.joinpath('text128.ids').read_text().strip()+'\n')*4)
    upload(d,[ids])
    data = []
    expected = None
    # 原版 main 先创建 ScopePerformancer，再打开输入流。两组走相同的 pipe。
    # ABBA 对照不改任何设备策略。前置等待发生在加载和 CLI 计时阶段之前。
    for i,delay in enumerate([0,33,33,0],1):
        tag = f'w{i}_wait{delay}'
        start = environment(d)
        cmd = (f'cd {d.remote} && (sleep {delay}; cat paired.ids) | '
               'LD_LIBRARY_PATH=. Q35_VISION=off ./main qwen35.yaml '
               '-i /proc/self/fd/0 --one-prompt-per-line --read-tokens -m 32 2>&1')
        raw = d.adb('shell',cmd,raw=d.folder/(tag+'.log'))
        end = environment(d)
        rows = parse(raw,tag,'off',0,1)
        expected = expected or rows[0]['generated']
        check(len(rows)==4 and all(r['prompt']==128 and r['decode']==32 and
              r['generated']==expected for r in rows),'对照输入或输出不一致')
        check(end['uptime_s']-start['uptime_s']>delay,'延迟异常')
        medians = save(rows,d.folder/tag)
        data.append(dict(label=tag,delay_s=delay,median=medians,start=start,end=end,
                         log_sha256=digest(d.folder/(tag+'.log'))))
        print(tag,medians,flush=True)
    return data


def stages(d):
    pics = ['dog','portrait']
    upload(d,[CASES/'class_dog.ids']+[CASES/(p+'.rgb') for p in pics])
    manifest = E/'device/vision14/vision14.graphs'
    keys = ['pixels']+[line.split()[0] for line in manifest.read_text().splitlines()]
    check(len(keys)==15,'要求 14 段')
    win = subprocess.check_output(['wslpath','-w',str(d.folder)],text=True).strip()
    data = []
    for pic in pics:
        cmd = (f'cd {d.remote} && LD_LIBRARY_PATH=. Q35_VISION=on Q35_IMAGE={pic}.rgb '
               f'Q35_DUMP_STAGES={pic} Q35_VISION_MANIFEST=vision14.graphs '
               './main qwen35.yaml -i class_dog.ids --read-tokens -m 1 2>&1')
        raw = d.adb('shell',cmd,raw=d.folder/(pic+'.log'))
        row, = parse(raw,pic,'on',14,0)
        names = [pic+'.'+k for k in keys]
        d.adb('pull',*[d.remote+'/'+k for k in names],win)
        hashes = d.adb('shell',f'cd {d.remote} && sha256sum ' + ' '.join(names))
        check([s.split()[0] for s in hashes.splitlines()]==[digest(d.folder/k) for k in names],
              '分段文件校验失败')
        data.append(dict(image=pic,generated=row['generated'],files=hashes.splitlines()))
        print(pic,row['generated'],flush=True)
    check([r['generated'][0] for r in data]==[17907,8716],'分类异常')
    return data


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['window','stages'])
    p.add_argument('--base-run')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    a = p.parse_args()
    folder = E/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    print('诊断目录',folder,flush=True)
    d = Titan(a.serial,folder)
    d.deploy('on' if a.mode=='stages' else 'off',14,'w8',a.base_run)
    contents = stages(d) if a.mode=='stages' else window(d)
    (folder/(a.mode+'.json')).write_text(json.dumps(contents,indent=2)+'\n')
    print('PASS',a.mode,folder.name,flush=True)
