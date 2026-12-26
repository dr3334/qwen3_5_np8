"""WSL 中准备单图或文本，运行 SDK 主机检查或 Titan 1 原版 CLI 1.9.2。"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from tokenizers import Tokenizer
from metrics import check, parse, save

S = Path(__file__).resolve().parent
ROOT = S.parents[3]
E = ROOT / 'outputs/Vision192'
CASES = E / 'cases'
RELEASE816 = ROOT/'outputs/Converter816/qwen3.5-dense'
QUESTION = 'Is the photo of a dog or a person? Answer with a single word: dog or person.'
TEXT = 'Read the notes below and then write a detailed English paragraph about the photo.' + ' note'*25 + ' Give at least three full sentences with concrete details.'


def encode(tokenizer, prompt, image):
    check(prompt.strip() and '<|' not in prompt and '<think>' not in prompt and '</think>' not in prompt,
          '请输入普通文字，不要手动插入控制符')
    visual = '<|vision_start|>' + '<|image_pad|>'*64 + '<|vision_end|>' if image else ''
    chat = '<|im_start|>user\n' + visual + prompt + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    ids = tokenizer.encode(chat, add_special_tokens=False).ids
    check(ids.count(248056) == (64 if image else 0) and 0 <= min(ids) <= max(ids) < 248070, '词表或图像占位异常')
    return ids


def preprocess_image(image, target=None):
    """主机 JPEG/PNG 解码和缩放。固定 RGB 只校验原图来源，不计主机耗时。"""
    from PIL import Image
    begin = time.perf_counter()
    with Image.open(image) as photo:
        width, height = photo.size
        decoded = photo.convert('RGB')
        start_resize = time.perf_counter()
        rgb = decoded.resize((256, 256), Image.Resampling.BICUBIC)
        start_write = time.perf_counter()
        pixels = rgb.tobytes()
        if target is not None:
            target.write_bytes(pixels)
    end = time.perf_counter()
    timed = target is not None
    return dict(source_name=image.name, source_width=width, source_height=height,
                source_pixels=width*height, source_sha256=digest(image),
                resize_filter='bicubic', rgb_sha256=hashlib.sha256(pixels).hexdigest(),
                host_decode_rgb_ms=(start_resize-begin)*1000 if timed else None,
                host_resize_ms=(start_write-start_resize)*1000 if timed else None,
                host_pack_write_ms=(end-start_write)*1000 if timed else None,
                host_image_to_rgb_ms=(end-begin)*1000 if timed else None)


def prepare(tokenizer, prompt, image, steps, folder):
    begin = time.perf_counter()
    ids = encode(tokenizer, prompt, image is not None)
    check(0 <= steps <= 1024-len(ids), f'上下文超限，输入 {len(ids)}，计划 Decode {steps}，容量 1024')
    (folder/'prompt.ids').write_text(' '.join(map(str, ids)))
    encode_ms = (time.perf_counter()-begin)*1000
    info = dict(prompt_tokens=len(ids), image_tokens=64 if image else 0, steps=steps,
                host_tokenize_and_write_ms=encode_ms, host_image_to_rgb_ms=0)
    if image:
        info.update(preprocess_image(image,folder/'image.rgb'))
        info.update(input_width=256, input_height=256, input_pixels=65536, rgb_bytes=196608)
    return info


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        # WSL 跨盘读大模型时控制单次分配，避免并行跑解释器时卷映射临时内存不足。
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def verify_816(mode, folder):
    """核实实际板测清单。纯文本不读取或上传视觉 DLA。"""
    package = Path(os.getenv('Q35_DEVICE_816', RELEASE816/'device'))
    sums = package/'SHA256SUMS.txt'
    evidence = json.loads((ROOT/'branches/qwen3.5-dense/experiments/evidence/converter816.json').read_text())
    check(digest(sums) == evidence['package_sha256'], '8.16 实测清单不一致')
    files = {}
    for row in sums.read_text().splitlines():
        h, name = row.split()
        if mode == 'off' and name in ('vision.graphs', 'vgroup14_0.dla'):
            continue
        check(Path(name).name == name and name not in ('.', '..') and name not in files
              and digest(package/name) == h, '8.16 文件校验失败 '+name)
        files[name] = (package/name, h)
    check(sum(k.endswith('.dla') for k in files) == 2 + int(mode=='on'), '8.16 图数量不符')
    manifest = folder/'package.sha256'
    manifest.write_text(''.join(f'{h}  {name}\n' for name,(_,h) in files.items()))
    return files, manifest


def verify_package(mode, profile, precision, folder):
    suffix = '' if precision == 'w8' else '-'+precision
    if mode == 'off':
        suffix = next((s for s in ('-text', '-w4', '-cal4', '', '-mix')
                       if (E/'results'/f'package{s}.json').exists() and
                       json.loads((E/'results'/f'package{s}.json').read_text())['text']['sha256']
                       == digest(E/'device/text/SHA256SUMS.txt')), '-text')
    index = json.loads((E/'results'/f'package{suffix}.json').read_text())
    groups = ['text'] + ([f'vision{profile}{suffix}'] if mode == 'on' else [])
    files = {}
    for group in groups:
        d = E/'device'/group
        src = d/'SHA256SUMS.txt'
        check(digest(src) == index[group]['sha256'], '清单哈希不一致 '+group)
        lines = src.read_text().splitlines()
        check(len(lines) == index[group]['files'], '清单文件数异常')
        for line in lines:
            h, name = line.split()
            check(re.fullmatch(r'[\w.+-]+',name) and name not in files and name not in ('.','..'), '非法文件名或重复资源')
            check(digest(d/name) == h, '设备包校验失败 '+name)
            files[name] = (d/name, h)
    check(sum(k.endswith('.dla') for k in files) == 38 + (profile if mode == 'on' else 0), '图数异常')
    check(files['main'][1] == '277c267623f3443bdd7d53663faa0d344f6766680e7c353d85ad7740591f4580', 'CLI main 与 1.9.2 不符')
    manifest = folder/'package.sha256'
    manifest.write_text(''.join(f'{h}  {name}\n' for name, (_, h) in files.items()))
    return files, manifest


class Titan:
    def __init__(self, serial, folder):
        self.cmd = [str(ROOT/'tools/platform-tools/adb.exe'), '-s', serial]
        self.folder = folder
        self.remote = '/data/local/tmp/q35_192_' + folder.name
        self.log = folder/'adb.log'
        self.image_info = {}

    def adb(self, *args, raw=None):
        cmd = [*self.cmd, *map(str, args)]
        with self.log.open('a') as dst:
            dst.write(' '.join(map(str, args)) + '\n')
        if raw:
            # 大图首发或驱动超时时也保留原始进度，避免把中断的请求纳入汇总。
            with raw.open('xb') as stream:
                proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
            data = raw.read_bytes()
        else:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
            data = proc.stdout
        output = data.decode('utf-8', errors='replace').replace('\r','')
        with self.log.open('a') as dst:
            dst.write(output + '\n')
        check(proc.returncode == 0, f'ADB 返回 {proc.returncode}，详见 {self.log}\n' + output[-850:])
        return output.strip()

    def push(self, sources):
        # adb.exe 从 Windows 读取文件，所有上传内容都在 D 盘项目下。
        paths = [str(Path(p).resolve().relative_to(ROOT)).replace('/', '\\') for p in sources]
        root = subprocess.check_output(['wslpath','-w',str(ROOT)], text=True).strip()
        self.adb('push', *[root+'\\'+p for p in paths], self.remote+'/')

    def base_manifest(self, base_run):
        return E/'runs'/base_run/'package.sha256'

    def device_files(self, mode, profile, precision):
        return verify_package(mode, profile, precision, self.folder)

    def deploy(self, mode, profile, precision, base_run=None):
        check(self.adb('get-state') == 'device', 'ADB 设备未授权')
        check(self.adb('shell','getprop ro.board.platform') == 'mt6897', '设备平台不符')
        files, sums = self.device_files(mode, profile, precision)
        # 复测使用新目录。仅复用完全同哈希的已部署文件，CLI 和各模式仍逐项校验。
        shared = []
        if base_run:
            check(re.fullmatch(r'\d{8}_\d{6}_\d{6}', base_run), '无效的原始运行目录名')
            base = '/data/local/tmp/q35_192_' + base_run
            old = self.base_manifest(base_run)
            check(old.is_file() and base != self.remote, '请指定已有完整部署的运行目录')
            sha = self.adb('shell', f'test -d {base} && test ! -L {base} && sha256sum {base}/package.sha256')
            check(sha.split()[0] == digest(old), '板端部署清单与本机记录不符')
            pairs = set(old.read_text().splitlines())
            shared = [k for k, (_, h) in files.items() if f'{h}  {k}' in pairs]
            check(all(k in shared for k, (p,h) in files.items()
                      if p.parent.name=='text' and k!='libmtk_llm.so'), '语言图、词表或 CLI 1.9.2 版本不一致')
            # ADB 重连后执行用户可能变化。始终为当前用户上传独立 main，不改源文件权限。
            shared.remove('main')
            if 'main_power' in shared:
                shared.remove('main_power')
        upload = [p for k,(p,h) in files.items() if k not in shared]
        storage = self.adb('shell','df -k /data/local/tmp').splitlines()[-1].split()
        check(int(storage[3])*1024 > sum(p.stat().st_size for p in upload)+64*2**20, '设备空间不足')
        self.adb('shell', 'mkdir '+self.remote)
        if shared:
            self.adb('shell', f'cd {self.remote} && for f in {" ".join(shared)}; do ln -s {base}/$f "$f" || exit 1; done')
        self.push(upload+[sums])
        self.adb('shell',f'cd {self.remote} && sha256sum -c package.sha256 && chmod u+x main && test -x main')
        print('设备独立目录', self.remote, flush=True)

    def command(self, env, ids, steps):
        return f'cd {self.remote} && {env} ./main qwen35.yaml -i {ids.name} --one-prompt-per-line --read-tokens -m {steps} 2>&1'

    def parse_result(self, raw, label, mode, profile, warmup):
        return parse(raw,label,mode,profile,warmup)

    def run(self, label, mode, profile, steps, prompts, images, warmup, tokenizer, precision, dump=False):
        f = self.folder
        check(len(images) == (len(prompts) if mode=='on' else 0), '图片数量错误')
        ids = f/(label+'.ids')
        # 在输出多行输入之前读取每条记录，避免复用同名输入路径时把四轮误计作一轮。
        records = [list(map(int,p.read_text().split())) for p in prompts]
        ids.write_text(''.join(' '.join(map(str,r))+'\n' for r in records))
        check(all(0<len(v)<=1024-steps and v.count(248056)==(64 if images else 0) for v in records),
              '输入长度或图像数异常')
        files = [ids]
        env = 'LD_LIBRARY_PATH=. Q35_VISION='+mode
        if images:
            listing = f/(label+'.list')
            listing.write_text(''.join(p.name+'\n' for p in images))
            files += [listing] + list(dict.fromkeys(images))
            env += f' Q35_IMAGE_LIST={listing.name} Q35_VISION_MANIFEST=vision{profile if profile!=1 else ""}.graphs'
        if dump:
            check(len(prompts)==1 and re.fullmatch('[a-z0-9_]+',label), '诊断仅支持单请求')
            env += f' Q35_DUMP_LOGITS={label}.logits'
            if images:
                env += f' Q35_DUMP_VIS={label}.vis'
        sums = f/(label+'.sha256')
        sums.write_text(''.join(f'{digest(p)}  {p.name}\n' for p in files))
        self.push(files+[sums])
        self.adb('shell',f'cd {self.remote} && sha256sum -c {sums.name}')
        cmd = self.command(env,ids,steps)
        raw = self.adb('shell',cmd,raw=f/(label+'.log'))
        rows = self.parse_result(raw,label,mode,profile,warmup)
        check(len(rows)==len(prompts), '输出轮数异常')
        for i,(row, expected) in enumerate(zip(rows, records)):
            if images:
                path = images[i]
                if path not in self.image_info and path.parent==CASES and path.stem in ('dog','portrait'):
                    source = E/'images'/(path.stem+'.jpg')
                    if source.is_file():
                        self.image_info[path]=preprocess_image(source)
                if path in self.image_info:
                    info=self.image_info[path]
                    check(digest(path)==info['rgb_sha256'],'原图与实际 RGB 不匹配')
                    row.update({k:v for k,v in info.items() if k.startswith(('source_','host_','rgb_sha','resize_'))})
            check(row['prompt']==len(expected) and row['decode']<=steps, 'CLI 长度与请求不符')
            row['output'] = tokenizer.decode(row['generated'],skip_special_tokens=True)
            row['vision_precision'] = precision if images else 'off'
        if dump:
            names = [f'{label}.logits.{i}' for i in range(len(rows[0]['generated']))]
            if images:
                names += [label+'.vis']
            win = subprocess.check_output(['wslpath','-w',str(f)], text=True).strip()
            self.adb('pull', *[self.remote+'/'+name for name in names], win)
            sums = self.adb('shell', f'cd {self.remote} && sha256sum ' + ' '.join(names))
            check([s.split()[0] for s in sums.splitlines()] == [digest(f/name) for name in names], '诊断文件不一致')
            rows[0]['diagnostic_only'] = True
        medians = save(rows,f/label)
        print(label, list(dict.fromkeys(r['output'] for r in rows)), json.dumps(medians), flush=True)
        return rows


def execute():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['prepare','host','device'],default='prepare')
    p.add_argument('--vision',choices=['on','off'],default='off')
    p.add_argument('--profile',type=int,choices=[1,4,14],default=1)
    p.add_argument('--precision',choices=['w4','w8','mix','cal4'])
    p.add_argument('--legacy',action='store_true',help='显式回放原 19 图归档包')
    p.add_argument('--image',type=Path)
    p.add_argument('--prompt',default=QUESTION)
    p.add_argument('--steps',type=int,default=8,help='原版 main -m 参数，首个 ID 后的最大步数')
    p.add_argument('--suite',action='store_true',help='设备回归与 128+32 测速')
    p.add_argument('--verify-package',action='store_true')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--base-run',help='复用已上传的同哈希文件，填原始 runs 时间目录名，依然创建独立目录')
    args=p.parse_args()
    on=args.vision=='on'
    current = not args.legacy and args.backend!='host' and args.profile==1 and args.precision in (None,'cal4')
    args.precision = args.precision or ('cal4' if current else 'w4')
    check(not args.suite or (args.backend=='device' and args.image is None),'suite 仅使用内置设备样例')
    if not args.suite:
        check(bool(args.image)==on, 'on 需指定 --image，off 请去掉图片')
    folder=(RELEASE816 if current else E)/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    print('结果目录',folder,flush=True)
    tokenizer=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
    if not args.suite:
        info=prepare(tokenizer,args.prompt,args.image,args.steps,folder)
        (folder/'request.json').write_text(json.dumps(dict(**info,vision=args.vision,
             precision=args.precision,profile=args.profile,backend=args.backend),indent=2))
        print(info,flush=True)
    if args.verify_package:
        files, sums=(verify_816(args.vision,folder) if current else
                     verify_package(args.vision,args.profile,args.precision,folder))
        print('SHA256 OK',len(files),sums,flush=True)
    if args.backend=='prepare':
        return
    if args.backend=='host':
        dst=folder/'host.json'
        cmd=['bash','-ec','source "$1/env.sh"; shift; exec "$PY" -u "$S/host.py" "$@"',
             'q35',str(S),'--mode','request','--steps',str(args.steps),'--profile',str(args.profile),
             '--ids',str(folder/'prompt.ids'),'--out',str(dst)]
        if on:
            cmd+=['--rgb',str(folder/'image.rgb')]
        with (folder/'host.log').open('wb') as log:
            subprocess.run(cmd,env=dict(os.environ,VISION_PRECISION=args.precision),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        row=json.loads(dst.read_text())[0]
        print('SDK 主机结果',tokenizer.decode(row['generated'],skip_special_tokens=True),row)
        return
    if current:
        # 复用单图验证过的状态回绑和解析逻辑，交互入口使用原版 1.9.2 main。
        from bench_delta import Experiment
        os.environ.setdefault('Q35_DEVICE_816', str(RELEASE816/'device'))
        os.environ.setdefault('Q35_BENCH_OUT', str(RELEASE816))
        titan=Experiment(args.serial,folder,1,'swap','tile')
        titan.prefill,titan.duration=1,0
        print('Converter 8.16.0 / 1+1 / CLI 1.9.2 main', flush=True)
    else:
        print('历史 19 图包', flush=True)
        titan=Titan(args.serial,folder)
    if on and not args.suite:
        titan.image_info[folder/'image.rgb']=info
    titan.deploy(args.vision,args.profile,args.precision,args.base_run)
    def run(label,mode,steps,prompts,images,warmup=0):
        return titan.run(label,mode,args.profile,steps,prompts,images,warmup,tokenizer,args.precision)
    if not args.suite:
        run('request',args.vision,args.steps,[folder/'prompt.ids'],[folder/'image.rgb'] if on else [])
        return
    results={}
    if on:
        # 同一进程同一问题，换图并再次输入第一张以检查 reset。
        dog=CASES/'dog.rgb'
        rows=run('classify','on',4,[CASES/'class_dog.ids']*3,[dog,CASES/'portrait.rgb',dog])
        results['classification']=[r['output'].strip().lower() for r in rows]
        results['reset_match']=rows[0]['generated']==rows[2]['generated']
    run('text128','off',32,[CASES/'text128.ids']*4,[],1)
    if on:
        run('image128','on',32,[CASES/'image128.ids']*4,[dog]*4,1)
        # 去掉图像的同文对照，保留真实有效长度。
        off=folder/'same_text_input.ids'
        off.write_text(' '.join(map(str,encode(tokenizer,TEXT,False))))
        check(encode(tokenizer,TEXT,True)==list(map(int,(CASES/'image128.ids').read_text().split())), '同文不符')
        run('same_text','off',32,[off]*4,[],1)
        run('boundary1016','on',8,[CASES/'boundary1016.ids'],[dog])
        (folder/'acceptance.json').write_text(json.dumps(results,indent=2))
        check(results['reset_match'] and results['classification']==['dog','person','dog'],'图像对照未通过，详见日志')


if __name__=='__main__':
    try:
        execute()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
