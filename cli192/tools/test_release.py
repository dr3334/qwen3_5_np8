"""直接启动最终目录中的 main，核对真实文本、长解码和超窗处理。独立板端临时目录。"""
from board_np8 import new_run
from pathlib import Path
import argparse
import json
import re
import subprocess as sp
from bench_shared import ADB, tokens, win
from bench_fast import BASE, OUT
from shared_np8 import CLI, SUMS, STORY, check, digest, dump, verify


def responses(log):
    # 只删除已定义的独立计时行。最终分段不改动真实回答的空格和换行。
    clean=re.sub(r'(?m)^LFM_DECODE steps=\d+ total_ms=[\d.]+ first_ms=[\d.]+\n'
                 r'LFM_FIRST id_us=\d+ print_us=\d+\n','',log)
    return re.findall(r'\[Full Response\]\n(.*?)\n\n\[Latency\]',clean,re.S)


def smoke(path,serial,out_dir=None,reference=BASE,capacity=1024):
    archive=out_dir or OUT
    check(capacity in (512,1024) and (capacity==1024 or reference!=BASE),'512c 需使用流式 1024c 对照')
    decode_steps=895 if capacity==1024 else 384
    if reference != BASE:
        allowed=OUT/'device'
        if reference.resolve()==allowed.resolve():
            from report_fast import verify_package
            _,ref=verify_package(OUT)
        else:
            from stream_job import STREAM,verify_release
            check(capacity==512 and reference.resolve()==(STREAM/'device').resolve(),'基准包未登记')
            ref=verify_release()['files']
    else:
        _,ref=verify()
    lock=(path/SUMS).read_text()
    files={n:h for h,n in (line.split() for line in lock.splitlines())}
    check(set(files)==set(ref)|{'story128.ids'} and all(Path(k).name==k and digest(path/k)==h
          for k,h in files.items()),'设备包损坏')
    cfg=(CLI/'config.fast.yaml').read_text()
    if capacity==512:
        cfg=cfg.replace('cacheSize: 1024','cacheSize: 512').replace('maxTokenLength: 1024','maxTokenLength: 512')
    check((path/'config.yaml').read_text()==cfg and files['story128.ids']==digest(STORY),'配置或样本不匹配')
    folder = new_run(archive)
    print(folder,flush=True)
    def adb(*argv,name=None,code=0):
        p=sp.run([str(ADB),'-s',serial,*argv],stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=180)
        raw=p.stdout.decode(errors='replace').replace('\r','')
        with (folder/'adb.log').open('a') as f:
            f.write(' '.join(argv)+'\n'+(name or raw)+'\n')
        if name:
            (folder/name).write_bytes(p.stdout)
        check(p.returncode==code,'ADB 退出码 '+str(p.returncode)+' '+raw[-400:])
        return raw.strip()
    def sh(cmd,**kw):
        return adb('shell',cmd,**kw)
    check(sh('getprop ro.product.model; getprop ro.board.platform; getprop ro.soc.model').splitlines()
          ==['Titan 1','mt6897','MT8792'],'设备型号不符')
    check(int(sh('df -k /data/local/tmp').splitlines()[-1].split()[3])>800*1024,'板端空间不足')
    remote=sh('mktemp -d /data/local/tmp/lfm_pkg.XXXXXX')
    check(re.fullmatch(r'/data/local/tmp/lfm_pkg\.[a-zA-Z0-9]{6}',remote),'路径异常')
    summary=dict(run=folder.name,release_sha256=digest(path/SUMS),reference_sha256=digest(reference/SUMS),
                 serial=serial,remote=remote)
    def infer(tag,name,cmd,code=0):
        log=sh(f'cd {remote}/{tag} && LD_LIBRARY_PATH=$PWD taskset f0 ./main config.yaml {cmd} 2>&1',
               name=f'{tag}-{name}.log',code=code)
        if not code:
            check('PowerHAL Enable' in log and 'PowerHAL Free' in log and
                  'ERROR ' not in log and 'FATAL' not in log and 'NeuroPilot API error' not in log,'推理出错')
        return log
    try:
        sh(f'cd {remote} && mkdir ref fast')
        for tag,pkg,manifest in [('ref',reference,ref),('fast',path,files)]:
            adb('push',*[win(pkg)+chr(92)+n for n in [*manifest,SUMS]],remote+'/'+tag+'/')
            log=sh(f'cd {remote}/{tag} && chmod u+x main && sha256sum {SUMS} && sha256sum -c {SUMS}',
                   name=tag+'.verify')
            check(log.split()[0]==digest(pkg/SUMS) and log.count(': OK')==len(manifest),'设备包校验失败')
        prompts=folder/'text.txt'
        prompts.write_text('The capital of France is\n2 + 2 =\n法国的首都是\nOnce upon a time\n你好，请用一句话介绍自己。\n')
        extra=folder/'too-long.ids'
        extra.write_text(' '.join((STORY.read_text().split()*9)[:capacity+1])+'\n')
        chat=folder/'chat.txt'
        chat.write_text('<|startoftext|><|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n')
        for p in (prompts,extra,chat):
            adb('push',win(p),remote+'/')
            check(sh(f'sha256sum {remote}/{p.name}').split()[0]==digest(p),'输入有误')
        raw=[]
        for tag in ['ref','fast']:
            log=infer(tag,'text','-i ../text.txt --one-prompt-per-line -m 31')
            texts=responses(log)
            lengths=list(map(int,re.findall(r'Num prompt tokens: (\d+)',log)))
            check(len(texts)==len(lengths)==5,'文本输出缺失')
            raw.append((lengths,texts))
        summary.update(text_lengths=raw[0][0],text_equal=sum(a==b for a,b in zip(raw[0][1],raw[1][1])))
        check(raw[0]==raw[1],'实际文本回答有差异')
        replies=[]
        for tag in ['ref','fast']:
            log=infer(tag,'chat','-i ../chat.txt -m 31')
            response=responses(log)
            check(len(response)==1,'带模板回答缺失')
            replies.append(response[0])
        summary.update(chat_equal=replies[0]==replies[1],chat_answer=replies[1])
        check(summary['chat_equal'],'带模板的回答不一致')
        a=infer('ref','long',f'-i ../fast/story128.ids --read-tokens -m {decode_steps}')
        b=infer('fast','long',f'-i story128.ids --read-tokens -m {decode_steps}')
        check(len(tokens(a))==1 and len(tokens(a)[0])==decode_steps+1 and
              tokens(a)==tokens(b),'长解码输出不同或长度不符')
        for tag,log in [('ref',a),('fast',b)]:
            summary[tag]=dict(steps=len(tokens(log)[0])-1,
                decode_tps=float(re.search(r'Generative Mode:\s+([\d.]+)',log)[1]))
        invalid=infer('fast','invalid','-i ../too-long.ids --read-tokens -m 1',code=2)
        check(f'expected 1..{capacity} input tokens' in invalid and 'FATAL' not in invalid,'超长输入未按预期拒绝')
        summary.update(long_equal=True)
        summary[f'rejected_{capacity+1}']=True
        dump(folder/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        sh(f'du -sk {remote} || true; rm -r {remote} && test ! -e {remote} && df -k /data/local/tmp',name='cleanup.log')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--path',type=Path,default=OUT/'device')
    p.add_argument('--reference',type=Path,default=BASE)
    p.add_argument('--out',type=Path)
    p.add_argument('--capacity',type=int,choices=[512,1024],default=1024)
    a=p.parse_args()
    smoke(a.path.resolve(),a.serial,a.out,a.reference,a.capacity)
