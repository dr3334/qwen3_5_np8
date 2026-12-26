"""只测试 LFM2.5 分支的 SDK 3.4.2 NP8 包，原版 CLI 1.9.2，独立板端目录。"""
from datetime import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/Converter816/lfm2.5'
PACKAGE=OUT/'device'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def check(ok,message):
    if not ok:
        raise ValueError(message)


def new_run(default):
    parent=Path(os.environ.get('NP8_BOARD_OUT',default))
    folder=parent/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial',default='YOUR_ADB_SERIAL')
    a=parser.parse_args()
    folder=new_run(OUT)
    print(folder,flush=True)

    def adb(*args,log=None):
        cmd=[str(ROOT/'tools/platform-tools/adb.exe'),'-s',a.serial,*args]
        r=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,timeout=300)
        text=r.stdout.decode('utf-8',errors='replace').replace('\r','')
        with (folder/'adb.log').open('a') as f:
            f.write(' '.join(args)+'\n'+text+'\n')
        if log:
            (folder/log).write_bytes(r.stdout)
        check(r.returncode==0,'执行失败 '+text[-600:])
        return text.strip()

    sums=PACKAGE/'SHA256SUMS.txt'
    meta=json.loads((ROOT/'branches/lfm2.5/experiments/evidence/converter816.json').read_text())
    check(digest(sums)==meta['package_sha256'], 'LFM 8.16 板测包清单不一致')
    hashes={v:k for k,v in (s.split() for s in sums.read_text().splitlines())}
    check(len(hashes)==20 and (PACKAGE/'version.txt').read_text().strip()=='1.9.2','包版本或条目数异常')
    for key,value in hashes.items():
        check(Path(key).name==key and digest(PACKAGE/key)==value,key+' 校验失败')
    check(hashes['main']==digest(ROOT/'tools/llm_cmdline_tool-1.9.2/libs/arm64-v8a/main'),'main 不符')
    check(hashes['libmtk_llm.so']==digest(Path('/qwen3_5_np8/work/deps/lfm2.5/cli192/libs/arm64-v8a/libmtk_llm.so')),
          '与 LFM 当前分支运行库不一致')
    check(adb('shell','getprop ro.product.model; getprop ro.board.platform').splitlines()==['Titan 1','mt6897'],
          '设备型号不符')
    free=int(adb('shell','df -k /data/local/tmp').splitlines()[-1].split()[3])*1024
    check(free>sum((PACKAGE/p).stat().st_size for p in hashes)+(64<<20),'设备空间不足')
    remote=adb('shell','mktemp -d /data/local/tmp/lfm_base.XXXXXX')
    check(re.fullmatch(r'/data/local/tmp/lfm_base\.[a-zA-Z0-9]{6}',remote),'临时目录异常')
    try:
        win=subprocess.check_output(['wslpath','-w',str(PACKAGE)],text=True).strip()
        adb('push',*[win+'\\'+n for n in [*hashes,sums.name]],remote+'/')
        adb('shell',f'cd {remote} && sha256sum -c SHA256SUMS.txt && chmod u+x main')
        cmd=(f'cd {remote} && LD_LIBRARY_PATH=. ./main config.yaml -i cases.txt '
             '--one-prompt-per-line --read-tokens -m 31 2>&1')
        log=adb('shell',cmd,log='cases.log')
        check('PowerHAL Free' in log and 'NeuroPilot API error' not in log and 'ERROR ' not in log,'CLI 未正常结束')
        inputs=(PACKAGE/'cases.txt').read_text().splitlines()
        responses=re.split(r'=+ Processing the \d+-th input\. =+',log.split('[Average Performance')[0])[1:]
        check(len(inputs)==len(responses)==5,'输入条数异常')
        rows=[]
        for i,(line,s) in enumerate(zip(inputs,responses)):
            n=int(re.search(r'Num prompt tokens: (\d+)',s)[1])
            ids=list(map(int,re.search(r'Generated Tokens: \{([^}]+)\}',s)[1].split(',')))
            check(len(line.split())==n and 1<=len(ids)<=32,'输入或生成长度异常')
            answer=s.split('[Full Response]')[-1].split('Generated Tokens:')[0].strip()
            rows.append(dict(index=i+1,prompt=n,generated=ids,output=answer))
            print(i+1,n,answer,flush=True)
        from bench_fast import REF, get_ids
        check([r['generated'] for r in rows]==get_ids(REF/'cases-A.log'),'基础包五题 ID 差异')
        result=dict(run=folder.name,remote=remote,serial=a.serial,model='LFM2.5-230M',sdk='3.4.2',converter='8.16.0',cli='1.9.2',backend='NP8 W4A16',
                    board='Titan 1 / mt6897',purpose='runtime smoke',main=hashes['main'],library=hashes['libmtk_llm.so'],
                    package=digest(sums),log=digest(folder/'cases.log'),rows=rows)
        (folder/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    finally:
        adb('shell',f'du -sk {remote} || true; rm -r {remote} && test ! -e {remote} && df -k /data/local/tmp',
            log='cleanup.log')
    print('PASS',folder.name,flush=True)


if __name__=='__main__':
    main()
