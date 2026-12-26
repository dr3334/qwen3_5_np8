"""独立子图真机测试。需要先编译 probe/g/probe.dla 和 compact_group 运行库。"""
import argparse
import os
from pathlib import Path
import re
import subprocess as sp
from bench_shared import ADB, win
from build_window import NDK
from shared_np8 import TARGET, check, digest

def test(work,serial):
    binary=work/'build/pick_test'
    src=Path(__file__).with_name('lfm_pick_test.cpp')
    pre=work/'build/compact_group/jni/prebuilt'
    lib=work/'build/compact_group/obj/local/arm64-v8a'
    sp.run([NDK/'aarch64-linux-android31-clang++','-O2','-DNDEBUG','-std=c++17','-fPIE','-pie',
            '-fexceptions','-DUSE_USDK_BACKEND','-DDISABLE_LLM_LEFT_PADDING','-DNUM_THREAD_WORKERS=16',
            '-DDIRECT_IO_SHARED_WEIGHTS','-I'+str(pre/'src'),src,'-L'+str(lib),'-Wl,--start-group',
            '-lllm_runtime','-lexecutor','-lbackend','-lllm_helper',pre/'libmtk_cache_eviction.a',
            '-Wl,--end-group','-lcommon','-llog','-landroid','-ldl','-o',binary],check=True)
    def adb(*args):
        proc=sp.run([str(ADB),'-s',serial,*args],stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=90)
        val=proc.stdout.decode(errors='replace').strip()
        print(val,flush=True)
        check(proc.returncode==0,'ADB 失败')
        return val
    check(adb('shell','getprop ro.product.model')=='Titan 1','设备型号不符')
    dest=adb('shell','mktemp -d /data/local/tmp/lfm_pick.XXXXXX')
    check(re.fullmatch(r'/data/local/tmp/lfm_pick\.[A-Za-z0-9]{6}',dest),'临时路径无效')
    try:
        for f in [binary,work/'probe/g/probe.dla',*(TARGET/'device'/n for n in (
                'libc++_shared.so','libcommon.so','libneuron_adapter.8.so'))]:
            adb('push',win(f),dest+'/')
            check(adb('shell','sha256sum '+dest+'/'+f.name).split()[0]==digest(f),'文件不符')
        res=adb('shell',f'cd {dest} && chmod u+x pick_test && LD_LIBRARY_PATH=$PWD taskset f0 ./pick_test 2>&1')
        check('samples=512' in res and ' mismatches=0 ' in res,'分组选择错误')
    finally:
        adb('shell',f'du -sk {dest} && rm -r {dest} && test ! -e {dest} && echo CLEAN')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    test(Path(os.environ['LFM_WORK']),p.parse_args().serial)
