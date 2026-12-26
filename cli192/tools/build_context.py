"""LFM2.5-230M 长窗口或再校准实验。独立归档，保持原 512c/1024c 成品不变。"""
import argparse
from pathlib import Path
import shutil
import sys

from build_np8_fast import FLAGS, NP, S, PY, T, ports
from shared_np8 import CLI, ROOT, SUMS, check, digest, dump
from stream_job import Experiment, MODEL, STREAM, existing, inventory, read
from context512 import SOURCE_LOCK

ORIG=Path('/qwen3_5_np8/work/cvt-ab-1225-1552/lfm816/np8')
DEFAULT_MODEL=Path('/qwen3_5_np8/models/LFM2.5-230M')


def ctx_source(name):
    if name=='original':
        check(digest(ORIG/'sha256.txt')==SOURCE_LOCK,'原始动态量化文件清单改变')
        lock={p:sha for sha,p in (line.split() for line in (ORIG/'sha256.txt').read_text().splitlines())
              if p.startswith('quant/') and p.endswith('.tflite')}
        check(len(lock)==15 and all(digest(ORIG/p)==h for p,h in lock.items()),'原始 PTQ 源图不符')
        return ORIG/'quant',None
    archive,m=existing(name,'lfm-ptq')
    return archive/'quant',m


def setup(job):
    work=job.work
    job.command('overlay',[sys.executable,ROOT/'environment/overlay.py',ROOT,work,CLI.parent])
    env=dict(PYTHONPATH=str(work/'release-overlay'),LFM_WORK=str(work),LD_LIBRARY_PATH='',HF_HUB_OFFLINE='1',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',MTKCVTR_DISABLE_DELEGATOR='1')
    job.command('version',[PY,ROOT/'environment/check-converter.py'],env,in_work=True)
    return env


def export_graphs(job,env,src,c):
    # 板端编译和主机复查共用同一定形流程，复查后由任务框架回收中间图。
    w=job.work
    job.command('shape',[PY,'-u','-m','mtk_llm_sdk.shape_fixer',src,f'128t{c}c',f'1t{c}c',
                         '--np_compat','8','-o',w/'fixed'],env,in_work=True)
    g=w/'graph'
    job.command('compact',[PY,S/'lfm_fast_graph.py',w,g,'--short','--select','--pick','group','--cache',str(c)],
                env,in_work=True)
    return g


def build(a):
    cfg=read(DEFAULT_MODEL/'config.json')
    c=a.cache
    flags=[x for x in FLAGS if not (a.lts_only and x in ('--gno-exp','--gno-non-4d-tiling'))]
    check('--gno=LTS' in flags,'长窗口实验必须记录 GNO=LTS')
    check(c%128==0 and 128<=c<=cfg['max_position_embeddings'],'超出原位置上限或窗口未对齐')
    src,meta=ctx_source(a.source)
    runtime=existing(a.runtime,'lfm-context') if a.runtime is not None else None
    if runtime:
        check(runtime[1]['cache']==c and runtime[1]['flags']==flags,'CLI 基线容量或编译参数错误')
    with Experiment(MODEL,'lfm-context',['stream'],keep=a.keep,heavy=True) as job:
        w=job.work
        ref=inventory(MODEL,'stream')
        job.data.update(cache=c,source_run=a.source,packages=[ref],origin_max=cfg['max_position_embeddings'],
                        flags=flags,argv=sys.argv,graphs={},ncc_sha256=digest(NP/'bin/ncc-tflite'),
                        quant={p.name:digest(p) for p in sorted((src/'llm').glob('*.tflite'))})
        check(len(job.data['quant'])==15,'动态量化图必须完整')
        env=setup(job)
        def tool(label,program,*argv):
            job.command(label,[NP/'bin'/program,*argv],dict(LD_LIBRARY_PATH=str(NP/'lib')),in_work=True)
            return (job.out/'logs'/(label+'.log')).read_text(errors='replace')
        check('Version: 8.2.31' in tool('ncc','ncc-tflite','--version'),'NCC 版本错误')
        g=export_graphs(job,env,src,c)
        fail=[]
        for k in ('decode','prefill'):
            data=read(g/(k+'.json'))
            dump(job.out/(k+'.json'),data)
            job.data['graphs'][k]=data
            try:
                log=tool(k,'ncc-tflite',*flags,'-d',w/(k+'.orig'),g/(k+'.tflite'))
                check(log.count('has 1 Execution Step(s)')==log.count('Target: MDLA_5_0')==1
                      and log.count('ArgMaxLayer')==2, '非单步 MDLA '+k)
                data['steps']=1
            except ValueError as exc:
                fail.append(str(exc))
            job.save()
        check(not fail,' | '.join(fail))
        device=job.out/'device'
        device.mkdir()
        tool('pair','extract-shared','-e','intersection','-v',
             '-i',','.join(str(w/(k+'.orig')) for k in ('prefill','decode')),
             '-o',','.join(str(device/(k+'.dla')) for k in ('prefill','decode')),'-s',device/'shared.bin')
        for k,t in (('decode',1),('prefill',128)):
            report=tool(k+'-ports','neuronrt','-m','null','-d','-c','0','--use-random-inputs=0',
                        '-a',device/(k+'.dla'))
            job.data['graphs'][k]['ports']=ports(report,(device/'shared.bin').stat().st_size,t,cache=c)
        old=STREAM/'device'
        for n,h in ref['files'].items():
            if n in ('main','libmtk_llm.so','config.yaml','decode.dla','prefill.dla','shared.bin'):
                continue
            if n=='embedding_int16.bin' and meta:
                source=src/'llm/embedding_int16.bin'
                check(source.is_file() and source.stat().st_size==(old/n).stat().st_size,'缺少配套 INT16 embedding')
            else:
                source=old/n
                check(digest(source)==h,'基础包异常 '+n)
            shutil.copyfile(source,device/n)
        cfg=(old/'config.yaml').read_text()
        for key in ('cacheSize','maxTokenLength'):
            check(cfg.count(key+': 1024')==1,'容量字段错误')
            cfg=cfg.replace(key+': 1024',f'{key}: {c}')
        (device/'config.yaml').write_text(cfg)
        if a.runtime:
            # 独立 NDK 编译可能产生不同的 ELF build ID。校准实验直接复用基线二进制。
            base,record=runtime
            prior=read(base/'build.json')
            check(record['cache']==prior['cache']==c and record['versions']==job.data['versions']
                  and prior['files']['config.yaml']==digest(device/'config.yaml')
                  and prior['flags']==flags,'CLI 基线窗口、版本或配置不一致')
            for k in ('decode','prefill'):
                info=job.data['graphs'][k]
                previous=prior['graphs'][k]
                check(info['shape']==previous['shape'] and
                      all(info['ports'][key]==previous['ports'][key] for key in
                          ('inputs','outputs','cache_input_bytes','scores_bytes')),'CLI 接口不同')
            for name in ('main','libmtk_llm.so'):
                source=base/'device'/name
                check(digest(source)==prior['files'][name],'基线运行库指纹错误')
                shutil.copyfile(source,device/name)
            job.data['runtime_run']=a.runtime
        elif c in (512,1024):
            source=ROOT/'outputs'/('LFM816-512' if c==512 else 'LFM816-Stream')/'device'
            prior=inventory(MODEL,'short' if c==512 else 'stream')
            for name in ('main','libmtk_llm.so'):
                check(digest(source/name)==prior['files'][name],'运行库指纹错误')
                shutil.copyfile(source/name,device/name)
        else:
            for opt,name,target in [('entry','main_stream','main'),('shadow','shadow','libmtk_llm.so')]:
                job.command('cli-'+opt,[sys.executable,T/'build_stream.py',opt,'--cache',str(c)],env,in_work=True)
                shutil.copyfile(w/'build'/(name+str(c)+('.so' if opt=='shadow' else '')),device/target)
        check({p.name for p in device.iterdir()}==set(ref['files']),'设备文件集不符')
        hashes={p.name:digest(p) for p in sorted(device.iterdir())}
        (device/SUMS).write_text(''.join(f'{h}  {k}\n' for k,h in hashes.items()))
        info=dict(run=job.run,cache=c,source=a.source,manifest_sha256=digest(device/SUMS),
                  files=hashes,graphs=job.data['graphs'],flags=flags)
        dump(job.out/'build.json',info)
        job.data['package_sha256']=info['manifest_sha256']
        job.checkpoint('compiled',cache=c,package=info['manifest_sha256'])
        print('BUILT',job.run,c,info['manifest_sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=int,required=True)
    parser.add_argument('--source',default='original')
    parser.add_argument('--runtime',help='复用同一容量、图接口及配置的已验证 CLI 二进制')
    parser.add_argument('--keep',action='store_true')
    parser.add_argument('--lts-only',action='store_true',help='保留 --gno=LTS，关闭两个 GNO 附加开关')
    build(parser.parse_args())
