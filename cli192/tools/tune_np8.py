"""复用已核验的 8.16 W4A16 静态图，单独比较 Titan 1 的 NP8 编译参数。"""
import argparse
from pathlib import Path
import shutil
import sys

from stream_job import Experiment, FAST, MODEL, verify, inventory, read
from build_np8_fast import FLAGS, S, PY, NP, ports
from shared_np8 import ROOT, CLI, check, digest, dump

RECIPES = {
    'schedule': [f for f in FLAGS if f!='--stable-linearize'],
    'memory': [f for f in FLAGS if f!='--opt-footprint'],
    'conservative': [f for f in FLAGS if f!='--opt-aggressive'],
    'nosplit': [f for f in FLAGS if f!='--split-16a4w-conv-oc'],
    'bw': FLAGS+['--opt-bw'],
    'reorder': [f for f in FLAGS if f!='--stable-linearize']+['--opt-bw'],
    'speed': [f for f in FLAGS if f not in ('--stable-linearize','--opt-footprint')]+['--opt-bw'],
}
FILES = ('prefill.dla','decode.dla','shared.bin')


def compile_pairs(source, names):
    # 实测需要这些候选文件。由医生工具依据本批编号在验收后统一回收。
    with Experiment(MODEL,'np8-tune',['fast'],keep=True) as job:
        verify(MODEL,'fast')
        orig=read(FAST.parent/'host/build.json')
        check(orig['flags']==FLAGS and digest(NP/'bin/ncc-tflite')==orig['ncc_sha256'],'编译基线变化')
        job.data.update(packages=[inventory(MODEL,'fast')],source_graphs=str(source),candidates={},
                        ncc_sha256=orig['ncc_sha256'])
        work=job.work
        g=work/'graph'
        job.command('overlay',[sys.executable,ROOT/'environment/overlay.py',ROOT,work,CLI.parent])
        env=dict(PYTHONPATH=str(work/'release-overlay'),LD_LIBRARY_PATH='',HF_HUB_OFFLINE='1',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MTKCVTR_DISABLE_DELEGATOR='1')
        job.command('converter',[PY,ROOT/'environment/check-converter.py'],env)
        job.command('fixed',[PY,S/'lfm_fast_graph.py',source,g,'--short','--select','--pick','group'],env,in_work=True)
        for key in ('decode','prefill'):
            ref=orig['graphs']['group'][key]
            meta=read(g/(key+'.json'))
            check(all(meta[k]==ref[k] for k in meta) and digest(g/(key+'.tflite'))==ref['output_sha256'],
                  '重导图或量化数据与发布图不同 '+key)
            shutil.copyfile(g/(key+'.json'),job.out/(key+'.json'))
        def tool(label,program,*argv):
            job.command(label,[NP/'bin'/program,*argv],dict(LD_LIBRARY_PATH=str(NP/'lib')))
            return (job.out/'logs'/(label+'.log')).read_text(errors='replace')

        for tag in names:
            d=work/tag
            d.mkdir()
            info=job.data['candidates'][tag]=dict(flags=RECIPES[tag],accepted=False)
            try:
                for key in ('decode','prefill'):
                    log=tool(tag+'-'+key,'ncc-tflite',*RECIPES[tag],'-d',d/(key+'.orig'),g/(key+'.tflite'))
                    check(log.count('has 1 Execution Step(s)')==log.count('Target: MDLA_5_0')==1
                          and log.count('ArgMaxLayer')==2,tag+' 非预期执行计划')
                tool(tag+'-pair','extract-shared','-e','intersection','-v',
                     '-i',','.join(str(d/(k+'.orig')) for k in ('prefill','decode')),
                     '-o',','.join(str(d/n) for n in FILES[:2]),'-s',d/'shared.bin')
                for k,t in [('decode',1),('prefill',128)]:
                    desc=tool(tag+'-'+k+'-ports','neuronrt','-m','null','-d','-c','0','--use-random-inputs=0',
                              '-a',d/(k+'.dla'))
                    info[k]=ports(desc,(d/'shared.bin').stat().st_size,t)
                info.update(accepted=True,files={n:digest(d/n) for n in FILES})
            except ValueError as err:
                info['reason']=str(err)
                print('REJECT',tag,err,flush=True)
            job.save()
        dump(job.out/'candidates.json',job.data['candidates'])
        check(any(d['accepted'] for d in job.data['candidates'].values()),'没有可上板候选')
        print('CANDIDATES',job.run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('names',nargs='+',choices=RECIPES)
    a=p.parse_args()
    compile_pairs(a.source.resolve(),a.names)
