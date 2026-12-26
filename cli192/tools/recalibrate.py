"""在独立工作区中生成真实浮点校准批次，核验后交给 SDK 3.4.2 的 Converter 8.16。"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from build_context import DEFAULT_MODEL, MODEL, PY, S, Experiment, check, digest, dump, read, setup
from shared_np8 import ROOT
from host_resources import estimate_ptq, snapshot, check_budget
from runs import history, verified
from experiment import WORK, MARKER, locations, work_lock
from archive import sha

CORPUS=ROOT/'artifacts/lfm2.5/corpus'


def prepare(job,window=1024):
    w=job.work
    cfg=read(S/'lfm25_eval.json')
    orig=read(DEFAULT_MODEL/'config.json')
    for k in ('vocab_size','layer_types','num_hidden_layers','conv_L_cache','hidden_size',
              'num_attention_heads','num_key_value_heads','bos_token_id','eos_token_id','pad_token_id'):
        check(cfg[k]==orig[k], '结构变化 '+k)
    check(cfg['rope_theta']==orig['rope_parameters']['rope_theta'],'RoPE 参数变化')
    cfg['weight_dir']=str(DEFAULT_MODEL)
    check(window in (1024,2048) and window<=orig['max_position_embeddings'],'浮点校准窗口越界')
    cfg['max_position_embeddings']=window
    config=w/'lfm25_eval.json'
    dump(config,cfg)
    for name in ('model.safetensors','embedding_fp16.bin','tokenizer.json','tokenizer_config.json'):
        (w/name).symlink_to(DEFAULT_MODEL/name)
    for name,h in job.data['registered_weights'].items():
        check(digest(DEFAULT_MODEL/Path(name).name)==h,'权重版本不符 '+name)
    shutil.copyfile(config,job.out/config.name)
    return config


def validate(folder,examples,job,window=1024):
    import numpy as np
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    lens=[]
    state={}
    for i,pair in enumerate(examples):
        expected=tok.encode(pair['text']+pair['label'],add_special_tokens=False).ids
        check(expected[0]==1 and expected.count(1)==1 and 3<=len(expected)<=window,'输入异常')
        for layer in range(15):
            seq=[]
            for phase in range(2):
                path=folder/'llm'/f'chunk_{layer}'/f'batch-{2*i+phase:04d}.npz'
                with np.load(path,allow_pickle=False) as a:
                    ids=a['input_tokens'].ravel().tolist()
                    seq.extend(ids)
                    check(len(ids)==(1 if phase else len(expected)-1),f'分批异常 {i}/{layer}/{phase} {len(ids)} {len(expected)} {ids[:12]}')
                    if i in (0,len(examples)-1) or (phase and layer in (0,2,14)):
                        h=a['hidden_states' if layer==14 else 'inputs_embeds']
                        check(h.shape==(1,len(ids),1024) and np.isfinite(h).all(),'激活异常')
                        if layer<14 and phase:
                            for side in ('past_keys','past_values'):
                                x=a[side]
                                check(np.isfinite(x).all() and np.any(x[:,:,-2:]),'末两帧缓存缺失')
                                if i==0:
                                    state[f'{layer}_{side}']=[list(x.shape),float(np.linalg.norm(x[:,:,-2:]))]
            check(seq==expected,f'第 {i}/{layer} 条与原始分词不一致 {seq[:15]} / {expected[:15]}')
        lens.append(len(expected))
    count=len(list(folder.glob('llm/chunk_*/batch-*.npz')))
    check(count==30*len(examples),'校准文件数异常')
    data=dict(examples=len(lens),batches=2*len(lens),files=count,tokens=sum(lens),lengths=lens,
              min=min(lens),max=max(lens),decode_cache=state,verified_token_sequences=len(lens)*15,
              bytes=sum(p.stat().st_size for p in folder.rglob('*.npz')))
    dump(job.out/'calibration.json',data)
    print('VERIFIED',count,'NPZ',sum(lens),'tokens',min(lens),max(lens),flush=True)
    return data


def calibration_hashes(folder):
    check(folder.is_dir() and folder.resolve()==folder,'缺少校准目录或存在重定向')
    result={}
    for p in sorted(folder.rglob('*')):
        check(not p.is_symlink() and (p.is_dir() or p.is_file()),'校准目录包含非常规文件')
        if p.is_file():
            result[str(p.relative_to(folder))]=sha(p)
    check(result,'没有校准文件')
    return result


def resume_source(a):
    # 冒烟测试只能复用冒烟样本，无权作为完整 PTQ 的输入。
    kind='lfm-calibration-smoke' if a.smoke else 'lfm-ptq'
    folder,m=verified(MODEL,a.resume_calibration,kind,states=('passed','failed','cancelled'))
    _,work=locations(MODEL,m['run'])
    check('calibrated' in m.get('stages',{}) and 'calibration-files.json' in m['artifacts']
          and work.is_dir() and (work/'calib').is_dir(),'缺少已验证的校准批次，可能已回收，需重新采集')
    check(a.size in (None,m['calibration']['examples']) and
          (not a.long_calibration or m['calibration_window']==2048) and
          (not a.weight_optimization or 'hessian' in m['arm']),'显式参数与原校准记录冲突')
    a.size=m['calibration']['examples']
    a.long_calibration=m['calibration_window']==2048
    a.weight_optimization='hessian' if 'hessian' in m['arm'] else None
    return folder,m,work,sha(folder/'manifest.json')


def copy_calibration(source,cal,expected):
    check(cal.parent.resolve()==cal.parent and cal.parent.is_dir() and not cal.exists()
          and not cal.is_symlink() and not cal.is_relative_to(source),'恢复目标必须为独立的新目录')
    check(calibration_hashes(source)==expected,'原校准批次指纹不符')
    needed=sum((source/name).stat().st_size for name in expected)
    space=snapshot(cal.parent)
    check(min(space['drive_free_bytes'],space['wsl_free_bytes'])>needed,'校准副本空间不足')
    shutil.copytree(source,cal,symlinks=True)
    check(calibration_hashes(cal)==expected,'校准副本发生变化')


def restore(job,previous,cal):
    folder,m,work,pin=previous
    keys=('registered_weights','precision_sha256','inputs_sha256','tokenizer_sha256',
          'calibration_window','arm','versions','calibration_source_sha256')
    check(all(m[k]==job.data[k] for k in keys) and
          sha(job.out/'lfm25_eval.json')==m['artifacts']['lfm25_eval.json'],'校准输入、模型、工具或配置改变')
    with work_lock(work):
        marker=work/MARKER
        check(not marker.is_symlink() and marker.read_text()==m['owner'],'校准目录归属不符')
        index=folder/'calibration-files.json'
        check(sha(folder/'manifest.json')==pin and sha(index)==m['artifacts'][index.name],
              '等待期间来源清单变化')
        expected=read(index)
        # SDK 在新工作区读取独立副本。原任务和失败日志保持只读。
        copy_calibration(work/'calib',cal,expected)
    job.data.update(recovered_from=m['run'],source_manifest_sha256=pin,
                    recovery='calibration')
    return expected


def run(a):
    previous=resume_source(a) if a.resume_calibration is not None else None
    a.size=a.size or 256
    arm='_'.join(filter(None,['long' if a.long_calibration else '',a.weight_optimization]))
    check(not a.smoke or (not a.plan and a.budget_minutes is None),'冒烟测试不使用完整 PTQ 时间预算')
    plan={} if a.smoke else estimate_ptq(history(MODEL,'lfm-ptq'),a.size,arm,a.budget_minutes)
    if plan:
        point=snapshot(WORK)
        print(json.dumps(dict(plan=plan,host=point),ensure_ascii=False,allow_nan=False,indent=2),flush=True)
        check_budget(plan,point)
        if a.plan:
            return
    with Experiment(MODEL,'lfm-calibration-smoke' if a.smoke else 'lfm-ptq',['mix'],keep=a.keep,
                    heavy=True,plan=plan) as job:
        w=job.work
        env=setup(job)
        env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false')
        job.data['threads']={k:env[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}
        window=2048 if a.long_calibration else 1024
        job.data['calibration_window']=window
        # 同时锁定来源脚本与 SDK 模型补丁，避免混用不同实现采集的中间值。
        job.data['calibration_source_sha256']={str(p.relative_to(S.parent)):sha(p) for p in
                [S/'lfm_corpus.py',S/'lfm25_eval.json',*sorted((S.parent/'mtk_llm_sdk').rglob('*.py'))]}
        config=prepare(job,window)
        prompts=job.out/'mix.jsonl'
        if a.smoke:
            prompts.write_text(''.join(json.dumps(dict(text='<|startoftext|><|im_start|>user\n'+q+
                '<|im_end|>\n<|im_start|>assistant\n',label=y),ensure_ascii=False)+'\n'
                for q,y in [('一周有几天？','七天。'),('List two kinds of fruit.','Apples and oranges.'),
                            ('Read the following sequence.\n'+' '.join(str(i%10) for i in range(425)),'Done.')]))
        else:
            opts=['--long-calibration'] if a.long_calibration else []
            job.command('generate',[sys.executable,S/'lfm_corpus.py',CORPUS,job.out,'--size',str(a.size),*opts],in_work=True)
        rows=[json.loads(l) for l in prompts.read_text().splitlines()]
        check(a.smoke or len(rows)==a.size,'校准集不完整')
        count=2*len(rows)
        job.data.update(precision_sha256=digest(S/'w4a16.json'),inputs_sha256=digest(prompts),
                        tokenizer_sha256=digest(w/'tokenizer.json'),argv=sys.argv)
        job.data['arm']=arm
        cal=w/'calib'
        if previous:
            expected=restore(job,previous,cal)
        else:
            job.command('calibrate',[PY,'-u','-m','mtk_llm_sdk.make_ptq_calibration_dataset','converter',
                                      config,prompts,'--bos_mode','skip','-b',str(count),'-o',cal],env,in_work=True)
        job.data['calibration']=validate(cal,rows,job,window)
        hashes=expected if previous else calibration_hashes(cal)
        if previous:
            check(job.data['calibration']==previous[1]['calibration'],'校准统计发生变化')
        dump(job.out/'calibration-files.json',hashes)
        job.checkpoint('calibrated',examples=len(rows),batches=count,reused=bool(previous))
        if a.smoke:
            return
        output=w/'quant'
        opt=['--weight_optimization',a.weight_optimization] if a.weight_optimization else []
        job.command('ptq',[PY,'-u','-m','mtk_llm_sdk.ptq','converter',config,'-d',cal,'-p',S/'w4a16.json',
                           '-o',output,'--skip_check','--np_compat','8',*opt],env,in_work=True)
        check(len(list((output/'llm').glob('quant_*.tflite')))==15 and
              (output/'llm/embedding_int16.bin').stat().st_size==65536*1024*2,'量化产物不齐')
        shutil.copytree(output,job.out/'quant')
        job.checkpoint('quantized',graphs=15)
        print('QUANT',job.run,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keep',action='store_true')
    parser.add_argument('--size',type=int,choices=(32,128,256),help='默认 256，恢复时沿用原值')
    parser.add_argument('--resume-calibration',metavar='RUN',help='校验并恢复尚未回收的校准阶段')
    parser.add_argument('--weight-optimization',choices=('hessian',),help='单独对照 SDK 的 W4 权重优化，默认关闭')
    parser.add_argument('--long-calibration',action='store_true',help='采集 2048c 长校准样本')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--plan',action='store_true',help='只读历史耗时、工作区用量和当前资源，随后退出')
    parser.add_argument('--budget-minutes',type=float,help='可选，预算小于排队时间加历史预计耗时时提前停止')
    run(parser.parse_args())
