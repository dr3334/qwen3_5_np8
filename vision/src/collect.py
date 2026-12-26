"""从 SDK 3.4.2 编译记录、主机回放与 CLI 1.9.2 真机日志汇总本次发布。"""
import argparse
import shutil
from pathlib import Path
from statistics import mean
from device_report import B, U, TOK, read, write, table, report, E, ROOT, digest, check

LOG=E/'logs'
DEFAULT=Path(__file__).resolve().parents[1]/'evidence/measured_runs.json'


def compile_info(w,prec):
    suffix='' if prec=='w8' else '-'+prec
    graphs=[]
    for n,suf in ((1,''),(4,'4'),(14,'14')):
        package=E/'device'/(f'vision{n}'+suffix)
        keys=[s.split()[0] for s in (package/f'vision{suf}.graphs').read_text().splitlines()]
        check(len(keys)==n,'分段图数不符')
        for key in keys:
            m=read(w/'logs'/f'{key}.json')
            plan=(w/'logs'/f'{key}.compile').read_text()
            check('has 1 Execution Step(s)' in plan and 'Target: MDLA_5_0' in plan,'MDLA 执行计划不符')
            path=package/f'{key}.dla'
            check(digest(path)==m['sha256'] and path.stat().st_size==m['bytes'] and
                  digest(w/'fixed'/f'{key}.tflite')==m['tflite_sha256'],'图文件变更 '+key)
            if prec=='mix':
                block=key in {f'vblock{i}' for i in [0,2,10,11]}
                if key.startswith('vblock') or key in ('vpatch','vmerge'):
                    template=U/'work'/('q35-device-w8' if block else 'q35-device-w4')
                    check(m['tflite_sha256']==digest(template/'fixed'/f'{key}.tflite'),'混合精度层选择不符')
            row=dict(precision=prec,profile=n,graph=key,bytes=m['bytes'],ncc_s=m['seconds'],
                     target='MDLA_5_0',steps=1,conv2d=plan.count('Conv2DLayer'),bmm=plan.count('BatchMatMulLayer'),
                     softmax=plan.count('SoftMaxLayer'),sha256=m['sha256'],tflite_sha256=m['tflite_sha256'])
            if n==1:
                check([row[k] for k in ['conv2d','bmm','softmax']]==[51,24,12],'合图算子不符')
            graphs.append(row)
    return graphs


def host_records(w,prec,info,required):
    rows=[]
    for mode in ['smoke','teacher']+(['off'] if prec=='w4' else []):
        src=w/'logs'/f'host_{mode}_1.json'
        logs=[w/'logs'/f'{prefix}{mode}.log' for prefix in ['host_','']]
        if not src.exists() or not any(f.exists() and 'COMPLETE '+mode in f.read_text() for f in logs):
            check(not required,f'{prec} {mode} 主机回放未完成')
            info['pending'].append(mode)
            continue
        batch=read(src)
        if mode=='smoke':
            check(len(batch)==4 and batch[0]==batch[2] and batch[0]['sha256']!=batch[1]['sha256'],'重入异常')
            ans=[TOK.decode(x['generated'],skip_special_tokens=True) for x in batch[:3]]
            check(ans==['dog','person','dog'],'主机图像对照异常')
            info['host_answers']=ans
        elif mode=='teacher':
            check(len(batch)==5,'回放记录不全')
            scores=[v for r in batch for v in r['logit_cosine']]
            check(len(scores)==17,'回放步数不符')
            info['host_teacher']=dict(top1_match=sum(r['top1_match'] for r in batch),positions=len(scores),
                    mean_logit_cosine=mean(scores),min_logit_cosine=min(scores))
        elif mode=='off':
            base=read(B/'fusion192/tuned19/logs/host.json')['trials'][0]
            check(batch[0]['sha256']==base['sha256'],'纯文本主机 logits 有变化')
            info['off_sha256']=base['sha256']
        for i,r in enumerate(batch):
            check(r['cache']==r['prompt']+r['decode']<=1024 and r['logical']==r['cache']-(56 if r['image'] else 0)
                 and r['prefill_calls']==19*len(r['chunks']) and r['decode_calls']==19*r['decode'] and
                 r['vision_calls']==int(bool(r['image'])),'主机缓存或调用数异常')
            rows.append(dict(precision=prec if r['image'] else 'off',mode=mode,index=i+1,
                        output=TOK.decode(r['generated'],skip_special_tokens=True),**r))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=DEFAULT)
    p.add_argument('--allow-partial-host',action='store_true',help='只汇总已完成的主机模式，在 pending 中标出缺项')
    opt=p.parse_args()
    device=report(read(opt.manifest))
    precisions=('w4','cal4','mix','w8')
    expected={('off',0)}|{(p,n) for p in precisions for n in (1,4,14)}
    check({(s['precision'],s['profile']) for s in device['sessions']}==expected and
          len(device['diagnostics'])==1+9*len(precisions) and
          all(r.get('host_cosine',1) is not None for r in device['diagnostics']),'发布矩阵不全')
    check(set(device.get('holdout',{}))=={'FP32',*precisions} and
          all(t['count']==8 for t in device['holdout'].values()) and
          len(device.get('window',[]))==2 and len(device.get('merger',[]))==4 and
          'sensitivity_run' in device,'独立样本、时序对照或分层记录不全')
    # 同精度独立切分时，要求三种执行计划输出的特征和完整词表字节都相同。
    groups=0
    for prec in precisions:
        for case in ('class_dog','class_portrait','image128'):
            rows=[r for r in device['diagnostics'] if r['precision']==prec and r['case']==case]
            check(len(rows)==3 and {r['profile'] for r in rows}=={1,4,14} and
                  len({(r['embedding_sha256'],r['logits_sha256']) for r in rows})==1,
                  f'{prec} {case} 分段和单图结果不一致')
            groups+=1
    device['counts']['identical_profile_groups']=groups
    source=read(ROOT/'artifacts/qwen3.5-dense/weights.json')['files']
    name='model.safetensors-00001-of-00001.safetensors'
    check(digest(ROOT/'models/Qwen3.5-0.8B'/name)==source[name]['sha256'],'官方权重文件不符')
    fp=read(LOG/'float.json')
    check(len(fp)==38 and all(r['top']==r['gold'] for r in fp),'浮点参考记录错误')
    obj=dict(model='Qwen/Qwen3.5-0.8B',source=source[name],sdk='3.4.2',cli='1.9.2',converter='8.13.0',
        np8=device['np8'],ncc='8.2.31',target=device['target'],language='W4A16 tuned19 / 38 DLA',
        delta='CPU FP32, 18 recurrent states, separate from 6 FP16 GQA K/V and 3 frames INT16 Conv history',
        text_calls_per_128t_or_1t=19,main_sha256=device['main_sha256'],library_sha256=device['library_sha256'],
        default_precision='w4',device_measured=True,device_metrics=device['metrics'],
        counts=device['counts'],protocol=device['protocol'],
        fp32=dict(scope='archived SDK language check with official vision embeddings',matches=len(fp),
                  min_cosine=min(r['cosine'] for r in fp)),window=device.get('window'),holdout=device.get('holdout'))
    graphs,enc,hosts=[],[],[]
    for prec in precisions:
        w=U/f'work/q35-device-{prec}'
        dst=LOG/'release'/prec
        dst.mkdir(parents=True,exist_ok=True)
        for file in (w/'logs').iterdir():
            if file.is_file() and file.suffix in ('.json','.log','.compile','.sha256'):
                shutil.copyfile(file,dst/file.name)
        for key,item in [('main_sha256','main'),('library_sha256','libmtk_llm.so')]:
            check(digest(w/'stage'/item)==obj[key],prec+' 运行库或 main 与板端不一致')
        if prec=='w4':
            for test in ['cache_test','pool_test','vision_test','check_cli']:
                check('PASS' in (w/'logs'/f'{test}.log').read_text(),'单元测试记录不全')
        plans=compile_info(w,prec)
        graphs.extend(plans)
        features=read(w/'logs/encoder.json')
        check(len(features)==6,'主机特征覆盖不全')
        enc.extend(dict(precision=prec,**r) for r in features)
        for r in features:
            check(r['sha256']==digest(w/'logs'/f"{r['profile']}_{r['image']}.vis"),'主机特征哈希不符')
        info=dict(pending=[],single_graph=plans[0],vision_device=[r for r in device['diagnostics']
                  if r['precision']==prec and r['profile']==1 and r['case'].startswith('class_')])
        hosts+=host_records(w,prec,info,not opt.allow_partial_host)
        obj[prec]=info
    check(len(graphs)==19*len(precisions),'执行计划不全')
    cal=U/'work/vision-check/cal4'
    stats=read(cal/'cal/stats.json')
    fitting=read(cal/'out/calibration.json')
    holdout=read(E/'holdout/samples.json')
    samples={Path(x['origin']).name for x in holdout['images']}
    check({x['name'].removesuffix(' flipped') for x in stats['sources']}.isdisjoint(samples),
          '校准与留出样本重合')
    check(len(fitting)==len({r['name'] for r in fitting})==51 and
          set(stats['files'])=={r['name'] for r in fitting} and
          len(stats['sources'])==stats['inputs']==28,'W4 视觉校准记录不全')
    write('holdout_inputs.json',holdout)
    for r in fitting:
        tag=r['name']
        name=tag+('_64' if tag.startswith('merge') else '_256')+'.tflite'
        check(r['tokens']==stats['inputs']*(64 if tag.startswith('merge') else 256) and
              0<=r['calibration_rmse_ratio']<=1 and 0<=r['kept']<=r['channels'] and
              stats['files'][tag]==digest(cal/'cal'/(tag+'.f16')) and
              r['source']==digest(B/'w4/fixed'/name) and r['sha256']==digest(cal/'out/fixed'/name),
              '重校准视觉投影哈希不符 '+tag)
    obj['cal4']['calibration']=dict(projections=len(fitting),images=stats['inputs'],
        token_positions=fitting[0]['tokens'],merger_positions=fitting[-1]['tokens'],
        ncc_size_match=obj['cal4']['single_graph']['bytes']==obj['w4']['single_graph']['bytes'])
    table('calibration.csv',fitting)
    write('calibration_inputs.json',stats)
    write('host.json',hosts)
    table('host.csv',hosts)
    table('encoder.csv',enc)
    table('compile.csv',graphs)
    write('summary.json',obj)
    print('PASS',len(hosts),'host requests',len(graphs),'DLA',[(k,obj[k]['pending']) for k in precisions])


if __name__=='__main__':
    main()
