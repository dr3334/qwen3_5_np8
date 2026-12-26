"""从本机 runs 下显式选定的真机记录重算指标。不混合发布版本、诊断或预热。"""
import argparse
import csv
import hashlib
import json
import os
import re
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np
from run import E, ROOT, CASES, Tokenizer, check, digest, parse
from sensitivity import score

B = Path(os.environ['B'])
U = Path(os.environ['U'])
OUT = E/'results'
TOK = Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
MAIN = '277c267623f3443bdd7d53663faa0d344f6766680e7c353d85ad7740591f4580'


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def table(name, rows):
    check(bool(rows),name+' 空表')
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def run_dir(label):
    check(re.fullmatch(r'\d{8}_\d{6}_\d{6}',label),'无效运行目录')
    return E/'runs'/label


@lru_cache(None)
def checked_manifest(name):
    d=E/'device'/name
    text=(d/'SHA256SUMS.txt').read_text()
    for line in text.splitlines():
        h,filename=line.split()
        check(Path(filename).name==filename and digest(d/filename)==h,'设备包不符 '+filename)
    return text


def check_run(f, precision, profile):
    suffix='' if precision=='w8' else '-'+precision
    txt=checked_manifest('text')
    check(MAIN+'  main\n' in txt,'CLI main 与 1.9.2 不一致')
    if profile:
        txt+=checked_manifest(f'vision{profile}{suffix}')
    check(txt==(f/'package.sha256').read_text(),'与当前发布包不符 '+f.name)
    record=(f/'adb.log').read_text()
    check('sha256sum -c package.sha256' in record and all(line.split()[1]+': OK' in record
          for line in txt.splitlines()),'缺少板端包校验 '+f.name)
    return record


def get_rows(f, label, mode, profile, warmups, record, samples, max_steps):
    rows=parse((f/(label+'.log')).read_text(),label,mode,profile,warmups)
    ids=[list(map(int,line.split())) for line in (f/(label+'.ids')).read_text().splitlines()]
    check(len(rows)==len(ids)==samples+warmups, label+' 样本数不符')
    pics=(f/(label+'.list')).read_text().splitlines() if mode=='on' else ['']*len(rows)
    check(len(pics)==len(rows),label+' 图片数量不符')
    check('sha256sum -c '+label+'.sha256' in record, '未做输入校验')
    for line in (f/(label+'.sha256')).read_text().splitlines():
        h,name=line.split()
        src=f/name
        if name.endswith('.rgb'):
            src=(E/'holdout' if (f/'holdout.json').exists() else CASES)/name
        check(src.name==name and digest(src)==h and name+': OK' in record,'输入校验失败 '+name)
    for r,v,pic in zip(rows,ids,pics):
        check(r['prompt']==len(v) and r['image_tokens']==v.count(248056) and
              (r['decode']==max_steps or (0<=r['decode']<max_steps and r['generated'][-1] in [248044,248046])),
              label+' 请求长度或停止位置不符')
        r.update(picture=pic,output=TOK.decode(r['generated'],skip_special_tokens=True))
    return rows


def logits(f, label, row):
    h=hashlib.sha256()
    for i,k in enumerate(row['generated']):
        raw=(f/f'{label}.logits.{i}').read_bytes()
        y=np.frombuffer(raw,'<i2')
        check(len(y)==248320 and int(y[:248070].argmax())==k,'板端 logits 与输出不一致 '+label)
        h.update(raw)
    return h.hexdigest()


def summary(rows,group,run,precision,profile):
    check(len({(r['prompt'],r['decode'],r['image_tokens'],tuple(r['generated'])) for r in rows})==1,
          '只汇总固定长度且输出相同的负载 '+group)
    result=dict(run=run,precision=precision,profile=profile,group=group,samples=len(rows))
    for key in ('prompt text_tokens image_tokens decode cache logical vision_calls pre_calls dec_calls').split():
        result[key]=int(rows[0][key])
    for key in ('init_ms vision_init_ms rgb_read_ms patch_ms vision_ms vision_usdk_ms prefill_ms prefill_tps '
                'decode_ms_est decode_tps first_id_ms request_first_ms switch_ms switch_back_ms first_dec_ms '
                'steady_engine_ms_per_token pre_engine_ms dec_engine_ms pre_usdk_ms dec_usdk_ms pre_delta_ms '
                'decode_delta_ms pre_state_ms state_ms').split():
        result[key]=statistics.median(r[key] for r in rows)
    for key in ['dec_usdk_ms','decode_delta_ms']:
        result[key+'_per_step']=statistics.median(r[key]/r['decode'] for r in rows)
    for phase,n,t in [('prefill','prompt','prefill_ms'),('decode','decode','decode_ms_est')]:
        result[phase+'_weighted_tps']=1000*sum(r[n] for r in rows)/sum(r[t] for r in rows)
        result[phase+'_sum_ms']=sum(r[t] for r in rows)
    return result


def benchmark(run):
    f=run_dir(run)
    meta=read(f/'board.json')
    precision=meta['precision']
    profile=meta['profile']
    check(meta['complete'] and meta['start']['soc']=='MT8792' and meta['end']['platform']=='mt6897' and
          meta['package_sha256']==digest(f/'package.sha256'),'无效 board 记录 '+run)
    adb=check_run(f,precision,profile)
    groups={}
    audit=[]
    all_rows=[]
    for t in meta['tests']:
        name=t['name']
        check(digest(f/(name+'.log'))==t['sha256'],name+' 原始日志被修改')
        mode='on' if profile and name!='same_text' else 'off'
        rows=get_rows(f,name,mode,profile,t['warmups'],adb,t['samples'],t['steps'])
        for row in rows:
            row.update(run=run,precision=precision,profile=profile,diagnostic=t['diagnostic'])
        all_rows.extend(rows)
        if t['diagnostic']:
            r,=rows
            case=name.removeprefix('audit_')
            qa=dict(run=run,precision=precision,profile=profile,case=case,
                    generated=r['generated'],output=r['output'],logits_sha256=logits(f,name,r))
            if profile:
                feat=f/(name+'.vis')
                host_img='portrait' if case=='class_portrait' else 'dog'
                host=U/f'work/q35-device-{precision}/logs/{profile}_{host_img}.vis'
                qa.update(fp32_cosine=score(feat,B/f'ref_{case}.vis'),embedding_sha256=digest(feat),
                          host_cosine=score(feat,host) if host.exists() else None)
            audit.append(qa)
        else:
            groups[name]=rows
    if profile:
        expected=['dog','person','dog']
        for tag in ['classify','describe']:
            if tag in groups:
                a,b,c=groups[tag]
                check([x['picture'] for x in (a,b,c)]==['dog.rgb','portrait.rgb','dog.rgb'] and
                      a['generated']==c['generated']!=b['generated'],'换图/重入不符')
                lines=(f/(tag+'.ids')).read_text().splitlines()
                check(len(set(lines))==1,'换图时问题不一致')
        check([r['output'].strip() for r in groups['classify']]==expected,'分类结果异常')
    short=[r for i in range(meta['rounds']) for r in groups[f'short{i+1}'] if not r['warmup']]
    check(len(short)==3*meta['rounds'] and short[0]['prompt']==128 and short[0]['decode']==32,
          '正式短测协议不符')
    def summarise(rows,tag):
        return summary(rows,tag,run,precision,profile)
    metrics=[summarise(short,'short')]
    for k in ['context','same_text']:
        if k in groups:
            rows=[r for r in groups[k] if not r['warmup']]
            check(rows[0]['cache']==1024 if k=='context' else rows[0]['prompt']==62,k+' 长度异常')
            metrics.append(summarise(rows,k))
    if meta['sustained']:
        rows=groups['continuous']
        check(len(rows)==meta['sustained'],'持续测试数量异常')
        for tag,subset in [('continuous_all',rows),('first6',rows[:6]),('last6',rows[-6:])]:
            metrics.append(summarise(subset,tag))
    return metrics,audit,all_rows,dict(run=run,precision=precision,profile=profile,
        start=meta['start'],end=meta['end'],package_sha256=meta['package_sha256'],
        suite=[t['name'] for t in meta['tests']],edges=[int(r['prompt']) for r in groups.get('edges',[])],
        answers=meta.get('answers',[]),description=[r['output'] for r in groups.get('describe',[])],
        visual_info=meta.get('reset_match'))


def window(label):
    f=run_dir(label)
    check_run(f,'off',0)
    all_rows=[]
    trials=read(f/'window.json')
    check([t['delay_s'] for t in trials]==[0,33,33,0],'时序对照异常')
    for t in trials:
        p=f/(t['label']+'.log')
        check(t['log_sha256']==digest(p),'对照日志不符')
        rows=parse(p.read_text(),t['label'],'off',0,1)
        check(len(rows)==4,'窗口对照轮数错误')
        all_rows.extend((t['delay_s'],r) for r in rows[1:])
    check(len({tuple(r['generated']) for _,r in all_rows})==1,'时序对照输出不一致')
    return [summary([r for d,r in all_rows if d==delay],f'delay{delay}',label,'off',0) for delay in [0,33]]


def holdout(runs):
    p=E/'holdout'
    data=read(p/'samples.json')
    fp=read(p/'fp32.json')
    expected=[x['expected'] for x in data['images']]
    check(len(set(expected))==len(expected)==len(fp['rows'])==8,'独立样本数不符')
    matrix=[dict(run='reference',precision='FP32',**x) for x in fp['rows']]
    for label in runs:
        f=run_dir(label)
        m=read(f/'holdout.json')
        prec=m['precision']
        adb=check_run(f,prec,1)
        check([r['expected'] for r in m['rows']]==expected,'样本顺序错误')
        for ref,r in zip(fp['rows'],m['rows']):
            tag=r['expected']
            check((p/'holdout.ids').read_text().split()==(f/(tag+'.ids')).read_text().split(),
                  '独立样本问题不一致')
            row,=get_rows(f,tag,'on',1,0,adb,1,4)
            check(row['picture']==tag+'.rgb' and row['generated']==r['ids'] and
                  r['output']==row['output'] and r['match']==(row['output'].strip()==tag),'独立任务输出错误')
            check(digest(p/(tag+'.vis'))==ref['vis_sha256'] and digest(f/(tag+'.vis'))==r['vis_sha256'],
                  '独立特征不符')
            check(abs(r['cosine']-score(f/(tag+'.vis'),p/(tag+'.vis')))<1e-7,'独立任务余弦不符')
            matrix.append(dict(run=label,precision=prec,**r,logits_sha256=logits(f,tag,row)))
    table('holdout.csv',matrix)
    return {prec:dict(count=len(xs),correct=sum(r['match'] for r in xs),
                     mean_cosine=statistics.mean(r['cosine'] for r in xs),
                     wrong=[r['expected'] for r in xs if not r['match']])
            for prec in dict.fromkeys(x['precision'] for x in matrix)
            for xs in [[r for r in matrix if r['precision']==prec]]}


def report(cfg):
    metrics,audit,trials,sessions=[],[],[],[]
    for label in cfg['bench']:
        group,qa,rows,details=benchmark(label)
        sessions.append(details)
        metrics+=group
        audit+=qa
        trials+=rows
        print('PASS',label,details['precision'],details['profile'],len(rows),flush=True)
    check(len({(r['precision'],r['profile']) for r in sessions})==len(sessions),'重复发布组')
    result=dict(target='Titan 1 / MT8792 / mt6897 / API 36',sdk='3.4.2',cli='1.9.2',np8='8.0.11 build20260211',
                main_sha256=MAIN,library_sha256=digest(E/'device/text/libmtk_llm.so'),
                sessions=sessions,metrics=metrics,diagnostics=audit,
                counts=dict(bench_sessions=len(sessions),bench_requests=len(trials),
                            warmups=sum(bool(t['warmup']) for t in trials),diagnostic_requests=len(audit),
                            checked_logit_positions=sum(len(t['generated']) for t in audit)),
                protocol='short: per-process one warmup then 3 measured, medians. continuous_all: includes first, use weighted_tps. Decode ms estimated from CLI rate.')
    if cfg.get('holdout'):
        result['holdout']=holdout(cfg['holdout'])
    if cfg.get('window'):
        result['window']=window(cfg['window'])
        table('window.csv',result['window'])
    if cfg.get('stages'):
        merged=[]
        for revision,path in [('before',E/'runs/diag1/w8p14'),('after',run_dir(cfg['stages']))]:
            with (path/'alignment.csv').open() as f:
                rows=list(csv.DictReader(f))
            check(len(rows)==28,'逐层记录不完整')
            merged.extend(dict(revision=revision,**r) for r in rows)
        table('alignment.csv',merged)
        result['merger']=[r for r in merged if r['graph']=='vmerge']
    if cfg.get('scan'):
        src=run_dir(cfg['scan'])
        scans=read(src/'sensitivity.json')
        check(len(scans)==19 and scans[-1]['w8']=='vblock0+vblock2+vblock10+vblock11','敏感层记录不匹配')
        table('sensitivity.csv',scans)
        result['sensitivity_run']=src.name
    table('trials.csv',trials)
    table('quality.csv',audit)
    table('device.csv',metrics)
    write('device.json',result)
    write('measured_runs.json',cfg)
    print('PASS',len(trials),'requests',len(audit),'diagnostic dumps',result.get('holdout'))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path,help='指定 bench 运行目录名，以及可选的 window、scan、stages 和 holdout')
    report(read(parser.parse_args().manifest))
