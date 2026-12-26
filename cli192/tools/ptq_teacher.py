"""CLI 1.9.2 诊断入口，用参考 ID 驱动真实 1t Decode。只计一致率，不参与性能统计。"""
import argparse
from pathlib import Path
import re
import shutil
import sys

from bench_context import Board, install, package
from bench_stream import write_rows
from score_ptq import lines, ids, verify_board
from shared_np8 import check, digest, dump
from stream_job import Experiment, MODEL, existing, read


def compile_entry(dest):
    from build_stream import stream
    from build_window import build, edit
    def patch(main,out):
        main=stream(main,out,2048)
        mark='    std::vector<TokenType> generatedTokens = {firstInputToken};'
        main=edit(main,mark,mark+r'''
    // 只读前缀。文件没有本位置的候选输出，实际预测始终来自图内的 ArgMax。
    static std::ifstream histories("history.ids");
    std::string line;
    if (!std::getline(histories,line)) std::exit(3);
    std::istringstream row(line);
    std::vector<TokenType> history;
    int id;
    while (row >> id) {
        if (id<0 || id>=64402 || id==7) std::exit(3);
        history.emplace_back(id);
    }
    if (!row.eof() || history.size()>maxResponse ||
        history.size()+sequenceLength>maxTokenLength) std::exit(3);
    std::fprintf(stderr,"LFM_TEACHER prefix=%zu\n",history.size());''')
        main=edit(main,'while (genTokCount < maxResponse && sequenceLength < maxTokenLength)',
                  'while (genTokCount < history.size() && sequenceLength < maxTokenLength)')
        main=edit(main,'outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, outputToken);',
                  'outputToken = llm_autoregressive_per_step(llmRuntime, tokenizer, history[genTokCount]);')
        a=main.index('        // Stop when output is a stop token')
        b=main.index('    }\n    std::cout << "</end>"',a)
        # 预测不构成连贯句子。跳过 EOS 早停及逐 ID 解码，保留原始 ID 序列供复算。
        return '#include <fstream>\n#include <sstream>\n'+main[:a]+main[b:]
    build(patch,dest)


def analyze(folder,m,*,verified_inputs=None):
    if verified_inputs is None:
        root,_=existing(m['reference'],'lfm-reference')
        free,fm,_=verify_board(m['board_run'])
    else:
        root,free,fm=verified_inputs
        check(root.name==m['reference'] and free.name==fm['run']==m['board_run'],'参考或板测编号错误')
    check(fm['package_sha256']==m['package_sha256'] and fm['build_run']==m['build_run'] and
          fm['cpu']==m['cpu'] and fm['serial']==m['serial'] and fm['board']==m['board'] and
          fm['powerhal_ms']==m['powerhal_ms'] and m['device_cleaned'],'真机来源变化')
    check(digest(folder/'evaluation.ids')==digest(root/'eval.ids')==digest(free/'evaluation.ids'),
          '提示不匹配')
    ref=lines(root/'eval-fp32.jsonl')
    ev=lines(root/'eval.jsonl')
    text=(folder/'teacher.log').read_text(errors='replace')
    seq=ids(text)
    pred=ids((free/'evaluation.log').read_text(errors='replace'))
    history=[list(map(int,s.split())) for s in (folder/'history.ids').read_text().splitlines()]
    check(len(seq)==len(pred)==len(ref)==len(history)==len(ev)==200,'请求数不符')
    handles=re.findall(r'LFM_HAL handle=(\d+) ms=30000',text)
    check(handles and handles==re.findall(r'LFM_RELEASE handle=(\d+) ok=[01]',text)
          and len(handles)==text.count('LFM_WINDOW renew=1') and 'FATAL' not in text and 'ERROR ' not in text
          and 'NeuroPilot API error' not in text,
          '诊断入口运行异常')
    for pattern,expected in [(r'Num prompt tokens: (\d+)',[len(r['ids']) for r in ev]),
                             (r'LFM_TEACHER prefix=(\d+)',list(map(len,history))),
                             (r'LFM_DECODE steps=(\d+)',list(map(len,history)))]:
        check(list(map(int,re.findall(pattern,text)))==expected,'执行长度不符 '+pattern)
    result=[]
    for i,(p,h,b,f) in enumerate(zip(ref,history,seq,pred)):
        check(len(b)==len(p['ids']) and h==p['ids'][:-1] and all(0<=t<64402 for t in b),
              '固定前缀缺失')
        prefix=True
        for j,(token,gold) in enumerate(zip(b,p['ids'])):
            if prefix:
                check(j<len(f) and token==f[j],f'与自由生成相同历史处分叉 {i} {j}')
            result.append(dict(index=i,step=j,position=len(ev[i]['ids'])+j,fp32_id=gold,board_id=token,
                               top1=int(token==gold),top5=int(token in p['top5'][j]['ids']),
                               margin=p['top5'][j]['margin'],free_prefix=int(prefix)))
            prefix=prefix and token==gold
    def stat(items):
        return dict(n=len(items),**{k:sum(r[k] for r in items) for k in ('top1','top5','free_prefix')})
    return result,dict(all=stat(result),prefill=stat([r for r in result if r['step']==0]),
                       decode=stat([r for r in result if r['step']]),
                       confident=stat([r for r in result if r['margin']>=1]))


def run(a):
    source,sm,_=verify_board(a.board)
    pkg,meta=package(sm['build_run'])
    ref,rm=existing(a.reference,'lfm-reference')
    check(sm['tests']['evaluation']['budget']==15 and rm.get('eval_limit',16)==16 and
          digest(ref/'eval.ids')==digest(source/'evaluation.ids'),'需要 16 ID 主实验')
    if a.entry is not None:
        base,prev=existing(a.entry,'lfm-teacher')
        check(prev['entry_sha256']==digest(base/'main_teacher'),'诊断入口指纹变化')
    with Experiment(MODEL,'lfm-teacher',[a.board]) as job:
        dest=job.out/'main_teacher'
        if a.entry:
            shutil.copyfile(base/dest.name,dest)
        else:
            job.command('compile',[sys.executable,Path(__file__).resolve(),'--compile',dest],
                        dict(LFM_WORK=str(job.work)),in_work=True)
        job.data.update(argv=sys.argv,reference=a.reference,board_run=a.board,entry_sha256=digest(dest),
                        build_run=sm['build_run'],package_sha256=meta['manifest_sha256'],cache=2048,
                        entry_source=a.entry,precision=sm['precision'])
        shutil.copyfile(ref/'eval.ids',job.out/'evaluation.ids')
        hist=job.out/'history.ids'
        hist.write_text(''.join(' '.join(map(str,p['ids'][:-1]))+'\n' for p in lines(ref/'eval-fp32.jsonl')))
        job.acquire_board()
        with Board(job,sm['serial']) as b:
            job.save()
            install(b,pkg,meta)
            for p in (dest,hist,job.out/'evaluation.ids'):
                b.push(p,p.name)
            b.shell(f'cd {b.remote} && chmod u+x main_teacher && LD_LIBRARY_PATH=$PWD taskset f0 '
                    './main_teacher config.yaml -i evaluation.ids --one-prompt-per-line --read-tokens -m 15 2>&1',
                    log='teacher.log',timeout=600)
        result,summary=analyze(job.out,job.data)
        write_rows(job.out/'positions.csv',result)
        dump(job.out/'summary.json',summary)
        job.checkpoint('analyzed',positions=len(result))
        print('TEACHER',job.run,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',nargs='?')
    p.add_argument('board',nargs='?')
    p.add_argument('--compile',type=Path)
    p.add_argument('--entry',help='复用已通过诊断的入口实验编号')
    p.add_argument('--replay')
    a=p.parse_args()
    if a.compile:
        compile_entry(a.compile)
    elif a.replay:
        folder,m=existing(a.replay,'lfm-teacher')
        check(analyze(folder,m)[1]==read(folder/'summary.json'),'复算不一致')
        print('PASS',a.replay)
    else:
        check(a.reference and a.board,'缺少参考或板测编号')
        run(a)
