"""独立 CPU FP32 对照。逐样本运行，直接取有效词表的 argmax，不继承生成配置的重复惩罚。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

from build_context import DEFAULT_MODEL, MODEL, Experiment, digest, dump, check, read
from stream_job import STREAM


def calculate(folder,eval_limit=16,eval_count=200):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL,local_files_only=True,
                                            dtype=torch.float32,attn_implementation='eager').eval()
    tok=Tokenizer.from_file(str(DEFAULT_MODEL/'tokenizer.json'))
    check(tok.get_vocab_size()==64402,'有效词表大小变化')
    info=dict(torch=torch.__version__,transformers=transformers.__version__,threads=torch.get_num_threads(),
              method='greedy raw logits',dtype='float32',eos_id=7,valid_vocab=64402)
    dump(folder/'env.json',info)
    test=[dict(ids=list(map(int,s.split()))) for s in (folder/'cases.txt').read_text().splitlines()]
    ev=[json.loads(s) for s in (folder/'eval.jsonl').read_text().splitlines()]
    check(len(test)==5 and len(ev)==eval_count,'输入不全')
    with torch.inference_mode():
        for name,rows,limit in [('cases',test,32),('eval',ev,eval_limit)]:
            with (folder/(name+'-fp32.jsonl')).open('x') as f:
                for i,r in enumerate(rows):
                    if 'text' in r:
                        check(r['ids']==tok.encode(r['text'],add_special_tokens=False).ids,'提示分词不符')
                    x=torch.tensor([r['ids']])
                    past=None
                    generated=[]
                    top=[]
                    for j in range(limit):
                        out=model(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1)
                        past=out.past_key_values
                        logits=out.logits[0,-1,:64402]
                        scores,idx=logits.topk(5)
                        check(torch.isfinite(logits).all().item(),'浮点异常')
                        v=logits.argmax().item()
                        generated.append(v)
                        top.append(dict(ids=idx.tolist(),scores=scores.tolist(),margin=float(scores[0]-scores[1])))
                        if v==7:
                            break
                        x=torch.tensor([[v]])
                    data=dict(index=i,ids=generated,text=tok.decode(generated),top5=top)
                    print(json.dumps(data,ensure_ascii=False,allow_nan=False),file=f,flush=True)
                    if name=='cases' or i%10==9:
                        print(name,i+1,repr(data['text'][:65]),flush=True)


def reference(corpus,eval_limit=16):
    with Experiment(MODEL,'lfm-reference',['fp32'],heavy=True) as job:
        job.data.update(precision='FP32',argv=sys.argv,corpus_sha256=digest(corpus/'corpus.json'),
                        source_run=corpus.name,eval_limit=eval_limit)
        info=read(corpus/'corpus.json')
        for name in ['eval.jsonl','eval.ids']:
            check(digest(corpus/name)==info['sha256'][name],'评估集变化')
            shutil.copyfile(corpus/name,job.out/name)
        shutil.copyfile(STREAM/'device/cases.txt',job.out/'cases.txt')
        check(not any(line in (job.out/'eval.ids').read_text().splitlines()
                      for line in (job.out/'cases.txt').read_text().splitlines()),'留出集混入历史例题')
        job.command('float',[sys.executable,Path(__file__).resolve(),'--worker',job.out,'--limit',str(eval_limit)],
                    dict(OMP_NUM_THREADS='5',MKL_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                         TOKENIZERS_PARALLELISM='false'),in_work=True)
        for name,k in [('cases',5),('eval',200)]:
            check(len((job.out/(name+'-fp32.jsonl')).read_text().splitlines())==k,'参考结果不全')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--limit',choices=[16,64],type=int,default=16)
    args=p.parse_args()
    (calculate if args.worker else reference)(args.folder.resolve(),args.limit)
