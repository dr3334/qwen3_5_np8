"""独立 PyTorch 参考。读实际 FC 反量化结果，其他算子、缓存和输入 embedding 仍用 FP32。"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer

from bench_stream import write_rows
from shared_np8 import check, digest, dump


@torch.inference_mode()
def run(ref,weights,out,model_dir,long_probe=None):
    model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
                                             dtype=torch.float32,attn_implementation='eager').eval()
    params=dict(model.named_parameters())
    files={f.stem:f for f in weights.glob('*.npy')}
    check(len(files)==83 and model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr(),
          '权重数量或共享词表不符')
    def load(name):
        return torch.from_numpy(np.load(files[name],mmap_mode='c',allow_pickle=False))
    # 与原权重解耦，保持输入 embedding 全程不变。
    fp_head=model.lm_head.weight[:64402]
    quant_head=load('lm_head.weight')[:64402]
    def rows(path):
        return [json.loads(s) for s in path.read_text().splitlines()]
    ev,gen=rows(ref/'eval.jsonl'),rows(ref/'eval-fp32.jsonl')
    check(len(ev)==len(gen)==200,'留出集缺题')
    result=[]
    for bi,body in enumerate(('fp','quant')):
        if bi:
            for name in sorted(files):
                if name!='lm_head.weight':
                    params[name].copy_(load(name))
        offset=0
        for i,(r,p) in enumerate(zip(ev,gen)):
            check(r['index']==p['index']==i,'参考顺序错误')
            n=len(p['ids'])
            # 因果整段前向，只取最后 n 行，比较时每个位置共享 FP32 的历史。
            tokens=r['ids']+p['ids'][:-1]
            h=model.model(input_ids=torch.tensor([tokens]),use_cache=False).last_hidden_state[0,-n:]
            for idx,head in enumerate((fp_head,quant_head)):
                name=body+('_quant_head' if idx else '_fp_head')
                logits=torch.nn.functional.linear(h,head)
                check(torch.isfinite(logits).all().item(),'CPU 参考非有限')
                winners=logits.argmax(-1).tolist()
                for j,v in enumerate(winners):
                    if bi==idx==0:
                        result.append(dict(index=i,step=j,fp32=p['ids'][j],margin=p['top5'][j]['margin']))
                    result[offset+j][name]=v
            offset+=n
            if (i+1)%50==0:
                print(body,i+1,offset,flush=True)
    write_rows(out/'isolated.csv',result)
    summary={}
    for k in ('fp_fp_head','fp_quant_head','quant_fp_head','quant_quant_head'):
        def report(group):
            return dict(n=len(group),top1=sum(r[k]==r['fp32'] for r in group),
                        top5=sum(r[k] in gen[r['index']]['top5'][r['step']]['ids'] for r in group))
        summary[k]=dict(all=report(result),first=report([r for r in result if not r['step']]))
    env=dict(torch=torch.__version__,transformers=transformers.__version__,cpu_threads=torch.get_num_threads(),
             fp32_reference=digest(ref/'eval-fp32.jsonl'),embedding='FP32',cache=False)
    dump(out/'isolated.json',dict(metrics=summary,env=env))
    print(summary,flush=True)
    if long_probe:
        # 单独替换 LM Head，避免共享参数把输入 embedding 也改成反量化后的 W4。
        model.lm_head.weight=torch.nn.Parameter(load('lm_head.weight'),requires_grad=False)
        check(model.lm_head.weight.data_ptr()!=model.model.embed_tokens.weight.data_ptr(),'输入词表被覆盖')
        tok=Tokenizer.from_file(str(model_dir/'tokenizer.json'))
        tests=rows(long_probe/'eval.jsonl')
        refs=rows(long_probe/'eval-fp32.jsonl')
        check(len(tests)==len(refs)==24,'长输入缺失')
        probes=[]
        for i,(r,teacher) in enumerate(zip(tests,refs)):
            x=torch.tensor([r['ids']])
            past=None
            seq=[]
            for j in range(16):
                outputs=model(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1)
                past=outputs.past_key_values
                logits=outputs.logits[0,-1,:64402]
                check(torch.isfinite(logits).all().item(),'长输入 logits 异常')
                t=int(logits.argmax())
                seq.append(t)
                if t==7:
                    break
                x=torch.tensor([[t]])
            answer=tok.decode(seq)
            probes.append(dict(index=i,band=r['band'],gold=r['label'],answer=answer,ids=seq,
                               correct=int(set(re.findall(r'[0-9]+',answer))=={r['label']}),
                               first=int(seq[0]==teacher['ids'][0])))
        write_rows(out/'long-isolated.csv',probes)
        print('CPU LONG',sum(r['correct'] for r in probes),len(probes),flush=True)


if __name__=='__main__':
    run(*(Path(p) for p in sys.argv[1:]))
