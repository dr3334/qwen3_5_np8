"""SDK 浮点入口。图文测试读取官方视觉输出，隔离语言端位置编码与状态误差。"""
import os,json,tempfile
from argparse import Namespace
from pathlib import Path
import torch,numpy as np
from .models.llm.modeling_qwen35 import Dense35
from .utils.utils import get_normalized_config,resolve_llm_class,resolve_tail_class,get_tokenizer

@torch.no_grad()
def main():
    torch.set_num_threads(5)
    m=Path(os.environ['M'])
    o=Path(os.environ['O'])
    weights=Dense35(m,False)
    c=get_normalized_config(weights.cfg,'llm',verbose=False)
    Chunk=resolve_llm_class(c)
    Tail=resolve_tail_class(None,c)[1]
    print('SDK',type(c),Chunk,Tail)
    tok=get_tokenizer(c,str(m),add_bos=False)
    refs=json.loads((o/('ref_off.json' if Path('off/ref_text.0').exists() else 'ref_on.json')).read_bytes())
    template='<|im_start|>user\n'+refs['text']['prompt']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    assert list(tok.encode(template,add_special_tokens=False))==refs['text']['ids']
    for key in ('text','paris','text128'):
        if key not in refs:continue
        prompt=template.replace(refs['text']['prompt'],refs[key]['prompt'])
        assert list(tok.encode(prompt,add_special_tokens=False))==refs[key]['ids']
    print('tokenizer OK',type(tok))
    model=Chunk(c).load_weights(weights).eval()
    tail=Tail(c).load_weights(weights).eval()
    emb=weights.get(c.embedding_key)
    print('mapping',len(model.state_dict_mapping),len(tail.state_dict_mapping),len(weights.loaded))
    # 4 层同时覆盖线性及全注意力，避免整模型 trace 引入过大内存峰值。
    part=Chunk(c,num_layers=4).load_weights(weights).eval()
    batches=[]
    for prompt in ['北京','Paris']:
        ids=tok.encode(prompt,add_special_tokens=False)[:1]
        batch=(emb[ids].float()[None],*model.get_jit_trace_inputs()[1:])
        y=model(*batch)[0]
        batches.append((batch[:10],(y,)))
    tail.chunk_idx=1
    for j,mod in enumerate([part,tail]):
        trace=torch.jit.trace(mod,mod.get_jit_trace_inputs(),check_trace=False)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            paths=[Path(tmp)/name for name in ('cal','eval')]
            for path,pair in zip(paths,batches):
                d=path/'llm'/f'chunk_{j}'
                d.mkdir(parents=True)
                keys=['hidden_states','positions']+[f'cache_{i}' for i in range(8)]
                np.savez(d/'batch-0.npz',**{k:x.numpy() for k,x in zip(keys,pair[j])})
            args=Namespace(calibration_dataset=paths[0],evaluation_dataset=paths[1])
            shapes,ranges,cal,ev=mod.get_ptq_inputs(args,exp_name='sdk_check')
            for gen in [cal,ev]:
                inputs=tuple(map(torch.from_numpy,next(gen())))
                torch.testing.assert_close(trace(*inputs),mod(*inputs))
        print('trace/PTQ',type(mod).__name__,shapes,ranges)
    del part,trace
    results=[]
    for mode in ['off','on']:
        root=Path('off' if mode=='off' else '.')
        if not (root/'ref_text.0').exists():continue
        refs=json.loads((o/f'ref_{mode}.json').read_bytes())
        for case,ref in refs.items():
            if mode=='on' and case in ('paris','text'):continue
            ids=ref['ids']
            x=emb[ids].float()[None]
            pos=torch.arange(len(ids))[:,None].repeat(1,3)
            it=weights.cfg['image_token_id']
            if it in ids:
                i=ids.index(it)
                x[0,i:i+64]=torch.from_numpy(np.fromfile(root/f'ref_{case}.vis',dtype='f').reshape(64,-1))
                p=torch.arange(64)
                pos[i:i+64]=i+torch.stack([p*0,p//8,p%8],1)
                pos[i+64:]-=56
            cache=model.get_jit_trace_inputs()[2:]
            for j,gold in enumerate(ref['generated']):
                y,*cache=model(x,pos,*cache)
                z=tail(y).flatten()
                gt=torch.from_numpy(np.fromfile(root/f'ref_{case}.{j}',dtype='f'))
                row=dict(case=case,step=j,top=int(z.argmax()),gold=gold,max_abs=float((z-gt).abs().max()),
                         cosine=float(torch.cosine_similarity(z.double(),gt.double(),dim=0)))
                print(row)
                results.append(row)
                pos=pos[-1:]+1
                x=emb[gold].float()[None,None]
    (o/'float.json').write_text(json.dumps(results,indent=2))
    assert all(r['top']==r['gold'] and r['cosine']>.99999 for r in results)
    print('PASS',len(results))
