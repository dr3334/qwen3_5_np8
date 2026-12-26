"""独立 Transformers 浮点基准和投影层校准输入。"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np
import torch, transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM
from safetensors import safe_open

m, o = (Path(os.environ[k]) for k in ('M','O'))
ap = argparse.ArgumentParser()
ap.add_argument('--vision',choices=['on','off'],required=True)
args = ap.parse_args()
on = args.vision=='on'
torch.set_grad_enabled(False)
start=time.perf_counter()
p=AutoProcessor.from_pretrained(m)
cfg=json.loads((m/'config.json').read_bytes())
assert cfg['model_type']=='qwen3_5'
if on:
    model=Qwen3_5ForConditionalGeneration.from_pretrained(m,dtype=torch.float32,attn_implementation='eager')
    llm=model.model.language_model
else:
    from transformers import Qwen3_5TextConfig
    tc=Qwen3_5TextConfig.from_dict(cfg['text_config'])
    tc.tie_word_embeddings=cfg['text_config'].get('tie_word_embeddings',cfg.get('tie_word_embeddings',False))
    tc._attn_implementation='eager'
    with torch.device('cpu'):
        model=Qwen3_5ForCausalLM(tc)
    state={}
    for file in sorted(set(json.loads((m/'model.safetensors.index.json').read_bytes())['weight_map'].values())):
        with safe_open(m/file,framework='pt') as f:
            for k in f.keys():
                if k.startswith('model.language_model.') or k=='lm_head.weight':
                    state[k.replace('model.language_model.','model.')]=f.get_tensor(k).float()
    if tc.tie_word_embeddings: state.setdefault('lm_head.weight',state['model.embed_tokens.weight'])
    model.load_state_dict(state,assign=True)
    llm=model.model
model.eval()
print('loaded',transformers.__version__,time.perf_counter()-start,flush=True)
samples={}
collect=True
def capture(mod,name):
    def hook(m,inputs):
        if collect:
            x=inputs[0].detach().float()
            samples.setdefault(name,[]).append(x.flatten(0,-2).clone())
    mod.register_forward_pre_hook(hook)

for i,b in enumerate(llm.layers):
    la=getattr(b,'linear_attn',None)
    capture(la.in_proj_qkv if la else b.self_attn.q_proj,f'l{i}q')
    capture(la.out_proj if la else b.self_attn.o_proj,f'l{i}o')
    capture(b.mlp.gate_proj,f'l{i}g')
    capture(b.mlp.down_proj,f'l{i}d')
capture(model.lm_head,'head')
if on:
    v=model.model.visual
    capture(v.patch_embed,'patch')
    for i,b in enumerate(v.blocks):
        for mod,s in zip([b.attn.qkv,b.attn.proj,b.mlp.linear_fc1,b.mlp.linear_fc2],'qogd'):
            capture(mod,f'v{i}{s}')
    capture(v.merger.linear_fc1,'merge1')
    capture(v.merger.linear_fc2,'merge2')

def inputs(prompt,img):
    content=[]
    if img:
        content.append(dict(type='image',image=img))
    content.append(dict(type='text',text=prompt))
    text=p.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                               add_generation_prompt=True,enable_thinking=False)
    if not on:
        return dict(input_ids=p.tokenizer(text,return_tensors='pt').input_ids)
    return dict(p(text=[text],images=[img] if img else None,return_tensors='pt'))

def photo(name):
    return Image.open(o/'images'/f'{name}.jpg').convert('RGB').resize((256,256),Image.Resampling.BICUBIC)

# 校准用不同问题、翻转照片和纯色块。测试集与校准集有同源照片。
for q in ['北京是哪个国家的首都？','Summarize how to make tea in five short steps.',
          '123 + 456 = ', '写一段包含代码和数字的说明，解释如何估算矩阵乘法耗时。'*5,
          'One two three four five six seven eight nine ten. '*8,'What is the capital of Italy?']:
    model(**inputs(q,None),use_cache=False)
if on:
    for im in [photo(x).transpose(Image.Transpose.FLIP_LEFT_RIGHT) for x in ['dog','portrait']]+[Image.new('RGB',(256,256),'orange')]:
        model(**inputs('What colors are visible?',im),use_cache=False)
for key,arr in samples.items():
    np.save('cal/'+key,torch.cat(arr).numpy())
print('calibrated',len(samples),flush=True)
collect=False
refs={}
prompt='Name the main subject of the image in one word. If there is no image, say None.'
# 分类题和开放题分别记录。128t 性能题用固定的占位词补齐真实输入。
category='Is the photo of a dog or a person? Answer with a single word: dog or person.'
long='Read the notes below and then write a detailed English paragraph about '+('the photo.' if on else 'Paris.')
cases=[('text',None,prompt),('paris',None,'The capital of France is')]
if on:
    for label in ['dog','portrait']:
        cases.extend([(label,label,prompt),('class_'+label,label,category)])
cases.append(('image128' if on else 'text128','dog' if on else None,long))
for name,source,q in cases:
    img=photo(source) if source else None
    if on: model.model.rope_deltas=None
    if name.endswith('128'):
        suffix=' Give at least three full sentences with concrete details.'
        count=128-inputs(q+suffix,img)['input_ids'].shape[1]
        q+=' note'*count+suffix
    data=inputs(q,img)
    if name.endswith('128'): assert data['input_ids'].shape[1]==128
    ids=data['input_ids'][0].tolist()
    Path('stage/'+name+'.ids').write_text(' '.join(map(str,ids)))
    if img:
        np.asarray(img).tofile('stage/'+name+'.rgb')
        assert data['image_grid_thw'].tolist()==[[1,16,16]]
        data['pixel_values'].numpy().tofile('ref_'+name+'.pixels')
        def save_v(m,i,r):
            r.pooler_output.float().numpy().tofile('ref_'+name+'.vis')
        handle=v.register_forward_hook(save_v)
    out=model(**data,use_cache=True,logits_to_keep=1)
    if img:
        handle.remove()
    gen=[]
    for j in range(9):
        logits=out.logits[0,-1].float()
        logits.numpy().tofile(f'ref_{name}.{j}')
        token=int(logits.argmax())
        gen.append(token)
        if token in [cfg['text_config']['eos_token_id'],248046]: break
        out=model(input_ids=torch.tensor([[token]]),past_key_values=out.past_key_values,
                  use_cache=True,logits_to_keep=1)
    Path('stage/'+name+'.force').write_text(' '.join(map(str,gen)))
    refs[name]=dict(prompt=q,ids=ids,generated=gen,output=p.tokenizer.decode(gen))
    print(name,len(ids),gen,refs[name]['output'],flush=True)
(o/f'ref_{args.vision}.json').write_text(json.dumps(refs,indent=2,ensure_ascii=False))
