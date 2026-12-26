"""独立 CPU FP32 参考，使用与板测相同的 token。只打开语言参数。"""
import json,os,sys,re,time,hashlib
from pathlib import Path
import torch,transformers,numpy as np
from safetensors import safe_open
from transformers import AutoProcessor,Qwen3_5ForCausalLM,Qwen3_5TextConfig
m=Path(os.environ['M'])
cfg=json.loads((m/'config.json').read_bytes())
assert cfg['model_type']=='qwen3_5'
torch.set_num_threads(4)
torch.set_grad_enabled(False)
p=AutoProcessor.from_pretrained(m,local_files_only=True)
tc=Qwen3_5TextConfig.from_dict(cfg['text_config'])
tc.tie_word_embeddings=cfg['text_config'].get('tie_word_embeddings',cfg.get('tie_word_embeddings',False))
tc._attn_implementation='eager'
with torch.device('cpu'):model=Qwen3_5ForCausalLM(tc)
state={}
index=json.loads((m/'model.safetensors.index.json').read_bytes())['weight_map']
for file in sorted(set(index.values())):
    with safe_open(m/file,framework='pt') as f:
        for k in f.keys():
            if k.startswith('model.language_model.') or k=='lm_head.weight':
                state[k.replace('model.language_model.','model.')]=f.get_tensor(k).float()
if tc.tie_word_embeddings:state.setdefault('lm_head.weight',state['model.embed_tokens.weight'])
model.load_state_dict(state,assign=True)
model.eval()
del state
print('reference',torch.__version__,transformers.__version__,m,flush=True)
def text(q):
    s=p.apply_chat_template([dict(role='user',content=[dict(type='text',text=q)])],tokenize=False,
                             add_generation_prompt=True,enable_thinking=False)
    return p.tokenizer(s,return_tensors='pt').input_ids[0].tolist()
