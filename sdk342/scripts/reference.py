from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import json, torch, sys
m=sys.argv[1]
w=Path(__file__).parent
t=AutoTokenizer.from_pretrained(m)
model=AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32, attn_implementation='eager').eval()
refs={}
with torch.inference_mode():
    for name,prompt,chat in [('paris','The capital of France is',False),('zh','用一句话介绍你自己。',True),('math','What is 2 + 2? Give just the number.',True),('zh2','法国的首都是哪里？',True),('en','What is the capital of Japan?',True)]:
        if chat:
            text=t.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
            ids=t.encode(text,add_special_tokens=False)
        else: ids=t.encode(prompt)
        x=torch.tensor([ids])
        result=model.generate(x,do_sample=False,max_new_tokens=32,pad_token_id=0,eos_token_id=7)[0,len(ids):].tolist()
        refs[name]=dict(prompt=prompt,ids=ids,hf=result,hf_text=t.decode(result))
        (w/(name+'.ids')).write_text(' '.join(map(str,ids)))
        print(name,ids,result,t.decode(result))
(w/'refs.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
