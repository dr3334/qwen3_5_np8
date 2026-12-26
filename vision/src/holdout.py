"""八张未参加校准/精度选择的样图。系统 Python 只读取 wheel 中的图片，不安装包。"""
import argparse
from datetime import datetime
import io
import json
import os
from pathlib import Path
import zipfile
from PIL import Image
from run import ROOT, E, Titan, Tokenizer, check, digest, encode

DATA = E/'holdout'
SAMPLES = {'chelsea.png':'cat','coffee.png':'coffee','horse.png':'horse','rocket.jpg':'rocket',
           'motorcycle_left.png':'motorcycle','astronaut.png':'astronaut','coins.png':'coins','grass.png':'grass'}
PROMPT = ('Which single label best describes the image? Choose from: astronaut, grass, rocket, coffee, '
          'horse, coins, motorcycle, cat. Output only the label in lowercase.')
WHEEL = '39ee0af13435c57351a3397eb379e72164ff85161923eec0c38849fecf1b4764'


def prepare(wheel):
    check(digest(wheel)==WHEEL,'请使用记录的 scikit-image 0.24.0 cp310 x86_64 公开样例包')
    DATA.mkdir(parents=True,exist_ok=True)
    ids = encode(Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json')),PROMPT,True)
    (DATA/'holdout.ids').write_text(' '.join(map(str,ids)))
    rows = []
    with zipfile.ZipFile(wheel) as z:
        for key,answer in SAMPLES.items():
            name = 'skimage/data/'+key
            data = z.read(name)
            with Image.open(io.BytesIO(data)) as im:
                x = im.convert('RGB').resize((256,256), Image.Resampling.BICUBIC)
            path = DATA/(answer+'.rgb')
            path.write_bytes(x.tobytes())
            rows.append(dict(origin=name,expected=answer,rgb_sha256=digest(path)))
    (DATA/'samples.json').write_text(json.dumps(dict(wheel=wheel.name,sha256=WHEEL,images=rows,
                   prompt=PROMPT,prompt_tokens=len(ids)),indent=2)+'\n')
    print('PASS',len(rows),'samples,',len(ids),'tokens',flush=True)


def reference():
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    model_path=ROOT/'models/Qwen3.5-0.8B'
    p=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    rows = []
    for answer in SAMPLES.values():
        im=Image.frombytes('RGB',(256,256),(DATA/(answer+'.rgb')).read_bytes())
        content=[dict(type='image',image=im),dict(type='text',text=PROMPT)]
        chat=p.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)
        inputs=dict(p(text=[chat],images=[im],return_tensors='pt'))
        check(inputs['input_ids'][0].tolist()==list(map(int,(DATA/'holdout.ids').read_text().split())),
              '实际 tokenizer 和测试模板不一致')
        def dump(m,i,r):
            r.pooler_output.float().numpy().tofile(DATA/(answer+'.vis'))
        hook=model.model.visual.register_forward_hook(dump)
        model.model.rope_deltas=None
        out=model(**inputs,use_cache=True,logits_to_keep=1)
        hook.remove()
        ids=[]
        for i in range(5):
            token=int(out.logits[0,-1,:248070].argmax())
            ids.append(token)
            if token in (248044,248046) or i==4:
                break
            out=model(input_ids=torch.tensor([[token]]),past_key_values=out.past_key_values,
                      use_cache=True,logits_to_keep=1)
        answer_text=p.tokenizer.decode(ids,skip_special_tokens=True)
        row=dict(expected=answer,output=answer_text,ids=ids,match=answer_text.strip()==answer,
                 cosine=1.,vis_sha256=digest(DATA/(answer+'.vis')))
        rows.append(row)
        print(row,flush=True)
    (DATA/'fp32.json').write_text(json.dumps(dict(transformers=transformers.__version__,rows=rows),indent=2)+'\n')


def measure(args):
    from sensitivity import score
    folder=E/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    print(folder,flush=True)
    tok=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
    d=Titan(args.serial,folder)
    d.deploy('on',1,args.precision,args.base_run)
    refs=json.loads((DATA/'fp32.json').read_text())['rows']
    rows=[]
    for record,ref in zip(json.loads((DATA/'samples.json').read_text())['images'],refs):
        answer=record['expected']
        pic=DATA/(answer+'.rgb')
        check(answer==ref['expected'] and digest(pic)==record['rgb_sha256'] and
              digest(DATA/(answer+'.vis'))==ref['vis_sha256'],'样本或参考变更')
        r,=d.run(answer,'on',1,4,[DATA/'holdout.ids'],[pic],0,tok,args.precision,True)
        row=dict(expected=answer,output=r['output'],ids=r['generated'],match=r['output'].strip()==answer,
                 cosine=score(folder/(answer+'.vis'),DATA/(answer+'.vis')),vis_sha256=digest(folder/(answer+'.vis')))
        rows.append(row)
    check(len(rows)==len(SAMPLES),'样本数量错误')
    result=dict(precision=args.precision,run=folder.name,rows=rows,correct=sum(r['match'] for r in rows))
    (folder/'holdout.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',args.precision,folder.name,result['correct'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','reference','measure'])
    p.add_argument('--wheel',type=Path)
    p.add_argument('--precision',choices=['w4','mix','w8','cal4'],default='w4')
    p.add_argument('--serial',default='YOUR_ADB_SERIAL')
    p.add_argument('--base-run')
    a=p.parse_args()
    if a.mode=='prepare':
        prepare(a.wheel)
    elif a.mode=='reference':
        reference()
    else:
        measure(a)
