"""用官方视觉模型采集独立校准图像的 51 个投影输入。与 SDK 环境隔离。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from PIL import Image, ImageOps
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from holdout import WHEEL, SAMPLES
from run import check, digest


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wheel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    root=Path(os.environ['M'])
    check(digest(args.wheel)==WHEEL,'校准样例版本不符')
    raw=json.loads((root/'config.json').read_text())
    cfg=Qwen3_5VisionConfig(**raw['vision_config'])
    cfg._attn_implementation='eager'
    torch.set_num_threads(4)
    model=Qwen3_5VisionModel(cfg).eval()
    weights={}
    with safe_open(root/'model.safetensors-00001-of-00001.safetensors',framework='pt') as f:
        for k in f.keys():
            if k.startswith('model.visual.'):
                weights[k.removeprefix('model.visual.')]=f.get_tensor(k).float()
    model.load_state_dict(weights,strict=True)
    del weights
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    values={}
    def attach(tag,m):
        def save(_m,x):
            arr=x[0].detach().reshape(-1,x[0].shape[-1]).float()
            check(bool(torch.isfinite(arr).all()),'激活异常 '+tag)
            values[tag]=arr.half().numpy()
        m.register_forward_pre_hook(save)
    attach('patch',model.patch_embed)
    for i,block in enumerate(model.blocks):
        for key,m in zip('qogd',[block.attn.qkv,block.attn.proj,block.mlp.linear_fc1,block.mlp.linear_fc2]):
            attach(f'v{i}{key}',m)
    attach('merge1',model.merger.linear_fc1)
    attach('merge2',model.merger.linear_fc2)
    # 与独立评估的八张图、狗图和肖像均无重叠。只取固定 256×256 的投影激活。
    names=['brick.png','camera.png','clock_motion.png','color.png','gravel.png','hubble_deep_field.jpg',
           'logo.png','moon.png','page.png','text.png','chessboard_RGB.png','chessboard_GRAY.png']
    check(set(names).isdisjoint(SAMPLES),'校准和评估图片重叠')
    sources=[]
    def capture(im,name):
        a=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BICUBIC))
        # 复制时间维度。空间顺序与 vision.h 的 2×2 token 分组一致。
        a=a.reshape(8,2,16,8,2,16,3).transpose(0,3,1,4,6,2,5).reshape(256,3,1,16,16)
        x=torch.from_numpy(a.copy()).float().expand(-1,-1,2,-1,-1).reshape(256,1536)/127.5-1.
        values.clear()
        y=model(x,grid_thw=torch.tensor([[1,16,16]])).pooler_output
        check(tuple(y.shape)==(64,1024) and len(values)==51 and bool(torch.isfinite(y).all()),'采样数量或形状异常')
        for tag,v in values.items():
            check(v.shape[0]==(64 if tag.startswith('merge') else 256),'激活长度异常 '+tag)
            with (out/(tag+'.f16')).open('ab' if sources else 'wb') as f:
                v.tofile(f)
        sources.append(dict(name=name,sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest()))
        print(len(sources),name,flush=True)
    with zipfile.ZipFile(args.wheel) as z:
        for key in names:
            with Image.open(io.BytesIO(z.read('skimage/data/'+key))) as im:
                capture(im,key)
                capture(ImageOps.mirror(im.convert('RGB')),key+' flipped')
    for color in ['white','black','orange','green']:
        capture(Image.new('RGB',(256,256),color),'solid '+color)
    stats=dict(sources=sources,files={k:digest(out/(k+'.f16')) for k in values},
               inputs=len(sources),weights_loaded='model.visual only',precisions='FP32 -> FP16 activation samples')
    (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('PASS',len(values),'projections',flush=True)


if __name__=='__main__':
    main()
