"""SDK 3.4.2 分段执行模型。仅从索引读取当前路径需要的权重。"""
import json, math
from pathlib import Path
import torch
from safetensors import safe_open

class Dense35:
    def __init__(self,root,vision):
        self.root=Path(root)
        self.cfg=json.loads((self.root/'config.json').read_bytes())
        self.c=c=self.cfg['text_config']
        self.vision=vision
        assert self.cfg['model_type']=='qwen3_5' and c['model_type']=='qwen3_5_text'
        assert not c.get('num_experts') and c['attn_output_gate'] and not c['attention_bias']
        assert c['hidden_act']=='silu' and c['rope_parameters']['mrope_interleaved']
        assert c['num_hidden_layers']==len(c['layer_types'])
        assert set(c['layer_types'])=={'full_attention','linear_attention'}
        assert c['linear_num_value_heads']%c['linear_num_key_heads']==0
        assert c['num_attention_heads']%c['num_key_value_heads']==0
        index=self.root/'model.safetensors.index.json'
        self.files=json.loads(index.read_bytes())['weight_map'] if index.exists() else {}
        self.loaded=set()
        if vision:
            v=self.cfg['vision_config']
            assert not v.get('deepstack_visual_indexes') and v['out_hidden_size']==c['hidden_size']
            assert (v['in_channels'],v['temporal_patch_size'],v['patch_size'],v['spatial_merge_size'])==(3,2,16,2)
            assert v['hidden_act']=='gelu_pytorch_tanh'
    def get(self,key):
        assert self.vision or not key.startswith('model.visual.')
        with safe_open(self.root/self.files.get(key,'model.safetensors'),framework='pt') as f:
            self.loaded.add(key)
            return f.get_tensor(key)
    def projections(self):
        for i,kind in enumerate(self.c['layer_types']):
            base=f'model.language_model.layers.{i}.'
            la=kind=='linear_attention'
            p=base+('linear_attn.' if la else 'self_attn.')
            names=['in_proj_'+k for k in ['qkv','z','b','a']] if la else ['q_proj','k_proj','v_proj']
            yield f'l{i}q',[p+k for k in names],128
            yield f'l{i}o',[p+('out_proj' if la else 'o_proj')],128
            yield f'l{i}g',[base+'mlp.'+k+'_proj' for k in ('gate','up','down')],128
        key='model.language_model.embed_tokens' if self.c.get('tie_word_embeddings',self.cfg.get('tie_word_embeddings',False)) else 'lm_head'
        for i in range(0,self.c['vocab_size'],65536):
            yield f'h{i//65536}',[key],1
        if self.vision:
            yield 'patch',['model.visual.patch_embed.proj'],256
            for i in range(self.cfg['vision_config']['depth']):
                for suffix,key in zip('qogd',['attn.qkv','attn.proj','mlp.linear_fc1','mlp.linear_fc2']):
                    yield f'v{i}{suffix}',[f'model.visual.blocks.{i}.'+key],256
            for i in [1,2]:
                yield 'merge'+str(i),[f'model.visual.merger.linear_fc{i}'],64

    def module(self,name,keys):
        if name.startswith('l') and name.endswith('g'):
            return Qwen35MLP(*(self.module('fc',[key]) for key in keys)).eval()
        w=[self.get(k+'.weight') for k in keys]
        if name.startswith('h'):
            offset=int(name[1:])*65536
            w=[w[0][offset:offset+65536]]
        weight=torch.cat(w).flatten(1).float()
        vision=keys[0].startswith('model.visual.')
        with torch.device('meta'):
            fc=torch.nn.Linear(weight.shape[1],weight.shape[0],bias=vision)
        fc.weight=torch.nn.Parameter(weight,requires_grad=False)
        if vision:
            fc.bias=torch.nn.Parameter(self.get(keys[0]+'.bias').float(),requires_grad=False)
        return fc.eval()

    def assets(self,out):
        c=self.c
        r=c['rope_parameters']
        v=self.cfg['vision_config'] if self.vision else {}
        args=[c[k] for k in ['hidden_size','intermediate_size','num_attention_heads','num_key_value_heads',
            'head_dim','linear_num_key_heads','linear_num_value_heads','linear_key_head_dim','linear_value_head_dim',
            'linear_conv_kernel_dim','vocab_size','num_hidden_layers','rms_norm_eps']]
        args += [r['rope_theta'],int(c['head_dim']*r['partial_rotary_factor']),*r['mrope_section'],
                 self.cfg['image_token_id'],c['eos_token_id']]
        args += [v.get(k,0) for k in ['depth','num_heads','hidden_size','intermediate_size']]
        args += [int(k=='linear_attention') for k in c['layer_types']]
        (out/'params').write_text(' '.join(map(str,args))+'\n')
        base='model.language_model.'
        self.get(base+'embed_tokens.weight').to(torch.bfloat16).view(torch.int16).numpy().tofile(out/'emb.bf16')
        with (out/'text.f32').open('wb') as f:
            def dump(k):
                self.get(k).float().numpy().tofile(f)
            dump(base+'norm.weight')
            for i,kind in enumerate(c['layer_types']):
                b=base+f'layers.{i}.'
                dump(b+'input_layernorm.weight')
                dump(b+'post_attention_layernorm.weight')
                if kind=='linear_attention':
                    for suffix in ('conv1d.weight','A_log','dt_bias','norm.weight'):
                        dump(b+'linear_attn.'+suffix)
                else:
                    for suffix in ('q_norm.weight','k_norm.weight'):
                        dump(b+'self_attn.'+suffix)
        if self.vision:
            with (out/'vision.f32').open('wb') as f:
                # 预计算固定 256x256 的学习位置插值，按每组 2x2 排列。
                n=math.isqrt(v['num_position_embeddings'])
                pos=self.get('model.visual.pos_embed.weight').float().T.reshape(1,-1,n,n)
                pos=torch.nn.functional.interpolate(pos,(16,16),mode='bilinear',align_corners=True)
                pos.reshape(-1,8,2,8,2).permute(1,3,2,4,0).contiguous().numpy().tofile(f)
                for i in range(v['depth']):
                    for k in ('norm1','norm2'):
                        for suffix in ('weight','bias'):
                            dump(f'model.visual.blocks.{i}.{k}.{suffix}')
                for suffix in ('weight','bias'):
                    dump('model.visual.merger.norm.'+suffix)

REGISTRY={'qwen3_5':Dense35}

class Qwen35MLP(torch.nn.Module):
    def __init__(self,gate,up,down):
        super().__init__()
        self.gate_proj,self.up_proj,self.down_proj=gate,up,down
        self.in_features,self.out_features=gate.in_features,down.out_features
    def forward(self,x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))*self.up_proj(x))

from ..modeling_base import BaseModelChunk, BaseModelTail
from torch import nn
from torch.nn import functional as F

class RMS(nn.Module):
    def __init__(self,d,eps,offset=1):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(d))
        self.eps,self.offset=eps,offset
    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*(self.weight+self.offset)

def fc(d,h):
    return nn.Linear(d,h,bias=False)

class Qwen35Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        d,h,b,a=c.hidden_size,c.num_attention_heads,c.num_key_value_heads,c.head_dim
        self.q_proj,self.k_proj,self.v_proj,self.o_proj=fc(d,2*h*a),fc(d,b*a),fc(d,b*a),fc(h*a,d)
        self.q_norm,self.k_norm=RMS(a,c.norm_eps),RMS(a,c.norm_eps)
        rope=c.rope_parameters
        n=int(a*rope['partial_rotary_factor'])//2
        axis=[j%3 if j<3*rope['mrope_section'][j%3] else 0 for j in range(n)]
        self.register_buffer('axis',torch.tensor(axis),persistent=False)
        self.register_buffer('freq',rope['rope_theta']**(-torch.arange(n).float()/n),persistent=False)
        self.half=n
    def forward(self,x,pos,keys,values):
        a,h,b=self.c.head_dim,self.c.num_attention_heads,self.c.num_key_value_heads
        n=x.size(1)
        q,z=self.q_proj(x).reshape(1,n,h,2*a).chunk(2,-1)
        k,v=[fn(x).reshape(1,n,b,a) for fn in (self.k_proj,self.v_proj)]
        angle=(pos.index_select(1,self.axis)*self.freq)[None,:,None,:]
        def rotate(t):
            u,w,rest=t.split([self.half,self.half,a-2*self.half],-1)
            return torch.cat([u*angle.cos()-w*angle.sin(),w*angle.cos()+u*angle.sin(),rest],-1)
        q=rotate(self.q_norm(q)).transpose(1,2)
        keys=torch.cat((keys,rotate(self.k_norm(k)).transpose(1,2)),2)
        values=torch.cat((values,v.transpose(1,2)),2)
        key,val=[t.repeat_interleave(h//b,1) for t in (keys,values)]
        score=(q@key.transpose(2,3))*(a**-0.5)
        m=keys.size(2)
        mask=torch.arange(m)[None,:]>(torch.arange(n)[:,None]+m-n)
        y=score.masked_fill(mask,float('-inf')).softmax(-1)@val
        return self.o_proj((y.transpose(1,2)*z.sigmoid()).flatten(2)),keys,values

class Qwen35DeltaNet(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.k,self.h=c.linear_num_key_heads,c.linear_num_value_heads
        self.r,self.s=c.linear_key_head_dim,c.linear_value_head_dim
        self.width=2*self.k*self.r+self.h*self.s
        d,t=c.hidden_size,c.linear_conv_kernel_dim
        self.in_proj_qkv,self.in_proj_z=fc(d,self.width),fc(d,self.h*self.s)
        self.in_proj_b,self.in_proj_a=fc(d,self.h),fc(d,self.h)
        self.conv1d=nn.Conv1d(self.width,self.width,t,groups=self.width,bias=False)
        self.dt_bias=nn.Parameter(torch.zeros(self.h))
        self.A_log=nn.Parameter(torch.zeros(self.h))
        self.norm=RMS(self.s,c.norm_eps,0)
        self.out_proj=fc(self.h*self.s,d)
    def forward(self,x,pos,history,state):
        seq=torch.cat([history,self.in_proj_qkv(x).transpose(1,2)],2)
        qkv=F.silu(self.conv1d(seq)).transpose(1,2)
        q,k,v=qkv.split([self.k*self.r,self.k*self.r,self.h*self.s],-1)
        def unit(t):
            t=t.reshape(1,-1,self.k,self.r).repeat_interleave(self.h//self.k,2)
            return t*torch.rsqrt(t.square().sum(-1,keepdim=True)+1e-6)
        q,k=unit(q)*(self.r**-0.5),unit(k)
        v=v.reshape(1,-1,self.h,self.s)
        beta=self.in_proj_b(x).sigmoid()
        decay=(-self.A_log.exp()*F.softplus(self.in_proj_a(x)+self.dt_bias)).exp()
        outs=[]
        for i in range(x.size(1)):
            state=state*decay[:,i,:,None,None]
            ki=k[:,i,:,:,None]
            err=(v[:,i]-(state*ki).sum(-2))*beta[:,i,:,None]
            state=state+ki*err.unsqueeze(-2)
            outs.append((state*q[:,i,:,:,None]).sum(-2))
        y=self.norm(torch.stack(outs,1)).flatten(2)*F.silu(self.in_proj_z(x))
        return self.out_proj(y),seq[:,:,x.size(1):].contiguous(),state

class Qwen35DecoderLayer(nn.Module):
    def __init__(self,c,i):
        super().__init__()
        d,f=c.hidden_size,c.intermediate_size
        self.input_layernorm=RMS(d,c.norm_eps)
        self.post_attention_layernorm=RMS(d,c.norm_eps)
        self.mlp=Qwen35MLP(fc(d,f),fc(d,f),fc(f,d))
        self.linear=c.layer_types[i]=='linear_attention'
        if self.linear:self.linear_attn=Qwen35DeltaNet(c)
        else:self.self_attn=Qwen35Attention(c)
    def forward(self,x,pos,a,b):
        attn=self.linear_attn if self.linear else self.self_attn
        y,a,b=attn(self.input_layernorm(x),pos,a,b)
        x=x+y
        return x+self.mlp(self.post_attention_layernorm(x)),a,b

class SDKInputs:
    def get_ptq_inputs(self,args,exp_name=None,lora_inputs=None,calib_lora_map=None,
                       eval_lora_map=None,has_encoder=False):
        # SDK 3.4.2 实际调用的是可重复调用的生成器函数，按 chunk 分目录读取。
        import numpy as np
        def batches(dataset):
            if dataset is None:return
            if dataset=='fake':
                yield [x.numpy() for x in self.get_jit_trace_inputs()]
                return
            path=Path(dataset)/'llm'/f'chunk_{self.chunk_idx}'
            for f in sorted(path.glob('*.npz')):
                with np.load(f,allow_pickle=False) as data:
                    names=['hidden_states']
                    if isinstance(self,BaseModelChunk):
                        names+=['positions']+[f'cache_{i}' for i in range(self.num_layers*2)]
                    yield [data[k] for k in names]
        first=next(batches(args.calibration_dataset),None)
        if first is None:raise ValueError('缺少校准文件')
        shapes=[list(x.shape) for x in first]
        def stream(dataset):
            def generate():
                for batch in batches(dataset):
                    if [list(x.shape) for x in batch]!=shapes:
                        raise ValueError('同一静态图必须使用相同的输入形状')
                    yield batch
            return generate
        return shapes,[None]*len(shapes),stream(args.calibration_dataset),stream(args.evaluation_dataset)
    def load_weights(self,state_dict,state_dict_start_idx=None,quant_config=None):
        if quant_config is not None:raise ValueError('仅加载浮点原权重')
        if state_dict_start_idx is not None and state_dict_start_idx!=getattr(self,'first_layer_idx',0):
            raise ValueError('chunk offset')
        get=state_dict.get if isinstance(state_dict,Dense35) else state_dict.__getitem__
        self.load_state_dict({k:get(v).to(self.dtype) for row in self.state_dict_mapping.values()
                              for k,v in row.items()},strict=True,assign=True)
        return self

class Qwen35Tail(SDKInputs,BaseModelTail):
    def __init__(self,config,chunk_idx=0,**kwargs):
        super().__init__(config,chunk_idx,**kwargs)
        with torch.device('meta'):
            self.norm=RMS(config.hidden_size,config.norm_eps)
            self.lm_head=fc(config.hidden_size,config.vocab_size)
    def _generate_default_state_dict_mapping(self):
        self.state_dict_mapping={'norm':{'norm.weight':'model.language_model.norm.weight'},
                                 'head':{'lm_head.weight':self.config.head_key}}
    def forward(self,x):
        return self.lm_head(self.norm(x[:,-1:]))
    def get_jit_trace_inputs(self,num_token=1):
        return (torch.zeros(1,num_token,self.config.hidden_size,dtype=self.dtype),)

class Qwen35ModelChunk(SDKInputs,BaseModelChunk):
    def __init__(self,config,lora=None,num_layers=None,first_layer_idx=0,chunk_idx=0,**kwargs):
        if lora is not None:raise ValueError('LoRA')
        super().__init__(config,None,num_layers or config.num_hidden_layers,first_layer_idx,chunk_idx,**kwargs)
        self.layers=nn.ModuleList(Qwen35DecoderLayer(config,first_layer_idx+i) for i in range(self.num_layers))
        if self.include_tail:self.tail=Qwen35Tail(config,dtype=self.dtype)
        self._generate_default_state_dict_mapping()
    def _generate_default_state_dict_mapping(self):
        self.state_dict_mapping={}
        for i,layer in enumerate(self.layers):
            for k in layer.state_dict():
                key=f'layers.{i}.{k}'
                self.state_dict_mapping[key]={key:f'model.language_model.layers.{self.first_layer_idx+i}.{k}'}
        if hasattr(self,'tail'):
            for label,row in self.tail.state_dict_mapping.items():
                self.state_dict_mapping[label]={'tail.'+k:v for k,v in row.items()}
    def forward(self,x,pos,*cache):
        out=[]
        for i,layer in enumerate(self.layers):
            x,a,b=layer(x,pos,*cache[2*i:2*i+2])
            out.extend([a,b])
        return (self.tail(x) if self.include_tail else x,*out)
    def get_jit_trace_inputs(self,num_token=1,cache_size=0):
        c=self.config
        zeros=lambda *dims:torch.zeros(*dims,dtype=self.dtype)
        data=[zeros(1,num_token,c.hidden_size),torch.arange(cache_size,cache_size+num_token)[:,None].repeat(1,3)]
        for layer in self.layers:
            if layer.linear:
                m=layer.linear_attn
                data.extend([zeros(1,m.width,c.linear_conv_kernel_dim-1),zeros(1,m.h,m.r,m.s)])
            else:
                data.extend(zeros(1,c.num_key_value_heads,cache_size,c.head_dim) for _ in range(2))
        return tuple(data)
