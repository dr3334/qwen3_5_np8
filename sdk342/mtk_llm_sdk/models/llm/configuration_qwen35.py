from .configuration_common import CommonConfig


class Qwen35Config(CommonConfig):
    """CommonConfig 继承 SDK BaseLLMConfig，保留原始层序与独立 head_dim。"""
    def __init__(self, **kwargs):
        cfg = dict(kwargs.get('text_config', kwargs))
        if kwargs.get('model_type') != 'qwen3_5' or cfg.get('num_experts'):
            raise ValueError('仅支持 Qwen3.5 Dense')
        cfg['model_type'] = 'qwen3_5'
        cfg.setdefault('tie_word_embeddings', kwargs.get('tie_word_embeddings', False))
        cfg['embedding_key'] = 'model.language_model.embed_tokens.weight'
        cfg['use_qk_norm'] = True
        cfg['rope_theta'] = cfg['rope_parameters']['rope_theta']
        super().__init__(**cfg)
        self.model_type = 'qwen3_5'
        for k in ('linear_conv_kernel_dim','linear_num_key_heads','linear_num_value_heads',
                  'linear_key_head_dim','linear_value_head_dim','rope_parameters','layer_types'):
            setattr(self,k,cfg[k])
        if len(self.layer_types)!=self.num_hidden_layers or not set(self.layer_types)<={
                'full_attention','linear_attention'}:
            raise ValueError('layer_types')
        if self.linear_num_value_heads%self.linear_num_key_heads or not cfg['attn_output_gate']:
            raise ValueError('attention layout')
        self.fc_names = {
            'attn':dict(name='self_attn',q='q_proj',k='k_proj',v='v_proj',o='o_proj'),
            'mlp':dict(name='mlp',gate='gate_proj',up='up_proj',down='down_proj'),
            'tail':dict(name='lm_head')}
        self.delta_names = dict(name='linear_attn',qkv='in_proj_qkv',z='in_proj_z',
                                b='in_proj_b',a='in_proj_a',o='out_proj')
        self.norm_names = dict(input='input_layernorm',post_attn='post_attention_layernorm',
                               final='norm',query='q_norm',key='k_norm',delta='linear_attn.norm')
        self.head_key = self.embedding_key if self.tie_word_embeddings else 'lm_head.weight'
        if kwargs.get('verbose',False):
            self.print_config()
