# Copyright (C) 2024 MediaTek Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# ==================================================================================================
# 此文件已由本项目修改，适配 LFM2.5 的 ShortConv 缓存与静态图布局。
"""PyTorch LFM2.5 model (Liquid AI hybrid gated short-conv + GQA attention).

Reference implementation: huggingface/transformers `models/lfm2/modeling_lfm2.py`.
The pipeline's cache protocol is strictly per-layer K/V pairs, therefore conv layers
keep their (kernel-1)-frame sliding window in a non-persistent buffer and pass the
pipeline's K/V cache tensors through untouched.
"""

import mtk_quantization
import torch
import torch.nn.functional as F
from torch import nn

from ...utils import logger
from ..modeling_base import BaseModelChunk
from ..norm import LayerNorm, RMSNorm
from .attention import Attention
from .configuration_lfm25 import Lfm25Config
from .modeling_common import MLP, DecoderLayer, ModelChunk, Tail

np_random_seed_applied = True  # noqa: F841 (keep parity with other modeling files)


class Lfm25Attention(Attention):
    """LFM2.5 full-attention: standard GQA + QK RMSNorm + standard RoPE."""

    def __init__(self, config: Lfm25Config, lora, layer_idx, **kwargs):
        """Initializes the Lfm25Attention class.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object.
            layer_idx (int): The index of the layer.
            kwargs: All keyword arguments.
        """
        super().__init__(config, lora, layer_idx, **kwargs)


class Lfm25MLP(MLP):
    """LFM2.5 MLP: SwiGLU (checkpoint names w1/w3/w2 handled in state_dict mapping)."""

    def __init__(self, config: Lfm25Config, lora, layer_idx, **kwargs):
        """Initializes the Lfm25MLP class.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object.
            layer_idx (int): The index of the layer.
            kwargs: All keyword arguments.
        """
        super().__init__(config, lora, layer_idx, **kwargs)


class Lfm25ShortConv(nn.Module):
    """LFM2.5 gated short-convolution block.

    Math (identical to transformers' Lfm2ShortConv):
        BCx = in_proj(x) split into (B, C, x)
        h   = B * x
        h   = depthwise causal conv1d(h)   # kernel = conv_L_cache
        y   = C * h
        out = out_proj(y^T)

    Interface-compatible with Attention as used inside DecoderLayer:
    consumes `past_key` / `past_value` from inputs and returns them unchanged.
    The real conv state (last conv_L_cache-1 frames of `B * x`) lives in a
    non-persistent buffer so it is invisible to weight loading / state_dict.
    """

    def __init__(
        self,
        config: Lfm25Config,
        lora,
        layer_idx,
        jit_trace=False,  # noqa: ARG002 (interface parity with Attention)
        parallel_lora=False,  # noqa: ARG002
        use_single_bmm_attention=False,  # noqa: ARG002
    ):
        """Initializes the Lfm25ShortConv block.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object (unused, interface parity).
            layer_idx (int): The index of the layer.
            jit_trace (bool): Unused, interface parity.
            parallel_lora (bool): Unused, interface parity.
            use_single_bmm_attention (bool): Unused, interface parity.
        """
        super().__init__()
        self.config = config
        self.lora = lora
        self.layer_idx = layer_idx
        self.jit_trace = jit_trace
        self.use_split_mask = config.use_split_mask
        self.hidden_size = config.hidden_size
        self.conv_kernel_size = config.conv_L_cache

        self.in_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.conv_bias)
        self.conv = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=config.hidden_size,
            bias=config.conv_bias,
        )
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.conv_bias)

        # Sliding window of the last (kernel-1) frames of `B * x`
        self.register_buffer(
            'conv_state', torch.zeros(1, config.hidden_size, self.conv_kernel_size - 1), persistent=False
        )
        self._conv_state_ready = False

    def forward(self, hidden_states, *args, **inputs):  # noqa: ARG002 (lora/mask positional args)
        """Forward pass for the short conv block.

        Args:
            hidden_states (torch.Tensor): (B, T, H) input hidden states.
            args: Unused positional extras (infini/split mask/lora), interface parity.
            inputs (dict): Contains `past_key`/`past_value` (passed through untouched),
                plus `mask`/`cos`/`sin` which conv layers do not use.

        Returns:
            tuple: (output, past_key, past_value)
        """
        past_key = inputs.get('past_key')
        past_value = inputs.get('past_value')
        k = self.conv_kernel_size

        BCx = self.in_proj(hidden_states).transpose(-1, -2)  # (B, 3H, T)
        B_g, C_g, x_g = BCx.chunk(3, dim=-2)  # each (B, H, T)
        gated = B_g * x_g  # (B, H, T)

        T = gated.shape[-1]
        if self.jit_trace:
            # 仅适用 LFM2.5-230M，按时间顺序取环形缓存最后两帧。
            assert self.hidden_size == 1024 and k == 3 and self.config.num_key_value_heads == 8
            h = gated.transpose(1, 2)
            ck = h[:, :, :512].reshape(1, -1, 8, 64).transpose(1, 2)
            cv = h[:, :, 512:].reshape(1, -1, 8, 64).transpose(1, 2)
            hk = past_key[:, :, -2:, :].transpose(1, 2).reshape(1, 2, 512)
            hv = past_value[:, :, -2:, :].transpose(1, 2).reshape(1, 2, 512)
            buf = torch.cat([torch.cat([hk, hv], dim=2), h], dim=1)
            w = self.conv.weight[:, 0, :]
            out = buf[:, :-2, :] * w[:, 0] + buf[:, 1:-1, :] * w[:, 1] + h * w[:, 2]
            return self.out_proj(C_g.transpose(1, 2) * out), ck, cv
        elif (not self._conv_state_ready) or T > 1:
            # Prefill: causal conv with left zero-padding over the whole window
            out = F.conv1d(
                gated.to(self.conv.weight.dtype),
                self.conv.weight,
                self.conv.bias,
                padding=k - 1,
                groups=self.hidden_size,
            )[:, :, :T]
            self.conv_state.copy_(gated[:, :, -(k - 1) :].to(self.conv_state.dtype))
            if T > 1:
                self._conv_state_ready = True
        else:
            # Decode (single token): [conv_state, x] -> conv -> last step
            buf = torch.cat([self.conv_state.to(gated.dtype), gated], dim=-1)
            out = F.conv1d(buf, self.conv.weight, self.conv.bias, groups=self.hidden_size)[:, :, -1:]
            self.conv_state.copy_(buf[:, :, -(k - 1) :])

        y = (C_g * out).transpose(-1, -2)  # (B, T, H)
        y = self.out_proj(y)

        # 校准和导出的缓存采用相同布局。
        h = gated.transpose(1, 2)
        return (y, h[:, :, :512].reshape(1, -1, 8, 64).transpose(1, 2).contiguous(),
                h[:, :, 512:].reshape(1, -1, 8, 64).transpose(1, 2).contiguous())


class Lfm25DecoderLayer(DecoderLayer):
    """Full-attention decoder layer for LFM2.5 (operator_norm / ffn_norm)."""

    def __init__(self, config: Lfm25Config, lora, **kwargs):
        """Initializes the Lfm25DecoderLayer class.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object.
            kwargs: All keyword arguments.
        """
        kwargs.setdefault('attn_class', Lfm25Attention)
        kwargs.setdefault('mlp_class', Lfm25MLP)
        super().__init__(config, lora, **kwargs)


class Lfm25ConvDecoderLayer(DecoderLayer):
    """Conv decoder layer for LFM2.5: the `self_attn` slot holds Lfm25ShortConv."""

    def __init__(self, config: Lfm25Config, lora, **kwargs):
        """Initializes the Lfm25ConvDecoderLayer class.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object.
            kwargs: All keyword arguments.
        """
        kwargs.setdefault('attn_class', Lfm25ShortConv)
        kwargs.setdefault('mlp_class', Lfm25MLP)
        super().__init__(config, lora, **kwargs)


class Lfm25Tail(Tail):
    """LFM2.5 tail: final RMSNorm (`embedding_norm`) + tied lm_head."""

    def __init__(self, config: Lfm25Config, chunk_idx, **kwargs):
        """Initializes the Lfm25Tail class.

        Args:
            config: A Lfm25Config object.
            chunk_idx (int): Index of the chunk.
            kwargs: All keyword arguments.
        """
        super().__init__(config, chunk_idx, **kwargs)


class Lfm25ModelChunk(ModelChunk):
    """LFM2.5 Model Chunk: builds conv or attention decoder layers per `layer_types`."""

    def __init__(self, config: Lfm25Config, lora, **kwargs):
        """Initializes the Lfm25ModelChunk class.

        Args:
            config: A Lfm25Config object.
            lora (LoRA): LoRA object.
            kwargs: All keyword arguments (num_layers, first_layer_idx, chunk_idx,
                dtype, include_tail, jit_trace, parallel_lora, distribute_layers,
                use_single_bmm_attention).
        """
        # Bypass ModelChunk.__init__ (it builds a single decoder_class for all
        # layers); replicate its bookkeeping with per-layer class selection.
        BaseModelChunk.__init__(
            self,
            config,
            lora,
            kwargs['num_layers'],
            kwargs['first_layer_idx'],
            kwargs['chunk_idx'],
            kwargs.get('dtype', torch.float32),
            kwargs.get('include_tail', False),
            kwargs.get('jit_trace', False),
            kwargs.get('parallel_lora', False),
            kwargs.get('distribute_layers', True),
        )

        jit_trace = kwargs.get('jit_trace', False)
        parallel_lora = kwargs.get('parallel_lora', False)
        use_single_bmm_attention = kwargs.get('use_single_bmm_attention', False)
        self.use_single_bmm_attention = use_single_bmm_attention

        norm_class = RMSNorm if config.norm == 'RMSNorm' else LayerNorm
        self.layers = nn.ModuleList()
        for i in range(kwargs['num_layers']):
            layer_idx = kwargs['first_layer_idx'] + i
            if config.layer_types[layer_idx] == 'full_attention':
                decoder_cls = Lfm25DecoderLayer
            else:
                decoder_cls = Lfm25ConvDecoderLayer
            self.layers.append(
                decoder_cls(
                    config,
                    lora,
                    jit_trace=jit_trace,
                    layer_idx=layer_idx,
                    norm_class=norm_class,
                    parallel_lora=parallel_lora,
                    use_single_bmm_attention=use_single_bmm_attention,
                )
            )

        if config.use_stable_embedding and kwargs['first_layer_idx'] == 0:
            self.embed_layer_norm = LayerNorm(config.hidden_size).float()

        if self.include_tail:
            self.norm = norm_class(config.hidden_size, eps=config.norm_eps).float()
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size + config.lm_head_pad_size)

        self.infini_attention = config.infini_attention
        self.use_split_mask = config.use_split_mask

        self.expected_num_pos_emb_inputs = 4 if self.config.extra_input['sink_rope'] else 2
        self.expected_num_cache_inputs_per_layer = 2
        if self.infini_attention:
            self.expected_num_cache_inputs_per_layer += 2

        self.expected_num_cache_inputs = self.expected_num_cache_inputs_per_layer * kwargs['num_layers']

        self.expected_num_lora_inputs_per_layer = [0] * kwargs['num_layers']
        self.expected_num_lora_inputs = 0

        self.expected_num_inputs = (
            2
            + self.expected_num_pos_emb_inputs
            + self.expected_num_cache_inputs
            + self.expected_num_lora_inputs
            + int(self.infini_attention)
            + int(self.use_split_mask)
        )

        if self.support_quant_stub:
            self.stubs = nn.ModuleList(
                [mtk_quantization.pytorch.functional.QuantizerStub() for _ in range(self.expected_num_inputs)]
            )

    def _generate_default_state_dict_mapping(self):
        """Generates LFM2.5-specific state dict mapping (per-layer-type)."""
        state_dict_mapping = {}
        merged_state_dict_mapping = {}

        for inner_layer_idx, outer_layer_idx in enumerate(
            range(self.first_layer_idx, self.first_layer_idx + self.num_layers)
        ):
            is_attn = self.config.layer_types[outer_layer_idx] == 'full_attention'

            # Norms are identical for both layer types
            state_dict_mapping.update(
                {
                    f'{outer_layer_idx}_input_norm_weight': {
                        f'layers.{inner_layer_idx}.input_norm.weight': (
                            f'layers.{outer_layer_idx}.{self.norm_names["input"]}.weight'
                        )
                    },
                    f'{outer_layer_idx}_post_attn_norm_weight': {
                        f'layers.{inner_layer_idx}.post_attention_norm.weight': (
                            f'layers.{outer_layer_idx}.{self.norm_names["post_attn"]}.weight'
                        )
                    },
                }
            )

            # MLP (all layers): model mlp.{gate,up,down}_proj <- checkpoint feed_forward.{w1,w3,w2}
            # Bias entries are included so the loader zero-fills them (checkpoint has no biases).
            state_dict_mapping.update(
                {
                    f'{outer_layer_idx}_g_weight': {
                        f'layers.{inner_layer_idx}.mlp.gate_proj.weight': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["gate"]}.weight'
                        )
                    },
                    f'{outer_layer_idx}_g_bias': {
                        f'layers.{inner_layer_idx}.mlp.gate_proj.bias': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["gate"]}.bias'
                        )
                    },
                    f'{outer_layer_idx}_u_weight': {
                        f'layers.{inner_layer_idx}.mlp.up_proj.weight': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["up"]}.weight'
                        )
                    },
                    f'{outer_layer_idx}_u_bias': {
                        f'layers.{inner_layer_idx}.mlp.up_proj.bias': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["up"]}.bias'
                        )
                    },
                    f'{outer_layer_idx}_d_weight': {
                        f'layers.{inner_layer_idx}.mlp.down_proj.weight': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["down"]}.weight'
                        )
                    },
                    f'{outer_layer_idx}_d_bias': {
                        f'layers.{inner_layer_idx}.mlp.down_proj.bias': (
                            f'layers.{outer_layer_idx}.{self.config.mlp_ext["name"]}.{self.config.mlp_ext["down"]}.bias'
                        )
                    },
                }
            )

            if is_attn:
                ext = self.config.attn_ext
                attn_name = ext['name']
                state_dict_mapping.update(
                    {
                        f'{outer_layer_idx}_q_weight': {
                            f'layers.{inner_layer_idx}.self_attn.q_proj.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["q"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_q_bias': {
                            f'layers.{inner_layer_idx}.self_attn.q_proj.bias': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["q"]}.bias'
                            )
                        },
                        f'{outer_layer_idx}_k_weight': {
                            f'layers.{inner_layer_idx}.self_attn.k_proj.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["k"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_k_bias': {
                            f'layers.{inner_layer_idx}.self_attn.k_proj.bias': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["k"]}.bias'
                            )
                        },
                        f'{outer_layer_idx}_v_weight': {
                            f'layers.{inner_layer_idx}.self_attn.v_proj.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["v"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_v_bias': {
                            f'layers.{inner_layer_idx}.self_attn.v_proj.bias': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["v"]}.bias'
                            )
                        },
                        f'{outer_layer_idx}_o_weight': {
                            f'layers.{inner_layer_idx}.self_attn.o_proj.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["o"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_o_bias': {
                            f'layers.{inner_layer_idx}.self_attn.o_proj.bias': (
                                f'layers.{outer_layer_idx}.{attn_name}.{ext["o"]}.bias'
                            )
                        },
                        f'{outer_layer_idx}_q_norm_weight': {
                            f'layers.{inner_layer_idx}.self_attn.q_norm.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{self.norm_names["query"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_k_norm_weight': {
                            f'layers.{inner_layer_idx}.self_attn.k_norm.weight': (
                                f'layers.{outer_layer_idx}.{attn_name}.{self.norm_names["key"]}.weight'
                            )
                        },
                    }
                )
            else:
                ext = self.config.conv_ext
                conv_name = ext['name']
                state_dict_mapping.update(
                    {
                        f'{outer_layer_idx}_conv_in_proj_weight': {
                            f'layers.{inner_layer_idx}.self_attn.in_proj.weight': (
                                f'layers.{outer_layer_idx}.{conv_name}.{ext["in_proj"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_conv_depthwise_weight': {
                            f'layers.{inner_layer_idx}.self_attn.conv.weight': (
                                f'layers.{outer_layer_idx}.{conv_name}.{ext["conv"]}.weight'
                            )
                        },
                        f'{outer_layer_idx}_conv_out_proj_weight': {
                            f'layers.{inner_layer_idx}.self_attn.out_proj.weight': (
                                f'layers.{outer_layer_idx}.{conv_name}.{ext["out_proj"]}.weight'
                            )
                        },
                    }
                )

        if self.include_tail:
            state_dict_mapping.update(
                {
                    'final_norm_weight': {
                        'norm.weight': f'{self.norm_names["final"]}.weight'
                    },
                    'lm_head_weight': {
                        'lm_head.weight': f'{self.fc_names["tail"]["name"]}.weight'
                    },
                    'lm_head_bias': {
                        'lm_head.bias': f'{self.fc_names["tail"]["name"]}.bias'
                    },
                }
            )

        self.state_dict_mapping = state_dict_mapping
        self.merged_state_dict_mapping = merged_state_dict_mapping
