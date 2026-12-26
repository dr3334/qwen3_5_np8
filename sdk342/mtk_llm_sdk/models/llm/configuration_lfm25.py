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
"""Configuration of LFM2.5 (Liquid AI hybrid conv + attention model)."""

from ...utils import logger
from .configuration_common import CommonConfig


class Lfm25Config(CommonConfig):
    """Configuration class for the LFM2.5 model.

    LFM2.5 mixes gated short-convolution layers (`conv`) with standard GQA
    full-attention layers (`full_attention`), see config.json `layer_types`.
    Reference implementation: huggingface/transformers `models/lfm2/modeling_lfm2.py`.
    """

    def __init__(self, **kwargs):
        """Initializes the Lfm25Config class.

        Args:
            kwargs: Additional keyword arguments for configuration.

        Raises:
            RuntimeError: If the model_type is not 'lfm2.5'.
        """
        # LFM2.5 defaults
        kwargs.setdefault('use_qk_norm', True)  # q_layernorm / k_layernorm on head_dim
        kwargs.setdefault('tie_word_embeddings', True)  # lm_head tied to embed_tokens

        super().__init__(**kwargs)

        self.model_type = self.kwargs.pop('model_type', 'lfm2.5')
        if self.model_type != 'lfm2.5':
            logger.error(f'Expected model_type to be lfm2.5 but got {self.model_type} instead')

        self.layer_types = self.kwargs.pop('layer_types', None)
        if self.layer_types is None:
            logger.error('layer_types is required for lfm2.5 (list of "conv" / "full_attention")', err=KeyError)

        self.conv_L_cache = self.kwargs.pop('conv_L_cache', 3)
        self.conv_bias = self.kwargs.pop('conv_bias', False)

        # Model-side module names (inside mtk_llm_sdk classes)
        # NOTE: `o` is the model-side attribute name in Attention (self_attn.o_proj);
        #       the external checkpoint name for LFM2 attention output projection is `out_proj`.
        self.fc_names = {
            'attn': {
                'name': 'self_attn',
                'qkv': 'qkv_proj',
                'q': 'q_proj',
                'k': 'k_proj',
                'v': 'v_proj',
                'o': 'o_proj',
            },
            'mlp': {
                'name': 'mlp',
                'gate': 'gate_proj',
                'up': 'up_proj',
                'down': 'down_proj',
                'gateup': 'gate_up_proj',
            },
            'tail': {'name': 'lm_head'},
        }
        self.norm_names = {
            'stable_embedding': 'embed_layer_norm',
            'input': 'operator_norm',
            'post_attn': 'ffn_norm',
            'final': 'embedding_norm',
            'query': 'q_layernorm',
            'key': 'k_layernorm',
        }

        # External (checkpoint-side) naming of the FC layers that differs from model-side names
        self.attn_ext = {
            'name': 'self_attn',
            'q': 'q_proj',
            'k': 'k_proj',
            'v': 'v_proj',
            'o': 'out_proj',  # LFM2 names it out_proj
        }
        self.mlp_ext = {
            'name': 'feed_forward',
            'gate': 'w1',  # silu branch
            'up': 'w3',
            'down': 'w2',
        }
        self.conv_ext = {
            'name': 'conv',
            'in_proj': 'in_proj',
            'conv': 'conv',
            'out_proj': 'out_proj',
        }

        if self.kwargs.pop('verbose', True):
            self.print_config()
            self.print_unused_kwargs()
