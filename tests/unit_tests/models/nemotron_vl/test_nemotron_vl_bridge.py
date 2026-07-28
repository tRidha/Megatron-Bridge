# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock

import torch
from torch import nn

from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.nemotron_vl.nemotron_vl_bridge import (
    NemotronVLBridge,
    RadioClassTokenMapping,
)
from megatron.bridge.models.nemotron_vl.nemotron_vl_provider import (
    NemotronVLModelProvider,
)


def _nano_3b_video_pretrained() -> Mock:
    llm_config = Mock(spec=[])
    llm_config.hybrid_override_pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    llm_config.num_hidden_layers = 52
    llm_config.hidden_size = 2688
    llm_config.intermediate_size = 1856
    llm_config.num_attention_heads = 32
    llm_config.num_key_value_heads = 2
    llm_config.head_dim = 128
    llm_config.initializer_range = 0.02
    llm_config.layer_norm_epsilon = 1e-5
    llm_config.vocab_size = 131072
    llm_config.max_position_embeddings = 262144
    llm_config.torch_dtype = "bfloat16"
    llm_config.use_bias = False
    llm_config.mamba_head_dim = 64
    llm_config.mamba_num_heads = 64
    llm_config.n_groups = 8
    llm_config.ssm_state_size = 128
    llm_config.n_routed_experts = 128
    llm_config.moe_intermediate_size = 1856
    llm_config.moe_shared_expert_intermediate_size = 3712
    llm_config.num_experts_per_tok = 6
    llm_config.routed_scaling_factor = 2.5

    vision_config = Mock(spec=[])
    vision_config.separate_video_embedder = True
    vision_config.video_temporal_patch_size = 2

    hf_config = Mock(spec=[])
    hf_config.llm_config = llm_config
    hf_config.projector_hidden_size = 20480
    hf_config.img_context_token_id = 18
    hf_config.vision_config = vision_config

    pretrained = Mock(spec=PreTrainedCausalLM)
    pretrained.config = hf_config
    return pretrained


def test_provider_bridge_maps_nano_3b_moe_video_config():
    provider = NemotronVLBridge().provider_bridge(_nano_3b_video_pretrained())
    provider.finalize()

    assert isinstance(provider, NemotronVLModelProvider)
    assert provider.num_layers == 52
    assert provider.mamba_head_dim == 64
    assert provider.mamba_num_heads == 64
    assert provider.mamba_num_groups == 8
    assert provider.mamba_state_dim == 128
    assert provider.num_moe_experts == 128
    assert provider.moe_ffn_hidden_size == 1856
    assert provider.moe_shared_expert_intermediate_size == 3712
    assert provider.moe_router_topk == 6
    assert provider.moe_router_topk_scaling_factor == 2.5
    assert provider.language_model_type == "nemotron6-moe"
    assert provider.image_token_index == 18
    assert provider.img_start_token_id == 19
    assert provider.img_end_token_id == 20
    assert provider.tokenizer_type == "nemotron6-moe"
    assert provider.use_vision_backbone_fp8_arch is False
    assert provider.dynamic_resolution is True
    assert provider.vision_class_token_len == 10
    assert provider.vision_proj_ffn_hidden_size == 20480
    assert provider.temporal_patch_dim == 2
    assert provider.separate_video_embedder is True
    assert provider.temporal_ckpt_compat is True


def test_mapping_registry_contains_moe_and_video_mappings():
    registry = NemotronVLBridge().mapping_registry()

    video = registry.hf_to_megatron_lookup(
        "vision_model.radio_model.model.patch_generator.video_embedder.weight"
    )
    router = registry.hf_to_megatron_lookup("language_model.backbone.layers.1.mixer.gate.weight")
    expert = registry.hf_to_megatron_lookup(
        "language_model.backbone.layers.1.mixer.experts.32.up_proj.weight"
    )
    shared_expert = registry.hf_to_megatron_lookup(
        "language_model.backbone.layers.1.mixer.shared_experts.down_proj.weight"
    )

    assert video.megatron_param == "llava_model.vision_model.video_embedder.weight"
    assert router.megatron_param == "llava_model.language_model.decoder.layers.1.mlp.router.weight"
    assert expert.megatron_param == "llava_model.language_model.decoder.layers.1.mlp.experts.linear_fc1.weight32"
    assert (
        shared_expert.megatron_param
        == "llava_model.language_model.decoder.layers.1.mlp.shared_experts.linear_fc2.weight"
    )


def test_radio_class_token_mapping_pads_and_round_trips():
    hf_weight = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    megatron_module = nn.Module()
    megatron_module.register_parameter("class_token", nn.Parameter(torch.empty(16, 3)))
    mapping = RadioClassTokenMapping(
        megatron_param="vision_model.class_token",
        hf_param="vision_model.radio_model.model.patch_generator.cls_token.token",
    )

    megatron_weight = mapping.hf_to_megatron(hf_weight, megatron_module)
    round_trip = mapping.megatron_to_hf(megatron_weight, megatron_module)

    assert megatron_weight.shape == (16, 3)
    assert torch.equal(megatron_weight[-10:], hf_weight)
    assert torch.equal(round_trip[str(mapping.hf_param)], hf_weight)
