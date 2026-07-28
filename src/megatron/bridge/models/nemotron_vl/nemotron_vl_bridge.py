# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import torch
from megatron.core.activations import squared_relu

from megatron.bridge.models import ColumnParallelMapping, RowParallelMapping
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    MambaConv1dMapping,
    MambaInProjMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.nemotron_vl.modeling_nemotron_vl import NemotronVLModel
from megatron.bridge.models.nemotron_vl.nemotron_vl_provider import NemotronVLModelProvider


class RadioClassTokenMapping(ReplicatedMapping):
    """Convert RADIO class tokens between HF and MCore's padded layout."""

    def __init__(self, megatron_param: str, hf_param: str, *, hf_class_token_len: int = 10):
        super().__init__(megatron_param=megatron_param, hf_param=hf_param)
        self.hf_class_token_len = hf_class_token_len

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module) -> torch.Tensor:
        if hf_weights.shape[0] != self.hf_class_token_len:
            raise ValueError(
                f"Expected {self.hf_class_token_len} HF RADIO class tokens, got shape {tuple(hf_weights.shape)}"
            )

        target_param = getattr(megatron_module, self.megatron_param.rsplit(".", 1)[-1])
        target_class_token_len = target_param.shape[0]
        if target_class_token_len < self.hf_class_token_len:
            raise ValueError(
                "MCore RADIO class-token dimension cannot be smaller than the HF checkpoint: "
                f"{target_class_token_len} < {self.hf_class_token_len}"
            )

        if target_class_token_len > self.hf_class_token_len:
            pad_shape = (target_class_token_len - self.hf_class_token_len, *hf_weights.shape[1:])
            padding = torch.randn(pad_shape, device=hf_weights.device, dtype=hf_weights.dtype)
            hf_weights = torch.cat((padding, hf_weights), dim=0)

        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self,
        megatron_weights: torch.Tensor | None,
        megatron_module: torch.nn.Module | None,
    ) -> dict[str, torch.Tensor]:
        hf_weights = super().megatron_to_hf(megatron_weights, megatron_module)
        if not hf_weights:
            return hf_weights

        name = str(self.hf_param)
        hf_weights[name] = hf_weights[name][-self.hf_class_token_len :]
        return hf_weights


@MegatronModelBridge.register_bridge(
    source="NemotronH_Nano_VL_V2",
    target=NemotronVLModel,
    provider=NemotronVLModelProvider,
    model_type="nemotron_vl",
)
class NemotronVLBridge(MegatronModelBridge):
    """Conversion utilities between HF Nemotron-VL and Megatron-Core format."""

    # Extend CONFIG_MAPPING with Nemotron-VL specific fields
    CONFIG_MAPPING = MegatronModelBridge.CONFIG_MAPPING + [
        # Mamba-specific fields
        ("mamba_head_dim", "mamba_head_dim"),
        ("mamba_num_heads", "mamba_num_heads"),
        ("n_groups", "mamba_num_groups"),
        ("ssm_state_size", "mamba_state_dim"),
        ("hybrid_override_pattern", "hybrid_layer_pattern"),
        ("residual_in_fp32", "fp32_residual_connection"),
        ("use_bias", "add_bias_linear"),
        ("layer_norm_epsilon", "layernorm_epsilon"),
        # MoE-specific fields
        ("moe_latent_size", "moe_latent_size"),
        ("moe_shared_expert_intermediate_size", "moe_shared_expert_intermediate_size"),
    ]

    # ------------------------------------------------------------------
    # Provider translation
    # ------------------------------------------------------------------

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> NemotronVLModelProvider:  # type: ignore[override]
        hf_config = hf_pretrained.config
        llm_config = hf_config.llm_config

        # Use base class helper for common config mapping
        provider_kwargs = self.hf_config_to_provider_kwargs(llm_config)

        # Remove num_layers from provider as it is derived from hybrid_layer_pattern
        provider_kwargs["num_layers"] = None

        # Handle vocab size divisibility
        provider_kwargs["make_vocab_size_divisible_by"] = self.make_vocab_size_divisible_by(llm_config.vocab_size)

        if hasattr(hf_config, "projector_hidden_size"):
            provider_kwargs["vision_proj_ffn_hidden_size"] = hf_config.projector_hidden_size

        is_moe_model = getattr(llm_config, "n_routed_experts", None) is not None
        if is_moe_model:
            # Despite the V2 architecture label, Nano 3B checkpoints use the
            # Nemotron-6 MoE/token contract and processor-expanded media
            # placeholders.
            provider_kwargs["language_model_type"] = "nemotron6-moe"
            provider_kwargs["image_token_index"] = getattr(hf_config, "img_context_token_id", 18)
            provider_kwargs["img_start_token_id"] = 19
            provider_kwargs["img_end_token_id"] = 20
            provider_kwargs["tokenizer_type"] = "nemotron6-moe"
            provider_kwargs["use_vision_backbone_fp8_arch"] = False
            provider_kwargs["dynamic_resolution"] = True
            provider_kwargs["vision_class_token_len"] = 10

        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is not None and getattr(vision_config, "separate_video_embedder", False):
            provider_kwargs["separate_video_embedder"] = True
            provider_kwargs["temporal_patch_dim"] = getattr(vision_config, "video_temporal_patch_size", 2)
            provider_kwargs["temporal_ckpt_compat"] = True

        provider = NemotronVLModelProvider(**provider_kwargs)

        # Nemotron VL-specific settings
        # Note: Most defaults come from the provider class hierarchy (NemotronVLModelProvider)
        provider.scatter_embedding_sequence_parallel = False
        provider.attention_softmax_in_fp32 = True

        # Override fields that should use NemotronH provider's specialized defaults
        # instead of HF config values
        provider.activation_func = squared_relu  # Nemotron uses squared_relu, not HF's hidden_act
        provider.autocast_dtype = None  # Not set in original code

        return provider

    # ------------------------------------------------------------------
    # Parameter mapping
    # ------------------------------------------------------------------

    def mapping_registry(self) -> MegatronMappingRegistry:  # noqa: D401
        param_mappings = {
            # vision model
            "llava_model.vision_model.position_embeddings": "vision_model.radio_model.model.patch_generator.pos_embed",
            "llava_model.vision_model.embedder.weight": "vision_model.radio_model.model.patch_generator.embedder.weight",
            "llava_model.vision_model.video_embedder.weight": "vision_model.radio_model.model.patch_generator.video_embedder.weight",
            # vision decoder
            "llava_model.vision_model.decoder.layers.*.self_attention.linear_proj.weight": "vision_model.radio_model.model.blocks.*.attn.proj.weight",
            "llava_model.vision_model.decoder.layers.*.self_attention.linear_proj.bias": "vision_model.radio_model.model.blocks.*.attn.proj.bias",
            "llava_model.vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "vision_model.radio_model.model.blocks.*.norm1.weight",
            "llava_model.vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_bias": "vision_model.radio_model.model.blocks.*.norm1.bias",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "vision_model.radio_model.model.blocks.*.norm2.weight",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_bias": "vision_model.radio_model.model.blocks.*.norm2.bias",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc1.weight": "vision_model.radio_model.model.blocks.*.mlp.fc1.weight",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc1.bias": "vision_model.radio_model.model.blocks.*.mlp.fc1.bias",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc2.weight": "vision_model.radio_model.model.blocks.*.mlp.fc2.weight",
            "llava_model.vision_model.decoder.layers.*.mlp.linear_fc2.bias": "vision_model.radio_model.model.blocks.*.mlp.fc2.bias",
            # vision projection
            "llava_model.vision_projection.encoder.linear_fc1.layer_norm_weight": "mlp1.0.weight",
            "llava_model.vision_projection.encoder.linear_fc1.weight": "mlp1.1.weight",
            "llava_model.vision_projection.encoder.linear_fc2.weight": "mlp1.3.weight",
            # language model
            "llava_model.language_model.embedding.word_embeddings.weight": "language_model.backbone.embeddings.weight",
            "llava_model.language_model.decoder.final_norm.weight": "language_model.backbone.norm_f.weight",
            "llava_model.language_model.output_layer.weight": "language_model.lm_head.weight",
            # language decoder: mamba
            "llava_model.language_model.decoder.layers.*.mixer.in_proj.layer_norm_weight": "language_model.backbone.layers.*.norm.weight",
            # language decoder: mlp
            "llava_model.language_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "language_model.backbone.layers.*.norm.weight",
            "llava_model.language_model.decoder.layers.*.mlp.linear_fc1.weight": "language_model.backbone.layers.*.mixer.up_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.linear_fc2.weight": "language_model.backbone.layers.*.mixer.down_proj.weight",
            # language decoder: attention
            "llava_model.language_model.decoder.layers.*.self_attention.linear_proj.weight": "language_model.backbone.layers.*.mixer.o_proj.weight",
            "llava_model.language_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "language_model.backbone.layers.*.norm.weight",
            # language decoder: moe
            "llava_model.language_model.decoder.layers.*.pre_mlp_layernorm.weight": "language_model.backbone.layers.*.norm.weight",
            "llava_model.language_model.decoder.layers.*.mlp.router.weight": "language_model.backbone.layers.*.mixer.gate.weight",
            "llava_model.language_model.decoder.layers.*.mlp.router.expert_bias": "language_model.backbone.layers.*.mixer.gate.e_score_correction_bias",
            "llava_model.language_model.decoder.layers.*.mlp.experts.linear_fc1.weight*": "language_model.backbone.layers.*.mixer.experts.*.up_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.experts.linear_fc2.weight*": "language_model.backbone.layers.*.mixer.experts.*.down_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.fc1_latent_proj.weight": "language_model.backbone.layers.*.mixer.fc1_latent_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.fc2_latent_proj.weight": "language_model.backbone.layers.*.mixer.fc2_latent_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.shared_experts.linear_fc1.weight": "language_model.backbone.layers.*.mixer.shared_experts.up_proj.weight",
            "llava_model.language_model.decoder.layers.*.mlp.shared_experts.linear_fc2.weight": "language_model.backbone.layers.*.mixer.shared_experts.down_proj.weight",
        }

        mapping_list = [
            RadioClassTokenMapping(
                megatron_param="llava_model.vision_model.class_token",
                hf_param="vision_model.radio_model.model.patch_generator.cls_token.token",
            )
        ]
        # Convert each dictionary entry to AutoMapping(hf_param, megatron_param)
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        for mixer_sub_module in ["A_log", "D", "dt_bias", "norm.weight"]:
            mapping_list.extend(
                [
                    ColumnParallelMapping(
                        megatron_param=rf"llava_model.language_model.decoder.layers.*.mixer.{mixer_sub_module}",
                        hf_param=rf"language_model.backbone.layers.*.mixer.{mixer_sub_module}",
                    ),
                ]
            )
        mapping_list.extend(
            [
                RowParallelMapping(
                    megatron_param="llava_model.language_model.decoder.layers.*.mixer.out_proj.weight",
                    hf_param="language_model.backbone.layers.*.mixer.out_proj.weight",
                ),
            ]
        )
        mapping_list.extend(
            [
                MambaInProjMapping(
                    megatron_param="llava_model.language_model.decoder.layers.*.mixer.in_proj.weight",
                    hf_param="language_model.backbone.layers.*.mixer.in_proj.weight",
                ),
            ]
        )
        for megatron_conv1d_param, hf_conv1d_param in [
            ("conv1d_weight", "conv1d.weight"),
            ("conv1d_bias", "conv1d.bias"),
            ("conv1d.weight", "conv1d.weight"),
            ("conv1d.bias", "conv1d.bias"),
        ]:
            mapping_list.extend(
                [
                    MambaConv1dMapping(
                        megatron_param=rf"llava_model.language_model.decoder.layers.*.mixer.{megatron_conv1d_param}",
                        hf_param=rf"language_model.backbone.layers.*.mixer.{hf_conv1d_param}",
                    ),
                ]
            )

        # Add special mappings that require parameter concatenation/transformation
        mapping_list.extend(
            [
                # QKV: Combine separate Q, K, V matrices into single QKV matrix
                QKVMapping(
                    megatron_param="llava_model.language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="language_model.backbone.layers.*.mixer.q_proj.weight",
                    k="language_model.backbone.layers.*.mixer.k_proj.weight",
                    v="language_model.backbone.layers.*.mixer.v_proj.weight",
                ),
                ConcatenatedQKVMapping(
                    megatron_param="llava_model.vision_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    hf_param="vision_model.radio_model.model.blocks.*.attn.qkv.weight",
                ),
                ConcatenatedQKVMapping(
                    megatron_param="llava_model.vision_model.decoder.layers.*.self_attention.linear_qkv.bias",
                    hf_param="vision_model.radio_model.model.blocks.*.attn.qkv.bias",
                ),
            ]
        )
        AutoMapping.register_module_type("RADIOViTModel", "replicated")
        return MegatronMappingRegistry(*mapping_list)
