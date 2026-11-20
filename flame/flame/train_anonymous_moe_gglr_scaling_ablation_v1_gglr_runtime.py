"""GGLR model registration for anonymous-moe-gglr-scaling-ablation-v1."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from flame import train_anonymous_moe_gglr_scaling_ablation_v1_runtime as base
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3 import (
    MoETransformerConfig,
)
from custom_models.moe_transformer.modeling_moe_transformer_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime import (
    MoETransformerForCausalLM,
    MoETransformerModel,
)


AutoConfig.register(MoETransformerConfig.model_type, MoETransformerConfig, exist_ok=True)
AutoModel.register(MoETransformerConfig, MoETransformerModel, exist_ok=True)
AutoModelForCausalLM.register(
    MoETransformerConfig,
    MoETransformerForCausalLM,
    exist_ok=True,
)


if __name__ == "__main__":
    base.init_logger()
    config = base.JobConfig()
    config.parse_args()
    base.main(config)
    torch.distributed.destroy_process_group()
