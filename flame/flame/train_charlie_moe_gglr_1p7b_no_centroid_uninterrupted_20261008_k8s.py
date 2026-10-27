"""Centroid-init and shuffled-target model registration for charlie-moe-gglr-scaling-ablation-v1."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from flame import train_charlie_moe_gglr_scaling_ablation_v1_k8s as base
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3 import (
    MoETransformerConfig,
)
from custom_models.moe_transformer.modeling_moe_transformer_charlie_moe_gglr_scaling_ablation_v1_k8s import (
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
    from flame.resume_lr_charlie_moe_gglr_1p7b_ablation_uninterrupted_20261008 import (
        resolve_wsd_decay_steps_and_checkpoint_milestones,
    )

    base.resolve_wsd_decay_steps_and_checkpoint_milestones = (
        resolve_wsd_decay_steps_and_checkpoint_milestones
    )
    base.init_logger()
    config = base.JobConfig()
    config.parse_args()
    base.main(config)
    torch.distributed.destroy_process_group()
