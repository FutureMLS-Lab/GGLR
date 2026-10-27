"""Formal V3 trainer entry point for the paper-aligned Aux-Loss comparator."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from flame import train_formal_v3 as base
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3_aux_loss_paper_aligned import (
    MoETransformerConfig,
)
from custom_models.moe_transformer.modeling_moe_transformer_formal_v3_aux_loss_paper_aligned import (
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
