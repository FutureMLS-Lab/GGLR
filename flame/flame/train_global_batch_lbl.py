"""Global-batch LBL entry point reusing the successful 1.7B Aux trainer."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from flame import train_anonymous_moe_gglr_scaling_ablation_v1_runtime as base
from custom_components.global_batch_lbl import (
    GlobalBatchLoadBalancingMoE,
)
from custom_models.moe_transformer import (
    modeling_moe_transformer_formal_v3_aux_loss_paper_aligned as aux_model,
)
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


_original_after_optimizer_step = base.update_loss_free_biases_after_optimizer_step
_original_checkpoint_milestones = base.resolve_wsd_decay_steps_and_checkpoint_milestones


def _resolve_checkpoint_save_milestones(training_steps, warmup_steps, decay_ratio):
    decay_steps, milestones = _original_checkpoint_milestones(
        training_steps, warmup_steps, decay_ratio
    )
    return decay_steps, milestones | {int(training_steps) - decay_steps}


def _after_optimizer_step(model_parts, **kwargs) -> bool:
    result = _original_after_optimizer_step(model_parts, **kwargs)
    for model_part in model_parts:
        for module in model_part.modules():
            if isinstance(module, GlobalBatchLoadBalancingMoE):
                module.reset_global_batch_lbl()
    return result


if __name__ == "__main__":
    base.init_logger()
    config = base.JobConfig()
    config.parse_args()
    retained_decay_steps, retained_milestones = _original_checkpoint_milestones(
        config.training.steps,
        config.lr_scheduler.warmup_steps,
        config.lr_scheduler.decay_ratio,
    )
    retained_milestones.discard(config.training.steps - retained_decay_steps)
    _original_checkpoint_lifecycle = base.manage_formal_checkpoint_lifecycle

    def _manage_retained_checkpoints(**kwargs):
        # Decay is also saved; protect the original quarter/end milestone set.
        kwargs["milestone_steps"] = retained_milestones
        return _original_checkpoint_lifecycle(**kwargs)

    base.resolve_wsd_decay_steps_and_checkpoint_milestones = _resolve_checkpoint_save_milestones
    base.manage_formal_checkpoint_lifecycle = _manage_retained_checkpoints
    aux_model.MoE = GlobalBatchLoadBalancingMoE
    base.update_loss_free_biases_after_optimizer_step = _after_optimizer_step
    base.main(config)
    torch.distributed.destroy_process_group()
