"""Independent AC entry point; reuses the successful Global-batch LBL trainer."""

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from flame import train_anonymous_moe_gglr_scaling_ablation_v1_runtime as base
from custom_components.adaptive_clustering import (
    Reviewer1ACMoE, compute_adaptive_clustering_forward, install_model_context,
)
from custom_models.moe_transformer import modeling_moe_transformer_formal_v3 as model
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3 import MoETransformerConfig


def install():
    model.MoE = Reviewer1ACMoE
    model.compute_moe_forward_and_aux_loss = compute_adaptive_clustering_forward
    install_model_context(model.MoETransformerModel)
    AutoConfig.register(MoETransformerConfig.model_type, MoETransformerConfig, exist_ok=True)
    AutoModel.register(MoETransformerConfig, model.MoETransformerModel, exist_ok=True)
    AutoModelForCausalLM.register(MoETransformerConfig, model.MoETransformerForCausalLM, exist_ok=True)


if __name__ == "__main__":
    install()
    base.init_logger()
    config = base.JobConfig()
    config.parse_args()
    original_resolve = base.resolve_wsd_decay_steps_and_checkpoint_milestones
    decay, retained = original_resolve(config.training.steps, config.lr_scheduler.warmup_steps, config.lr_scheduler.decay_ratio)
    retained.discard(config.training.steps - decay)
    original_manage = base.manage_formal_checkpoint_lifecycle

    def resolve(training_steps, warmup_steps, decay_ratio):
        decay_steps, milestones = original_resolve(training_steps, warmup_steps, decay_ratio)
        return decay_steps, milestones | {int(training_steps) - decay_steps}

    def manage(**kwargs):
        kwargs["milestone_steps"] = retained
        return original_manage(**kwargs)

    # Save the decay-start checkpoint as the existing Global entry point does,
    # without adding it to permanently retained quarter/end milestones.
    base.resolve_wsd_decay_steps_and_checkpoint_milestones = resolve
    base.manage_formal_checkpoint_lifecycle = manage
    base.logger.info("[adaptive-clustering] paper previous-layer MAD; eps=1e-4 clip=10x; local-rank microbatch statistics; full-sequence/batch-dependent routing; auxiliary Switch coefficient=0.01; no LFB/GGLR")
    base.main(config)
    torch.distributed.destroy_process_group()
