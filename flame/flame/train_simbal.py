"""Train Original LFB with SimBal router initialization and orthogonality loss."""

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from custom_components import moe_load_balance_formal_v1 as balance
from flame import train_anonymous_moe_gglr_scaling_ablation_v1_runtime as base


_original_post_init = base.FormalV3MoETransformerForCausalLM.post_init


def _simbal_post_init(self):
    _original_post_init(self)
    if not getattr(self.config, "simbal_orthogonal_init", False):
        return

    seed = int(self.config.simbal_init_seed)
    with torch.no_grad():
        for layer_idx, layer in enumerate(self.model.layers):
            if not hasattr(layer, "moe"):
                continue
            weight = layer.moe.router.weight
            if weight.is_meta:
                continue

            experts, hidden = weight.shape
            generator = torch.Generator(device="cpu").manual_seed(seed + layer_idx)
            # QR on [hidden, experts] produces orthonormal expert rows after transpose.
            random_matrix = torch.randn(hidden, experts, generator=generator, dtype=torch.float32)
            q, r = torch.linalg.qr(random_matrix, mode="reduced")
            q = q * torch.diagonal(r).sign().unsqueeze(0)
            full_weight = q.T.contiguous().to(device=weight.device, dtype=weight.dtype)
            if isinstance(weight, DTensor):
                full_weight = distribute_tensor(full_weight, weight.device_mesh, weight.placements)
            weight.copy_(full_weight)


_original_simbal_loss = balance.compute_simbal_loss


def _simbal_loss(weight):
    # Gather just the router weight for diagonal backward and keep its gradient.
    if isinstance(weight, DTensor):
        weight = weight.full_tensor()
    return _original_simbal_loss(weight)


if __name__ == "__main__":
    import os

    # Replay the formal SimBal launcher's environment before training starts.
    for name in (
        "LR_TOTAL_STEPS_OVERRIDE",
        "LR_DECAY_RATIO_OVERRIDE",
        "I002_DETERMINISTIC_RESUME_GLOBAL_SEQUENCE_INDEX",
        "I002_DETERMINISTIC_SEQUENCE_SEEK_INDEX_PATH",
    ):
        os.environ.pop(name, None)
    os.environ["EARLY_STOP_STEPS"] = "0"

    base.FormalV3MoETransformerForCausalLM.post_init = _simbal_post_init
    balance.compute_simbal_loss = _simbal_loss
    base.init_logger()
    config = base.JobConfig()
    config.parse_args()
    base.main(config)
    torch.distributed.destroy_process_group()
