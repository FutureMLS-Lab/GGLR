"""Global-batch LBL statistics for the existing SonicMoE Aux comparator.

ACL 2025, Demons in the Detail, Appendix A.2 Listing 1:
https://aclanthology.org/2025.acl-long.249.pdf
The gradient-accumulation implementation uses the current optimizer window's
observed prefix, including the current microbatch, rather than future counts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sonicmoe import MoE as SonicMoE

from custom_components.moe_load_balance_formal_v1 import _all_reduce_sum_


class GlobalBatchLoadBalancingMoE(SonicMoE):
    """Keep SonicMoE dispatch and replace only its Switch frequency statistic."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # None survives meta construction/to_empty without uninitialized counts.
        self.register_buffer("global_lbl_expert_frequency", None, persistent=False)

    def _compute_switch_loss(
        self, logits: torch.Tensor, probs: torch.Tensor, expert_frequency: torch.Tensor
    ) -> torch.Tensor:
        # The unchanged trainer's no-grad anchor probes must not add training counts.
        if not torch.is_grad_enabled():
            return super()._compute_switch_loss(logits, probs, expert_frequency)

        probs = probs.view(-1, probs.size(-1))
        with torch.no_grad():
            counts = expert_frequency.detach().to(dtype=torch.float32)
            _all_reduce_sum_(counts)
            if self.global_lbl_expert_frequency is None:
                self.global_lbl_expert_frequency = counts
            else:
                self.global_lbl_expert_frequency.add_(counts)
            prefix_frequency = F.normalize(self.global_lbl_expert_frequency, p=1, dim=0)

        # The complete local softmax probabilities retain their original gradient.
        mean_probs = F.normalize(probs.sum(0), p=1, dim=0)
        return logits.size(-1) * (mean_probs * prefix_frequency).sum()

    def reset_global_batch_lbl(self) -> None:
        """Begin a new optimizer window without carrying prior routing counts."""
        self.global_lbl_expert_frequency = None
