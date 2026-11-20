"""Paper-defined Adaptive Clustering on the existing SonicMoE dispatcher.

Sources: Tight Clusters Make Specialized Experts, ICLR 2025, Definitions 1/2;
stefvk/ACMoE commit 0f89ea08161a8321ba3b51904dd25e5407d6554a,
language-modeling/custom_gates.py, compute_W_var(mad=True).

The paper's PREVIOUS-layer input statistics are used, rather than the public
code's current-layer statistics grouped by previous-layer labels. Statistics
are local to one rank's complete microbatch, including all sequence positions.
This has batch dependence and is NOT claimed to be token-causal. Evaluation
must keep its batching fixed. No statistics persist across model forwards.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import logging

import torch
import torch.nn.functional as F
from sonicmoe import MoE as SonicMoE
from sonicmoe.functional import moe_general_routing_inputs


@dataclass
class ACForwardState:
    labels: torch.Tensor | None = None
    feature_weights: torch.Tensor | None = None
    layer: int = 0


AC_STATE: ContextVar[ACForwardState | None] = ContextVar("adaptive_clustering", default=None)


@torch.no_grad()
def mad_feature_weights(
    inputs: torch.Tensor, labels: torch.Tensor, num_experts: int,
    eps: float = 1e-4, clip_multiple: float = 10.0,
) -> torch.Tensor:
    """Two linear reductions; inverse MAD, clipped, and mean-one scaling.

    Epsilon and 10x clipping follow the official MAD implementation. We use
    fixed E-sized tables and identity for empty clusters. Normalize the occupied
    table after clipping, matching the paper's stated mean-one transformation.
    """
    x = inputs.detach().float()
    labels = labels.detach().long()
    counts = torch.bincount(labels, minlength=num_experts).float()
    sums = x.new_zeros((num_experts, x.shape[-1]))
    sums.index_add_(0, labels, x)
    means = sums / counts.clamp_min(1).unsqueeze(1)
    deviations = x.new_zeros(sums.shape)
    deviations.index_add_(0, labels, (x - means[labels]).abs())
    deviations /= counts.clamp_min(1).unsqueeze(1)
    occupied = counts > 0
    inverse = (deviations + eps).reciprocal()
    occupied_values = inverse[occupied]
    scale = occupied_values.mean()
    occupied_values = occupied_values.clamp(max=clip_multiple * scale)
    occupied_values /= occupied_values.mean().clamp_min(eps)
    weights = torch.ones_like(inverse)
    weights[occupied] = occupied_values
    return weights


class Reviewer1ACMoE(SonicMoE):
    """Only routing changes; experts continue to receive the original input."""

    def forward(self, hidden_states, kernel_backend_moe=None, is_inference_mode=False):
        state = AC_STATE.get()
        if state is None:
            raise RuntimeError("AC routing requires the per-model-forward context")
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, self.hidden_size)
        if state.labels is None:
            route_input = flat
        else:
            if state.labels.numel() != flat.shape[0]:
                raise RuntimeError("AC token ordering/length changed between MoE layers")
            route_input = flat * state.feature_weights[state.labels].to(flat.dtype)

        # Official AC uses learned, L2-normalized expert directions. The
        # normalization is differentiable; dispatch/gating retain LM gradients.
        if torch.is_grad_enabled() and self.router.weight.requires_grad and not getattr(self, "_adaptive_clustering_weight_grad_reported", False):
            self._adaptive_clustering_weight_grad_reported = True
            weight_layer = state.layer

            def report_weight_gradient(gradient):
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    local = gradient.to_local() if hasattr(gradient, "to_local") else gradient
                    logging.getLogger().info(
                        "[adaptive-clustering-gradient] layer=%d router_weight_gradient_l2=%.9g finite=%s",
                        weight_layer, local.detach().float().norm().item(),
                        bool(torch.isfinite(local).all().item()),
                    )
                return gradient

            self.router.weight.register_hook(report_weight_gradient)
        weight = F.normalize(self.router.weight.float(), dim=-1, eps=1e-4)
        logits = F.linear(route_input, weight.to(flat.dtype)).float()
        if logits.requires_grad and not getattr(self, "_adaptive_clustering_grad_reported", False):
            self._adaptive_clustering_grad_reported = True
            layer_number = state.layer

            def report_gradient(gradient):
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    logging.getLogger().info(
                        "[adaptive-clustering-gradient] layer=%d router_logits_gradient_l2=%.9g finite=%s",
                        layer_number, gradient.detach().float().norm().item(),
                        bool(torch.isfinite(gradient).all().item()),
                    )
                return gradient

            logits.register_hook(report_gradient)
        top_values, selected = logits.topk(self.top_k, dim=-1)
        gate = F.softmax(top_values, dim=-1).to(flat.dtype)
        probs = F.softmax(logits, dim=-1)
        flat_experts = selected.reshape(-1).to(torch.int32).contiguous()
        flat_tokens = torch.arange(flat.shape[0], device=flat.device, dtype=torch.int32)
        flat_tokens = flat_tokens.repeat_interleave(self.top_k).contiguous()
        output, frequency = moe_general_routing_inputs(
            x=flat,
            router_scores=gate.reshape(-1).contiguous(),
            token_indices=flat_tokens,
            expert_indices=flat_experts,
            w1=self.c_fc.weight.permute(1, 2, 0), b1=self.c_fc.bias,
            w2=self.c_proj.weight.permute(1, 2, 0), b2=self.c_proj.bias,
            E=self.num_experts, stream_id=self.stream_id,
            activation_type=self.activation_function,
            is_inference_mode_enabled=is_inference_mode or not self.training,
        )
        aux = None if is_inference_mode else self._compute_switch_loss(logits, probs, frequency)
        # Snapshot actual previous-layer router INPUT and highest-affinity label.
        # Neither this discrete decision nor MAD statistics carries gradients.
        labels = selected[:, 0].detach()
        next_weights = mad_feature_weights(flat, labels, self.num_experts)
        if self.training and torch.is_grad_enabled() and not getattr(self, "_adaptive_clustering_stats_reported", False):
            self._adaptive_clustering_stats_reported = True
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                logging.getLogger().info(
                    "[adaptive-clustering-stats] layer=%d first_layer_unscaled=%s next_weight_min=%.9g next_weight_max=%.9g next_weight_abs_delta_identity=%.9g occupied_experts=%d",
                    state.layer, state.labels is None, next_weights.min().item(),
                    next_weights.max().item(), (next_weights - 1).abs().mean().item(),
                    torch.unique(labels).numel(),
                )
        state.feature_weights = next_weights
        state.labels = labels
        state.layer += 1
        self.adaptive_clustering_metrics = {
            "_scores": probs.detach(),
            "_expert_counts": torch.bincount(flat_experts.long(), minlength=self.num_experts).detach(),
        }
        return output.reshape(original_shape), aux


def compute_adaptive_clustering_forward(config, moe, hidden_states, kernel_backend, training, **kwargs):
    output, aux = moe(hidden_states, kernel_backend_moe=kernel_backend, is_inference_mode=not training)
    return output, aux, moe.adaptive_clustering_metrics


def install_model_context(model_class):
    if getattr(model_class, "_adaptive_clustering_context_installed", False):
        return
    original_forward = model_class.forward

    def forward(self, *args, **kwargs):
        token = AC_STATE.set(ACForwardState())
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            AC_STATE.reset(token)

    model_class.forward = forward
    model_class._adaptive_clustering_context_installed = True
