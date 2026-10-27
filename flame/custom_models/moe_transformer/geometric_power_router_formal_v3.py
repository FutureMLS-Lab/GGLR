"""Online K-means routing with raw-hidden centroid EMA and sign balancing."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_components.moe_load_balance import (
    _all_reduce_sum_,
)
from custom_components.scattermoe_dispatch import scattermoe_general_routing_inputs

try:
    from sonicmoe.functional import moe_general_routing_inputs
    _SONICMOE_FUNCTIONAL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where sonicmoe is absent
    moe_general_routing_inputs = None
    _SONICMOE_FUNCTIONAL_AVAILABLE = False








class GeometricPowerRouter(nn.Module):
    """Store the paper baseline's centroid/bias buffers and assignment counts."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        top_k: int,
        centroid_momentum: float = 0.99,
        bias_update_alpha: float = 0.001,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.centroid_momentum_end = float(centroid_momentum)
        self.bias_update_alpha = float(bias_update_alpha)
        self.centroid_dim = self.hidden_size
        centroids = torch.randn(num_experts, self.centroid_dim, dtype=torch.float32)
        centroids = F.normalize(centroids, dim=-1)
        self.register_buffer("centroids", centroids, persistent=True)
        self.register_buffer("bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)
        self.reset_runtime_state()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        centroids = torch.randn(
            self.num_experts,
            self.centroid_dim,
            device=self.centroids.device,
            dtype=torch.float32,
        )
        centroids = F.normalize(centroids, dim=-1)
        self.centroids.copy_(centroids.to(dtype=self.centroids.dtype))
        self.bias.zero_()

    def reset_runtime_state(self) -> None:
        self._step_centroid_count: torch.Tensor | None = None  # (E,)  fp32




    # -- side-state accumulation (called in the forward, no_grad) -----------

    @torch.no_grad()
    def accumulate(
        self,
        centroid_repr: torch.Tensor,
        affinity_det: torch.Tensor,
        topk_idx: torch.Tensor,
    ) -> None:
        """Update raw-hidden centroid means and count actual routed assignments."""
        E = self.num_experts

        memb = torch.zeros_like(affinity_det, dtype=torch.bool)   # (N, E)
        memb.scatter_(1, topk_idx, True)
        memb_f = memb.float()

        if self._step_centroid_count is None:
            self._step_centroid_count = torch.zeros(
                E, device=centroid_repr.device, dtype=torch.float32
            )
        micro_sum = memb_f.t() @ centroid_repr
        micro_count = memb_f.sum(0)
        global_micro_sum = micro_sum.clone()
        global_micro_count = micro_count.clone()
        _all_reduce_sum_(global_micro_sum)
        _all_reduce_sum_(global_micro_count)
        populated = global_micro_count > 0
        if bool(populated.any()):
            micro_means = (
                global_micro_sum[populated]
                / global_micro_count[populated].unsqueeze(1)
            )
            self.centroids[populated] = (
                self.centroid_momentum_end * self.centroids[populated].float()
                + (1.0 - self.centroid_momentum_end) * micro_means
            ).to(self.centroids.dtype)
        self._step_centroid_count += micro_count


    # -- exact side-state solve (called POST optimizer-step, no_grad) -------


    @torch.no_grad()
    def _apply_sign_bias_update(self, global_counts: torch.Tensor) -> None:
        token_count = global_counts.sum().clamp_min(1.0) / float(self.top_k)
        observed_load = global_counts / token_count
        target = float(self.top_k) / float(self.num_experts)
        self.bias.add_(
            self.bias_update_alpha
            * torch.sign(
                torch.full_like(observed_load, target) - observed_load
            ).to(self.bias.dtype)
        )



    @torch.no_grad()
    def update_state(self) -> None:
        """Apply the sign-bias update from actual interval assignment counts."""
        if self._step_centroid_count is None:
            return
        ccount = self._step_centroid_count.clone()
        _all_reduce_sum_(ccount)
        self._apply_sign_bias_update(ccount)
        self._step_centroid_count = None




















def _sonicmoe_dispatch_address_safe(
    *,
    x: torch.Tensor,
    router_scores: torch.Tensor,
    expert_indices: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    E: int,
    top_k: int,
    stream_id: int,
    activation_type: Any,
    is_inference_mode_enabled: bool,
    max_linear_elements: int = 1 << 31,
) -> torch.Tensor:
    """Dispatch contiguous chunks before SonicMoE's int32 address boundary."""
    max_tokens = int(max_linear_elements) // (int(top_k) * int(x.shape[-1]))
    if max_tokens < 1:
        raise ValueError("SonicMoE address-safe token capacity must be positive.")

    outputs = []
    for token_start in range(0, int(x.shape[0]), max_tokens):
        token_end = min(token_start + max_tokens, int(x.shape[0]))
        route_start = token_start * int(top_k)
        route_end = token_end * int(top_k)
        token_indices = (
            torch.arange(
                token_end - token_start,
                device=x.device,
                dtype=torch.int32,
            )
            .repeat_interleave(top_k)
            .contiguous()
        )
        output, _ = moe_general_routing_inputs(
            x=x[token_start:token_end],
            router_scores=router_scores[route_start:route_end],
            token_indices=token_indices,
            expert_indices=expert_indices[route_start:route_end],
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
            E=E,
            stream_id=stream_id,
            activation_type=activation_type,
            is_inference_mode_enabled=is_inference_mode_enabled,
        )
        outputs.append(output)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def geometric_moe_forward(
    geo_router: GeometricPowerRouter,
    moe: Any,
    hidden_states: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    update_side_state: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Dispatch experts selected by hidden-space cosine scores plus sign bias."""
    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)          # (T, d), grad-attached
    E = moe.num_experts
    K = moe.top_k

    raw_hidden = flat.float()
    z = F.normalize(raw_hidden, dim=-1)                 # (T, d) cosine query
    c = raw_hidden                                  # (T, d) raw centroid observation
    mu = F.normalize(geo_router.centroids.float(), dim=-1)

    affinity = z @ mu.t()                               # (T, E) cosine

    base_score = affinity

    selection_score = base_score.detach() + geo_router.bias.float().unsqueeze(0)
    score = selection_score
    topk_idx = score.topk(K, dim=-1).indices                # (T, K)
    selected_mask = torch.zeros_like(base_score, dtype=torch.bool)
    selected_mask.scatter_(1, topk_idx, True)

    selected_logits = base_score.masked_fill(~selected_mask, float("-inf"))
    gate_all = torch.softmax(selected_logits, dim=-1)
    topk_gate = gate_all.gather(1, topk_idx)

    router_scores = topk_gate.reshape(-1).contiguous()                 # fp32, grad-attached
    expert_indices = topk_idx.reshape(-1).to(torch.int32).contiguous()

    use_scattermoe = getattr(kernel_backend, "name", str(kernel_backend)).lower().endswith("scattermoe")
    if use_scattermoe:
        output, _ = scattermoe_general_routing_inputs(
            x=flat,
            router_scores=router_scores,
            expert_indices=expert_indices,
            w1=moe.c_fc.weight.permute(1, 2, 0),
            b1=moe.c_fc.bias,
            w2=moe.c_proj.weight.permute(1, 2, 0),
            b2=moe.c_proj.bias,
            num_experts=E,
            top_k=K,
            activation_function=moe.activation_function,
        )
    elif _SONICMOE_FUNCTIONAL_AVAILABLE:
        output = _sonicmoe_dispatch_address_safe(
            x=flat,
            router_scores=router_scores,
            expert_indices=expert_indices,
            w1=moe.c_fc.weight.permute(1, 2, 0),
            b1=moe.c_fc.bias,
            w2=moe.c_proj.weight.permute(1, 2, 0),
            b2=moe.c_proj.bias,
            E=E,
            top_k=K,
            stream_id=moe.stream_id,
            activation_type=moe.activation_function,
            is_inference_mode_enabled=not training,
        )
    else:
        raise ImportError(
            "geometric_moe_forward requires ScatterMoE or sonicmoe.functional "
            "for expert dispatch; refusing Python expert-loop fallback."
        )
    output = output.view(original_shape)

    lb_metrics: dict[str, Any] = {}
    with torch.no_grad():
        lb_metrics["_expert_counts"] = torch.bincount(
            expert_indices.long(), minlength=E
        )
        base_det = base_score.detach()
        if training and update_side_state:
            geo_router.accumulate(
                c.detach(), base_det, topk_idx
            )

    return output, lb_metrics
