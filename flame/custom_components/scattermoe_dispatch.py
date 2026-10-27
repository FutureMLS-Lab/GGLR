from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from custom_components.scattermoe_parallel import flatten_sort_count, parallel_linear


def _apply_activation(x: torch.Tensor, activation_function: Any) -> torch.Tensor:
    name = getattr(activation_function, "name", str(activation_function)).lower()
    if "swiglu" in name:
        u = x[..., 1::2]
        g = x[..., ::2]
        return u * F.silu(g)
    if "geglu" in name:
        u = x[..., 1::2]
        g = x[..., ::2]
        return (F.gelu(g.float()) * u).to(dtype=x.dtype)
    if "reglu" in name:
        u = x[..., 1::2]
        g = x[..., ::2]
        return (F.relu(g) * u).to(dtype=x.dtype)
    if "relu_sq" in name:
        return F.relu(x) ** 2
    if "relu" in name:
        return F.relu(x)
    if "gelu" in name:
        return F.gelu(x.float()).to(dtype=x.dtype)
    if "silu" in name or "swish" in name:
        return F.silu(x)
    raise ValueError(f"Unsupported MoE activation for scattermoe dispatch: {activation_function!r}")


def scattermoe_general_routing_inputs(
    *,
    x: torch.Tensor,
    router_scores: torch.Tensor,
    expert_indices: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    num_experts: int,
    top_k: int,
    activation_function: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat_experts = expert_indices.reshape(-1).to(torch.long)
    sorted_expert_idxs, sorted_scattered_idxs, expert_offsets = flatten_sort_count(
        flat_experts,
        num_experts=num_experts,
    )
    gates = router_scores.reshape(-1, top_k).to(dtype=x.dtype).contiguous()

    hidden = parallel_linear(
        inputs=x,
        expert_weights=w1.permute(2, 1, 0).contiguous(),
        k=top_k,
        sorted_expert_idxs=sorted_expert_idxs,
        sorted_scattered_idxs=sorted_scattered_idxs,
        expert_offsets=expert_offsets,
        expert_biases=b1,
        grouped_out=True,
    )
    hidden = _apply_activation(hidden, activation_function)
    output = parallel_linear(
        inputs=hidden,
        expert_weights=w2.permute(2, 1, 0).contiguous(),
        k=1,
        sorted_expert_idxs=sorted_expert_idxs,
        sorted_scattered_idxs=sorted_scattered_idxs,
        expert_offsets=expert_offsets,
        expert_biases=b2,
        gates=gates,
        grouped_in=True,
    )
    expert_frequency = flat_experts.bincount(minlength=num_experts).to(torch.int32)
    return output, expert_frequency
