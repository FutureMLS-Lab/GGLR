from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _resolve_activation_name(activation_function: Any) -> str:
    if hasattr(activation_function, "name"):
        return str(activation_function.name).lower()
    return str(activation_function).split(".")[-1].lower()


def _apply_moe_activation(
    hidden_states: torch.Tensor,
    activation_function: Any,
) -> torch.Tensor:
    activation_name = _resolve_activation_name(activation_function)

    if activation_name == "swiglu":
        u = hidden_states[..., 1::2]
        g = hidden_states[..., ::2]
        return u * F.silu(g)
    if activation_name == "geglu":
        u = hidden_states[..., 1::2]
        g = hidden_states[..., ::2]
        return F.gelu(g.to(dtype=torch.float32)).to(dtype=g.dtype) * u
    if activation_name == "reglu":
        u = hidden_states[..., 1::2]
        g = hidden_states[..., ::2]
        return F.relu(g) * u
    if activation_name == "gelu":
        return F.gelu(hidden_states.to(dtype=torch.float32)).to(dtype=hidden_states.dtype)
    if activation_name == "relu":
        return F.relu(hidden_states)
    if activation_name == "relu_sq":
        return F.relu(hidden_states) ** 2
    if activation_name == "silu":
        return F.silu(hidden_states)

    raise ValueError(f"Unsupported MoE activation function: {activation_function}")
