"""Unified MoE load-balancing losses and forward helpers.

All auxiliary-loss approaches for sonicmoe-based MoE models live here so that
both ``moe_transformer`` and ``moe_loop_transformer`` can share the same logic.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from custom_components.scattermoe_dispatch import scattermoe_general_routing_inputs

try:
    # NOTE: We deliberately do NOT import TC_Softmax_Topk_Router_Function here.
    # Its signature has drifted between sonicmoe versions (some require
    # `is_softmax_over_topk` and `norm_topk_probs`, older ones don't), and we
    # don't actually need it -- a plain torch.topk on routing logits gives the
    # same expert indices, and we get gate weights from the original softmax.
    from sonicmoe.functional import moe_general_routing_inputs
    _SONICMOE_FUNCTIONAL_AVAILABLE = True
except ImportError:
    _SONICMOE_FUNCTIONAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def _all_reduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    """In-place sum-reduce across all ranks (no-op if not distributed)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor




def _global_f_k_from_local_indices(
    expert_indices: torch.Tensor,
    num_experts: int,
    top_k: int,
) -> torch.Tensor:
    """Compute globally-aggregated token-fraction-per-expert from local routing.

    Returns f_k where sum_e f_k[e] == top_k (so mean(f_k) == K/E).
    Reduction is across all ranks via all_reduce; counts in float32 for stability.
    """
    counts = torch.zeros(num_experts, device=expert_indices.device, dtype=torch.float32)
    counts.scatter_add_(
        0,
        expert_indices.long(),
        torch.ones(expert_indices.numel(), device=expert_indices.device, dtype=torch.float32),
    )
    _all_reduce_sum_(counts)
    # sum(counts) == T_global * K  =>  T_global = sum(counts) / K
    total_tokens = counts.sum() / float(top_k)
    return counts / total_tokens.clamp_min(1.0)








def update_loss_free_biases_after_optimizer_step(
    model_parts: list[Any],
    *,
    aux_loss_type: str,
    optimizer_step_applied: bool,
) -> bool:
    """Run C0 loss-free bias updates only after a real optimizer step."""
    if not optimizer_step_applied:
        return False
    if aux_loss_type != "loss_free":
        return False
    for model_part in model_parts:
        with torch.no_grad():
            model_part.update_expert_biases()
    return True


def _router_logits(moe: Any, flat: torch.Tensor, bias: torch.Tensor | None=None) -> torch.Tensor:
    """Return the paper affine router logits."""
    return F.linear(flat, moe.router.weight, bias)


def forward_moe_with_bias(
    moe: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor,
    kernel_backend: Any,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MoE forward with bias added to softmax scores before topK selection.

    The bias shifts which experts are selected (routing decision) but the
    output weighting uses the original softmax scores (without bias).

    Returns:
        (output, f_k, scores) where f_k is the token fraction per expert
        and scores are the original softmax probabilities.
    """
    use_scattermoe = getattr(kernel_backend, "name", str(kernel_backend)).lower().endswith("scattermoe")
    if not use_scattermoe and not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError(
            "sonicmoe.functional is required for bias forward but is not available."
        )

    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    T = flat.size(0)
    E = moe.num_experts
    K = moe.top_k

    router_logits = _router_logits(moe, flat)
    original_scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)

    # Add bias to softmax scores for routing decision only (DeepSeek-V3 §2.1.2)
    biased_scores = original_scores + expert_bias.unsqueeze(0)

    # TopK on biased scores to determine routing
    topk_indices = biased_scores.topk(K, dim=-1).indices

    # Gate weight values come from ORIGINAL (un-biased) scores, then renormalized
    # to sum to 1 across the K selected experts. This matches sonicmoe's fused
    # `topk_softmax` kernel, which performs softmax over only the K top logits
    # (equivalent to gathering K softmax-over-E probs and dividing by their sum).
    topk_scores = original_scores.gather(1, topk_indices)
    topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    router_scores = topk_scores.reshape(-1).contiguous()
    token_indices = (
        torch.arange(T, device=flat.device, dtype=torch.int32)
        .repeat_interleave(K)
        .contiguous()
    )
    expert_indices = topk_indices.reshape(-1).to(torch.int32).contiguous()

    if use_scattermoe:
        output, expert_frequency = scattermoe_general_routing_inputs(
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
    else:
        output, expert_frequency = moe_general_routing_inputs(
            x=flat,
            router_scores=router_scores,
            token_indices=token_indices,
            expert_indices=expert_indices,
            w1=moe.c_fc.weight.permute(1, 2, 0),
            b1=moe.c_fc.bias,
            w2=moe.c_proj.weight.permute(1, 2, 0),
            b2=moe.c_proj.bias,
            E=E,
            stream_id=moe.stream_id,
            activation_type=moe.activation_function,
            is_inference_mode_enabled=not training,
        )

    output = output.view(original_shape)

    # Compute f_k from routing decisions, aggregated globally across DP ranks
    # so all ranks see the same load and apply identical bias updates.
    with torch.no_grad():
        f_k = _global_f_k_from_local_indices(expert_indices, E, K)

    return output, f_k, original_scores.detach()


# ---------------------------------------------------------------------------
# Unified dispatch: single entry point for block-level MoE forward + aux loss
# ---------------------------------------------------------------------------

def compute_moe_forward_and_aux_loss(config: Any, moe: Any, hidden_states: torch.Tensor, kernel_backend: Any, training: bool) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Run the paper Switch or sign-bias path and return routing state."""
    layer_metrics: dict[str, float] = {}
    aux_loss_type = getattr(config, 'aux_loss_type', 'switch')
    if aux_loss_type == 'loss_free' and training:
        expert_bias = getattr(moe, '_block_expert_bias', None)
        if expert_bias is not None and _SONICMOE_FUNCTIONAL_AVAILABLE:
            hidden_states, f_k, scores = forward_moe_with_bias(moe, hidden_states, expert_bias, kernel_backend, training)
            layer_metrics['_f_k'] = f_k
            layer_metrics['_scores'] = scores
            return (hidden_states, None, layer_metrics)
    pre_moe_hidden = hidden_states
    hidden_states, aux_loss = moe(hidden_states, kernel_backend_moe=kernel_backend, is_inference_mode=not training)
    if aux_loss_type == 'loss_free':
        with torch.no_grad():
            _flat = pre_moe_hidden.view(-1, moe.hidden_size)
            _logits = _router_logits(moe, _flat)
            _probs = F.softmax(_logits, dim=-1, dtype=torch.float32)
            _topk_idx = _logits.topk(moe.top_k, dim=-1).indices
            layer_metrics['_f_k'] = _global_f_k_from_local_indices(_topk_idx.reshape(-1), moe.num_experts, moe.top_k)
            layer_metrics['_scores'] = _probs
        return (hidden_states, None, layer_metrics)
    return (hidden_states, aux_loss, layer_metrics)


# ---------------------------------------------------------------------------
# CausalLM-level loss combiner
# ---------------------------------------------------------------------------

def combine_aux_loss(loss: torch.Tensor, aux_loss: torch.Tensor | None, config: Any, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine the paper Switch auxiliary objective with the LM loss."""
    aux_loss_type = getattr(config, 'aux_loss_type', 'switch')
    lm_loss = loss
    if training and aux_loss is not None and (aux_loss_type == 'switch'):
        aux_loss_coef = getattr(config, 'aux_loss_coef', 0.01)
        loss = loss + aux_loss_coef * aux_loss
    return (loss, lm_loss)


# ---------------------------------------------------------------------------
# I008 learned-Softmax route and real-assignment centroid helpers
# ---------------------------------------------------------------------------

def hybrid_v3_routing(
    moe: Any,
    raw_hidden: torch.Tensor,
    learned_bias: torch.Tensor,
    centroids: torch.Tensor,
    bootstrap_complete: torch.Tensor,
    score_activation: str = "softmax",
    gain_normalization: str = "none",
) -> dict[str, torch.Tensor]:
    """Select with normalized hidden unless centroid pre-score routing is enabled."""
    unit_hidden = F.normalize(raw_hidden.float(), dim=-1, eps=1e-8).to(raw_hidden.dtype)
    learned_logits = _router_logits(moe, unit_hidden).to(torch.float32)
    selection_hidden = unit_hidden
    if getattr(moe, "_hybrid_v3_centroid_pre_score", True):
        centroid_mean = centroids.float().mean(dim=0, keepdim=True)
        centroid_residual = centroids.float() - centroid_mean
        centroid_radius = centroid_residual.square().sum(dim=-1).mean().sqrt()
        selection_hidden = torch.where(
            bootstrap_complete,
            (raw_hidden.float() - centroid_mean) / centroid_radius.clamp_min(1e-8),
            unit_hidden.float(),
        ).to(raw_hidden.dtype)
    selection_logits = _router_logits(moe, selection_hidden).to(torch.float32)
    if score_activation == "softmax":
        learned_scores = F.softmax(selection_logits, dim=-1, dtype=torch.float32)
        gain_scores = F.softmax(learned_logits, dim=-1, dtype=torch.float32)
    elif score_activation == "sigmoid":
        learned_scores = torch.sigmoid(selection_logits)
        gain_scores = torch.sigmoid(learned_logits)
    else:
        raise ValueError(f"unknown I008 score activation: {score_activation!r}")
    learned_selection = learned_scores + learned_bias.float().unsqueeze(0)
    learned_topk_indices = learned_selection.topk(moe.top_k, dim=-1).indices
    selected_scores = gain_scores.gather(1, learned_topk_indices)
    if gain_normalization == "selected_sum":
        learned_gate = selected_scores / selected_scores.sum(dim=-1, keepdim=True)
    elif gain_normalization == "none":
        learned_gate = selected_scores
    else:
        raise ValueError(f"unknown I008 gain normalization: {gain_normalization!r}")
    return {
        "learned_scores": learned_scores,
        "learned_selection": learned_selection,
        "learned_topk_indices": learned_topk_indices,
        "learned_gate": learned_gate,
        "raw_hidden": raw_hidden.detach(),
    }


@torch.no_grad()
def bootstrap_hybrid_v3_router_state(
    original_router_rows: torch.Tensor,
    centroid_sums: torch.Tensor,
    centroid_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize I008 centroids and router rows from one real routed batch."""
    if original_router_rows.shape != centroid_sums.shape:
        raise ValueError("original router rows and centroid sums must have the same shape")
    if original_router_rows.shape[0] != centroid_counts.numel():
        raise ValueError("router rows and centroid counts must have the same expert count")

    original = original_router_rows.to(torch.float32)
    sums = centroid_sums.to(device=original.device, dtype=torch.float32)
    counts = centroid_counts.to(device=original.device, dtype=torch.float32)
    if not (
        torch.isfinite(original).all()
        and torch.isfinite(sums).all()
        and torch.isfinite(counts).all()
    ):
        raise ValueError("bootstrap router rows, sums, and counts must be finite")
    if (counts < 0).any():
        raise ValueError("bootstrap centroid counts must be nonnegative")
    if (torch.linalg.vector_norm(original, dim=-1) <= 0).any():
        raise ValueError("every original bootstrap router row must be nonzero")

    populated = counts > 0
    centroids = original.clone()
    if populated.any():
        centroids[populated] = sums[populated] / counts[populated].unsqueeze(-1)
    router_rows = centroids_to_router_targets(centroids)
    return centroids, router_rows


def hybrid_v3_forward_moe_with_bias(
    moe: Any,
    hidden_states: torch.Tensor,
    learned_bias: torch.Tensor,
    centroids: torch.Tensor,
    bootstrap_complete: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    score_activation: str = "softmax",
    gain_normalization: str = "none",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch only the learned I008 Top-K with unbiased Softmax gains."""
    use_scattermoe = getattr(kernel_backend, "name", str(kernel_backend)).lower().endswith("scattermoe")
    if not use_scattermoe and not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError(
            "sonicmoe.functional is required for I008 forward but is not available."
        )

    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    token_count = flat.size(0)
    num_experts = moe.num_experts
    top_k = moe.top_k
    route = hybrid_v3_routing(
        moe,
        flat,
        learned_bias,
        centroids,
        bootstrap_complete,
        score_activation=score_activation,
        gain_normalization=gain_normalization,
    )
    learned_topk_indices = route["learned_topk_indices"]
    router_scores = route["learned_gate"].reshape(-1).contiguous()
    token_indices = (
        torch.arange(token_count, device=flat.device, dtype=torch.int32)
        .repeat_interleave(top_k)
        .contiguous()
    )
    expert_indices = learned_topk_indices.reshape(-1).to(torch.int32).contiguous()

    if use_scattermoe:
        output, _ = scattermoe_general_routing_inputs(
            x=flat,
            router_scores=router_scores,
            expert_indices=expert_indices,
            w1=moe.c_fc.weight.permute(1, 2, 0),
            b1=moe.c_fc.bias,
            w2=moe.c_proj.weight.permute(1, 2, 0),
            b2=moe.c_proj.bias,
            num_experts=num_experts,
            top_k=top_k,
            activation_function=moe.activation_function,
        )
    else:
        output, _ = moe_general_routing_inputs(
            x=flat,
            router_scores=router_scores,
            token_indices=token_indices,
            expert_indices=expert_indices,
            w1=moe.c_fc.weight.permute(1, 2, 0),
            b1=moe.c_fc.bias,
            w2=moe.c_proj.weight.permute(1, 2, 0),
            b2=moe.c_proj.bias,
            E=num_experts,
            stream_id=moe.stream_id,
            activation_type=moe.activation_function,
            is_inference_mode_enabled=not training,
        )

    output = output.view(original_shape)
    with torch.no_grad():
        f_k = _global_f_k_from_local_indices(expert_indices, num_experts, top_k)
        learned_scores = route["learned_scores"]
    return (
        output,
        f_k,
        learned_scores.detach(),
        route["raw_hidden"],
        learned_topk_indices.detach(),
    )


@torch.no_grad()
def accumulate_hybrid_v3_assignments_(
    centroid_sums: torch.Tensor,
    centroid_counts: torch.Tensor,
    raw_hidden: torch.Tensor,
    learned_topk_indices: torch.Tensor,
) -> None:
    """Accumulate routed raw hidden in stable token-major, slot-major order."""
    if centroid_sums.shape[0] != centroid_counts.numel():
        raise ValueError("centroid sums and counts must have the same expert count")
    flat_indices = learned_topk_indices.reshape(-1).to(
        device=centroid_counts.device, dtype=torch.long
    )
    stable_order = torch.argsort(flat_indices, stable=True)
    expert_counts = torch.bincount(
        flat_indices, minlength=centroid_counts.numel()
    )
    top_k = learned_topk_indices.shape[-1]
    token_positions = torch.div(stable_order, top_k, rounding_mode="floor")
    sorted_hidden = raw_hidden.reshape(raw_hidden.shape[0], -1).index_select(
        0, token_positions
    ).to(centroid_sums.dtype)
    segment_sums = torch.segment_reduce(
        sorted_hidden,
        "sum",
        lengths=expert_counts,
        axis=0,
        initial=0.0,
    )
    centroid_sums.add_(segment_sums)
    centroid_counts.add_(expert_counts.to(centroid_counts.dtype))


@torch.no_grad()
def next_hybrid_v3_centroids(
    old_centroids: torch.Tensor,
    centroid_sums: torch.Tensor,
    centroid_counts: torch.Tensor,
    momentum: float = 0.99,
) -> torch.Tensor:
    """Apply one raw-hidden per-micro-batch EMA without state normalization."""
    old_weight = float(momentum)
    if not 0.0 <= old_weight <= 1.0:
        raise ValueError(f"momentum must be in [0, 1], got {momentum!r}")
    counts = centroid_counts.to(old_centroids.device, dtype=torch.float32)
    sums = centroid_sums.to(old_centroids.device, dtype=torch.float32)
    old = old_centroids.to(torch.float32)
    populated = counts > 0
    result = old.clone()
    if populated.any():
        raw_mean = sums[populated] / counts[populated].unsqueeze(-1)
        result[populated] = (
            old_weight * old[populated] + (1.0 - old_weight) * raw_mean
        )
    return result.to(old_centroids.dtype)


@torch.no_grad()
def centroids_to_router_targets(centroids: torch.Tensor) -> torch.Tensor:
    """Map nonzero centroid rows to unit targets without changing centroid state."""
    centroids_f = centroids.to(torch.float32)
    norms = torch.linalg.vector_norm(centroids_f, dim=-1, keepdim=True)
    if centroids.device.type == "meta":
        return centroids_f / norms
    if not torch.isfinite(centroids_f).all() or not torch.isfinite(norms).all():
        raise ValueError("centroids must contain only finite values")
    if (norms <= 0).any():
        raise ValueError("every centroid must have nonzero norm")
    return centroids_f / norms


@torch.no_grad()
def apply_hybrid_v3_router_update(old_weight: torch.Tensor, optimized_weight: torch.Tensor, old_target: torch.Tensor, next_target: torch.Tensor, lambda_: float) -> torch.Tensor:
    """Apply the paper direct router update."""
    if not old_weight.shape == optimized_weight.shape == old_target.shape == next_target.shape:
        raise ValueError('router weights and centroid targets must have the same shape')
    lam = float(lambda_)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f'lambda_ must be in [0, 1], got {lambda_!r}')
    old_w_f = old_weight.to(torch.float32)
    optimized_w_f = optimized_weight.to(torch.float32)
    old_target_f = old_target.to(torch.float32)
    next_target_f = next_target.to(torch.float32)
    updated = old_w_f + (1.0 - lam) * (optimized_w_f - old_w_f) + lam * (next_target_f - old_target_f)
    return updated.to(optimized_weight.dtype)
