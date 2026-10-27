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


def forward_moe_with_sigmoid_score_bias(
    moe: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    expert_counts_out: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MoE forward for the E017 LF sigmoid-score/sign contract.

    ``base_scores`` are sigmoid probabilities computed from the un-biased
    router logits.  The persistent bias is added only to those probabilities
    to choose Top-K experts; the routed combine weights remain the selected
    un-biased ``base_scores`` and are intentionally not renormalized across K.

    Returns ``(output, f_k, original_logits, base_scores)`` so the caller can
    expose the exact score scale used by the bias update.
    """
    if not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError(
            "sonicmoe.functional is required for sigmoid-score forward but is not available."
        )

    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    token_count = flat.size(0)
    expert_count = moe.num_experts
    top_k = moe.top_k

    router_logits = _router_logits(moe, flat).to(torch.float32)
    base_scores, topk_indices, topk_weights = sign_bias_scores_and_gains(
        router_logits, expert_bias, top_k, "sigmoid", "none"
    )
    topk_weights = topk_weights.to(flat.dtype)

    router_scores = topk_weights.reshape(-1).contiguous()
    token_indices = (
        torch.arange(token_count, device=flat.device, dtype=torch.int32)
        .repeat_interleave(top_k)
        .contiguous()
    )
    expert_indices = topk_indices.reshape(-1).to(torch.int32).contiguous()
    if expert_counts_out is not None:
        expert_counts_out["_expert_counts"] = torch.bincount(
            expert_indices.long(), minlength=expert_count
        ).detach()

    output, _ = moe_general_routing_inputs(
        x=flat,
        router_scores=router_scores,
        token_indices=token_indices,
        expert_indices=expert_indices,
        w1=moe.c_fc.weight.permute(1, 2, 0),
        b1=moe.c_fc.bias,
        w2=moe.c_proj.weight.permute(1, 2, 0),
        b2=moe.c_proj.bias,
        E=expert_count,
        stream_id=moe.stream_id,
        activation_type=moe.activation_function,
        is_inference_mode_enabled=not training,
    )
    output = output.view(original_shape)

    with torch.no_grad():
        f_k = _global_f_k_from_local_indices(expert_indices, expert_count, top_k)

    return output, f_k, router_logits.detach(), base_scores.detach()


def sign_bias_scores_and_gains(
    router_logits: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    score_activation: str,
    gain_normalization: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return unbiased scores, bias-selected experts, and unbiased gains."""
    if score_activation == "sigmoid":
        base_scores = torch.sigmoid(router_logits.float())
    elif score_activation == "softmax":
        base_scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    else:
        raise ValueError(f"unsupported Sign-Bias score activation: {score_activation!r}")
    selection_scores = base_scores + expert_bias.to(base_scores.dtype).unsqueeze(0)
    topk_indices = selection_scores.topk(top_k, dim=-1).indices
    gains = base_scores.gather(1, topk_indices)
    if gain_normalization == "selected_sum":
        gains = gains / gains.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    elif gain_normalization != "none":
        raise ValueError(f"unsupported Sign-Bias gain normalization: {gain_normalization!r}")
    return base_scores, topk_indices, gains


def forward_moe_with_configurable_score_bias(
    moe: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    score_activation: str,
    gain_normalization: str,
    expert_counts_out: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure Sign-Bias forward with independently configured score and gain."""
    if not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError("sonicmoe.functional is required for Sign-Bias forward.")
    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    token_count = flat.size(0)
    expert_count = moe.num_experts
    top_k = moe.top_k
    logits = _router_logits(moe, flat)
    base_scores, topk_indices, gains = sign_bias_scores_and_gains(
        logits, expert_bias, top_k, score_activation, gain_normalization
    )
    token_indices = torch.arange(
        token_count, device=flat.device, dtype=torch.int32
    ).repeat_interleave(top_k).contiguous()
    expert_indices = topk_indices.reshape(-1).to(torch.int32).contiguous()
    if expert_counts_out is not None:
        expert_counts_out["_expert_counts"] = torch.bincount(
            expert_indices.long(), minlength=expert_count
        ).detach()
    output, _ = moe_general_routing_inputs(
        x=flat,
        router_scores=gains.to(flat.dtype).reshape(-1).contiguous(),
        token_indices=token_indices,
        expert_indices=expert_indices,
        w1=moe.c_fc.weight.permute(1, 2, 0),
        b1=moe.c_fc.bias,
        w2=moe.c_proj.weight.permute(1, 2, 0),
        b2=moe.c_proj.bias,
        E=expert_count,
        stream_id=moe.stream_id,
        activation_type=moe.activation_function,
        is_inference_mode_enabled=not training,
    )
    with torch.no_grad():
        f_k = _global_f_k_from_local_indices(expert_indices, expert_count, top_k)
    return output.view(original_shape), f_k, base_scores.detach()


def forward_moe_with_bias(
    moe: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    expert_counts_out: dict[str, torch.Tensor] | None = None,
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
    if expert_counts_out is not None:
        expert_counts_out["_expert_counts"] = torch.bincount(
            expert_indices.long(), minlength=E
        ).detach()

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

def compute_moe_forward_and_aux_loss(config: Any, moe: Any, hidden_states: torch.Tensor, kernel_backend: Any, training: bool, collect_expert_counts: bool=False) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Run the paper Switch or sign-bias path and return routing state."""
    layer_metrics: dict[str, float] = {}
    aux_loss_type = getattr(config, 'aux_loss_type', 'switch')
    if aux_loss_type == 'loss_free':
        expert_bias = getattr(moe, '_block_expert_bias', None)
        if expert_bias is not None and _SONICMOE_FUNCTIONAL_AVAILABLE:
            expert_counts_out = {} if collect_expert_counts else None
            formal_v1_bias_rule = getattr(config, 'formal_v1_bias_rule', 'softmax_bias')
            sign_bias_activation = getattr(config, 'sign_bias_score_activation', None)
            sign_bias_gain = getattr(config, 'sign_bias_gain_normalization', None)
            if sign_bias_activation is not None:
                hidden_states, f_k, scores = forward_moe_with_configurable_score_bias(moe, hidden_states, expert_bias, kernel_backend, training, sign_bias_activation, sign_bias_gain, expert_counts_out)
                layer_metrics['_f_k'] = f_k
                layer_metrics['_scores'] = scores
            elif formal_v1_bias_rule == 'sigmoid_aligned':
                hidden_states, f_k, _logits, scores = forward_moe_with_sigmoid_score_bias(moe, hidden_states, expert_bias, kernel_backend, training, expert_counts_out)
                layer_metrics['_f_k'] = f_k
                layer_metrics['_scores'] = scores
            else:
                hidden_states, f_k, scores = forward_moe_with_bias(moe, hidden_states, expert_bias, kernel_backend, training, expert_counts_out)
                layer_metrics['_f_k'] = f_k
                layer_metrics['_scores'] = scores
            if expert_counts_out is not None:
                layer_metrics.update(expert_counts_out)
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
