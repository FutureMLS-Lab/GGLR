"""Unified MoE load-balancing losses and forward helpers.

All auxiliary-loss approaches for sonicmoe-based MoE models live here so that
both ``moe_transformer`` and ``moe_loop_transformer`` can share the same logic.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from custom_components.scattermoe_dispatch import scattermoe_general_routing_inputs
from custom_metrics import _apply_moe_activation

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


def maxvio_from_expert_counts(counts: torch.Tensor) -> float | None:
    """Max violation from per-expert assignment counts (DP-global after reduce).

    Returns ``(max_e count_e - mean_e count_e) / mean_e count_e`` or ``None`` if
    the total count is zero. Mutates ``counts`` in-place via sum-reduce.
    """
    if not isinstance(counts, torch.Tensor):
        counts = torch.as_tensor(counts, dtype=torch.float32)
    counts = counts.detach().to(dtype=torch.float32).clone()
    _all_reduce_sum_(counts)
    expected = counts.sum() / counts.numel()
    if expected <= 0:
        return None
    return float((counts.max() - expected) / expected)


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


@torch.no_grad()
def apply_rms_norm_expert_bias_update_(
    expert_bias: torch.Tensor,
    step_f_k_sum: torch.Tensor,
    step_micro_batch_count: torch.Tensor,
    *,
    target_load_fraction: float,
    alpha: float,
) -> bool:
    """Apply the C0 rms_norm loss-free bias update and reset accumulators."""
    n_micro = int(step_micro_batch_count.item())
    if n_micro <= 0:
        return False
    avg_f_k = step_f_k_sum / float(n_micro)
    error = float(target_load_fraction) - avg_f_k
    rms = (error ** 2).mean().sqrt().clamp(min=1e-8)
    expert_bias.add_(float(alpha) * error / rms)
    step_f_k_sum.zero_()
    step_micro_batch_count.zero_()
    return True


def aggregate_expert_token_metrics(custom_metric_accumulators: dict[str, list[float]]) -> dict[str, float]:
    """Average per-layer expert token count metric samples without renaming them."""
    return {
        key: sum(values) / len(values)
        for key, values in custom_metric_accumulators.items()
        if key.startswith("expert_tokens/layer_") and values
    }


def record_expert_token_metrics_from_layers(
    layers: Iterable[Any],
    custom_metrics: dict[str, float],
    *,
    collect_load_balance_metrics: bool,
) -> None:
    """Record per-layer expert token counts from actual MoE layer state."""
    if not collect_load_balance_metrics:
        return
    for layer in layers:
        counts = getattr(layer, "latest_expert_token_counts", None)
        if counts is None:
            continue
        counts_cpu = counts.detach().to(torch.float32).cpu()
        for expert_idx, value in enumerate(counts_cpu.tolist()):
            custom_metrics[
                f"expert_tokens/layer_{layer.layer_idx:02d}/expert_{expert_idx:02d}"
            ] = float(value)


def update_loss_free_biases_after_optimizer_step(
    model_parts: list[Any],
    *,
    aux_loss_type: str,
    optimizer_step_applied: bool,
    bias_kwargs: dict[str, Any] | None = None,
) -> bool:
    """Run C0 loss-free bias updates only after a real optimizer step."""
    if not optimizer_step_applied:
        return False
    if aux_loss_type not in ("loss_free", "loss_free_exploration"):
        return False
    for model_part in model_parts:
        with torch.no_grad():
            model_part.update_expert_biases(**(bias_kwargs or {}))
    return True


def _router_logits(
    moe: Any,
    flat: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Router pre-activation logits for the (functional) gradient-trained router.

    Default: the plain affine map ``F.linear(flat, W[, bias])`` (weight dtype),
    exactly as before.

    When the COSINE functional router is enabled on this layer
    (``moe._cosine_router`` set at block init), instead return TEMPERED COSINE
    logits ``(x̂ · r̂_j) / temp``: the router rows ``r_j`` are L2-normalized
    (unit sphere -- pinned every optimizer step by
    ``MoETransformerForCausalLM.project_cosine_routers``) and the token ``x`` is
    optionally L2-normalized (``moe._cosine_router_normalize_token``), matching
    the geometric power-router's directional cosine score. ``temp`` is required
    because cosines live in [-1, 1] (an un-tempered softmax/sigmoid is near-flat).

    The cosine path IGNORES ``bias`` -- the cosine router carries no additive
    logit bias of its own; load balancing is the separate loss-free expert bias
    that callers add downstream. Rows/token are normalized in the activation
    dtype (cheap, mirrors the geometric router's attn_proj memory-aware
    projection) and only the small ``(T, E)`` result is upcast to fp32 for a
    stable softmax / quantile / sigmoid downstream. Gradient flows through both
    the normalized rows (into ``W``) and the token, exactly like the affine
    router; the post-step retraction keeps ``W``'s rows on the sphere.
    """
    if not getattr(moe, "_cosine_router", False):
        return F.linear(flat, moe.router.weight, bias)
    temp = float(getattr(moe, "_cosine_router_temp", 0.1))
    w = F.normalize(moe.router.weight, dim=-1)              # (E, d) unit rows
    x = flat
    if getattr(moe, "_cosine_router_normalize_token", True):
        x = F.normalize(flat, dim=-1)                       # (T, d) unit tokens
    if w.dtype != x.dtype:
        w = w.to(x.dtype)
    return (x @ w.t()).float() / temp                       # (T, E) fp32 cosine/temp


# ---------------------------------------------------------------------------
# Pure loss functions
# ---------------------------------------------------------------------------

def compute_simbal_loss(router_weight: torch.Tensor) -> torch.Tensor:
    """SimBal orthogonality loss: ||W W^T - I_E||_1 (entrywise L1 norm).

    Reformulated to avoid mixing DTensor with a plain ``torch.eye`` (which raises
    under FSDP/TP). For a square ``E x E`` Gram matrix ``G = W W^T``:
        ||G - I||_1 = sum |G_ij| over off-diagonals + sum |G_ii - 1| over diagonal
    Both terms stay in whatever tensor type ``W`` is (DTensor or plain Tensor),
    matching the working pattern used by ``compute_router_spectral_norm``.
    """
    w = router_weight.float()
    gram = w @ w.T  # [E, E], same type as w (DTensor stays DTensor)
    abs_gram = gram.abs()
    diag = torch.diagonal(gram, 0)
    off_diag_sum = abs_gram.sum() - diag.abs().sum()
    diag_dev_sum = (diag - 1.0).abs().sum()
    return off_diag_sum + diag_dev_sum


def compute_rv_loss(scores: torch.Tensor) -> torch.Tensor:
    """Routing variance loss: -mean_j[Var_pop(s_j)].

    Args:
        scores: [N, E] softmax routing probabilities (must retain grad
                through router.weight for the loss to be useful).
    """
    return -scores.var(dim=0, correction=0).mean()


def _expert_forward_per_token_fused(
    flat: torch.Tensor,
    expert_indices: torch.Tensor,
    moe_layer: Any,
    training: bool = True,
) -> torch.Tensor:
    """Fast per-slot expert forward using sonicmoe's fused expert kernel.

    Equivalent to :func:`_expert_forward_per_token` but issues ONE fused
    expert-MLP kernel launch instead of ``2 * num_experts`` separate
    ``F.linear`` calls. Gradients flow to ``moe_layer.c_fc`` /
    ``moe_layer.c_proj`` (and biases if any) exactly like the main MoE
    forward path -- this uses the same kernel as ``forward_moe_with_bias``.

    Args:
        flat: [N, D] token activations in the experts' parameter dtype.
        expert_indices: [N] (one expert id per token, this slot only).
        moe_layer: sonicmoe MoE module.
        training: passed through to the kernel as
            ``is_inference_mode_enabled=not training`` so gradients are
            kept when training.

    Returns [N, D] in the original token order.
    """
    assert _SONICMOE_FUNCTIONAL_AVAILABLE
    N = flat.size(0)
    E = moe_layer.num_experts

    # One expert per token in this slot, so gate weight = 1 (we want the raw
    # expert output, not gate-weighted). Token order is already 0..N-1.
    router_scores = torch.ones(N, device=flat.device, dtype=flat.dtype)
    token_indices = torch.arange(N, device=flat.device, dtype=torch.int32)
    expert_indices_i32 = expert_indices.to(torch.int32).contiguous()

    out, _ = moe_general_routing_inputs(
        x=flat,
        router_scores=router_scores,
        token_indices=token_indices,
        expert_indices=expert_indices_i32,
        w1=moe_layer.c_fc.weight.permute(1, 2, 0),
        b1=moe_layer.c_fc.bias,
        w2=moe_layer.c_proj.weight.permute(1, 2, 0),
        b2=moe_layer.c_proj.bias,
        E=E,
        stream_id=moe_layer.stream_id,
        activation_type=moe_layer.activation_function,
        is_inference_mode_enabled=not training,
    )
    return out


def _expert_forward_per_token(
    flat: torch.Tensor,
    expert_indices: torch.Tensor,
    moe_layer: Any,
) -> torch.Tensor:
    """Reference per-slot expert forward (sort-split-cat over E experts).

    Used as a fallback when ``sonicmoe.functional`` is unavailable. Slow
    relative to :func:`_expert_forward_per_token_fused` because it issues
    ``2 * num_experts`` individual ``F.linear`` calls; prefer the fused
    version on GPUs with sonicmoe installed.

    Returns [N, D] in the original token order.
    """
    N, D = flat.shape
    E = moe_layer.num_experts

    with torch.no_grad():
        sort_perm = expert_indices.argsort()
        expert_freq = torch.bincount(expert_indices, minlength=E)

    sorted_flat = flat[sort_perm]
    groups = sorted_flat.split(expert_freq.tolist(), dim=0)

    c_fc_w = moe_layer.c_fc.weight
    c_fc_b = moe_layer.c_fc.bias
    c_proj_w = moe_layer.c_proj.weight
    c_proj_b = moe_layer.c_proj.bias

    out_groups: list[torch.Tensor] = []
    for e in range(E):
        if expert_freq[e] == 0:
            out_groups.append(flat.new_empty(0, D))
            continue
        h = F.linear(
            groups[e], c_fc_w[e],
            None if c_fc_b is None else c_fc_b[e],
        )
        h = _apply_moe_activation(h, moe_layer.activation_function)
        out = F.linear(
            h, c_proj_w[e],
            None if c_proj_b is None else c_proj_b[e],
        )
        out_groups.append(out)

    sorted_output = torch.cat(out_groups, dim=0)
    unsort_perm = sort_perm.argsort()
    return sorted_output[unsort_perm]


def compute_expert_orth_loss(
    moe_layer: Any,
    flat: torch.Tensor,
    topk_indices: torch.Tensor,
    eps: float = 1e-8,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Expert orthogonalization loss L_o: mean per token (1/N of the pointwise sum).

    ``N`` is ``flat.shape[0]`` (the token batch passed in — full layer batch or
    a subsample from ``_maybe_compute_expert_orth_addon``).

    Args:
        moe_layer: sonicmoe MoE module (provides c_fc, c_proj weights).
        flat: [N, D] flattened, detached hidden states. Run in the experts'
              parameter dtype (e.g. bf16) to keep peak memory low.
        topk_indices: [N, K] pre-computed top-k expert indices (no grad).
        eps: numerical stability term in denominator.
        use_checkpoint: if True, wrap each per-slot expert forward
              in ``torch.utils.checkpoint`` so the large ``[N, intermediate]``
              activation tensor is *not* kept until backward but recomputed.
              Costs roughly one extra expert forward per backward; saves a
              substantial amount of activation memory (this term is one of
              the dominant memory consumers when enabled per-layer).

    Gradients flow to expert MLP weights (c_fc, c_proj) only.
    """
    top_k = topk_indices.shape[1]

    # Match flat dtype to expert weight dtype to avoid F.linear dtype mismatch
    # and to keep activations in bf16 (half memory vs fp32).
    expert_param_dtype = moe_layer.c_fc.weight.dtype
    if flat.dtype != expert_param_dtype:
        flat = flat.to(expert_param_dtype)

    # Prefer the fused sonicmoe kernel (1 launch per slot) over the reference
    # sort-split-cat loop (~2 * num_experts launches per slot). The fused path
    # is the same kernel used by the main MoE forward, so it's well-optimized
    # for these tile sizes.
    if _SONICMOE_FUNCTIONAL_AVAILABLE:
        def _slot_forward(flat_in: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return _expert_forward_per_token_fused(
                flat_in, idx, moe_layer, training=True,
            )
    else:
        def _slot_forward(flat_in: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return _expert_forward_per_token(flat_in, idx, moe_layer)

    expert_outputs: list[torch.Tensor] = []
    for k_slot in range(top_k):
        idx = topk_indices[:, k_slot]
        if use_checkpoint:
            # ``use_reentrant=False`` is the modern checkpoint API and lets
            # us pass non-tensor module captures (moe_layer) via closure.
            out = torch.utils.checkpoint.checkpoint(
                _slot_forward, flat, idx, use_reentrant=False,
            )
        else:
            out = _slot_forward(flat, idx)
        expert_outputs.append(out)

    # Reductions: do element-wise products / squares in the expert dtype
    # (no extra full-tensor fp32 copies), then accumulate the per-token sum in
    # fp32 via ``.sum(dtype=torch.float32)`` for numerical stability.
    total_loss = flat.new_zeros((), dtype=torch.float32)
    for j in range(top_k):
        for k in range(top_k):
            if j == k:
                continue
            dot = (expert_outputs[j] * expert_outputs[k]).sum(
                dim=-1, dtype=torch.float32,
            )
            norm_sq_k = (expert_outputs[k] * expert_outputs[k]).sum(
                dim=-1, dtype=torch.float32,
            ) + eps
            total_loss = total_loss + (dot * dot / norm_sq_k).sum()

    n = flat.shape[0]
    if n == 0:
        return flat.new_zeros((), dtype=torch.float32)
    return total_loss / n


# ---------------------------------------------------------------------------
# Expert-orth add-on helper
# ---------------------------------------------------------------------------

def _maybe_compute_expert_orth_addon(
    config: Any,
    moe: Any,
    pre_moe_hidden: torch.Tensor,
    layer_metrics: dict[str, Any],
    aux_loss_type: str,
    training: bool,
) -> None:
    """Optionally compute the expert orthogonalization add-on term.

    Enabled by ``config.enable_expert_orth_loss``. Combinable with any
    ``aux_loss_type`` except ``"expert_div"`` (which already includes this
    term internally; we skip to avoid double-counting).

    Side effect: stores the (already coef'd) term at
    ``layer_metrics["_expert_orth_addon"]`` and a scalar at
    ``layer_metrics["expert_orth_loss"]`` (mean per token, before coef). Crucially, the term is NOT
    folded into ``aux_loss``: it travels separately so the combiner can
    add it to the objective without ``aux_loss_coef`` scaling.

    Gradient isolation: by construction, grad of the returned term reaches
    only this layer's expert MLP parameters (``moe.c_fc`` and ``moe.c_proj``,
    plus their biases). The hidden state is detached before the expert
    forward, and top-k expert indices are taken under ``no_grad``, so:
      - no gradient flows through ``moe.router.weight`` (router params);
      - no gradient flows to upstream layers, embeddings, or this layer's
        pre-norm.

    Top-k indices match what the model actually routes to: if a loss-free
    expert bias buffer is registered (``moe._block_expert_bias``), the
    biased logits are used; otherwise, raw router logits are used.
    """
    if not (training and getattr(config, "enable_expert_orth_loss", False)):
        return
    if aux_loss_type == "expert_div":
        return

    # Keep ``flat`` in the experts' (typically bf16) dtype to avoid a wasted
    # fp32 intermediate of shape [N, hidden_size]. The router top-k is computed
    # under ``no_grad`` so its dtype/precision does not affect grads.
    flat = pre_moe_hidden.detach().reshape(-1, moe.hidden_size)
    with torch.no_grad():
        # Match the routing math of the actual MoE forward exactly:
        #   * raw router logits in the router weight's dtype (same as the
        #     model's main forward; no fp32 upcast),
        #   * softmax,
        #   * for loss-free paths, ADD bias to the SOFTMAX SCORES (NOT to
        #     raw logits) before topk -- this is the formulation used by
        #     ``forward_moe_with_bias`` / DeepSeek's loss-free routing.
        # Doing it this way guarantees that the experts the orth term
        # orthogonalizes are the same experts the model actually routes
        # tokens to.
        router_logits = _router_logits(moe, flat)
        scores_for_topk = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        expert_bias = getattr(moe, "_block_expert_bias", None)
        if expert_bias is not None:
            scores_for_topk = scores_for_topk + expert_bias.to(scores_for_topk.dtype).unsqueeze(0)
        topk_indices = scores_for_topk.topk(moe.top_k, dim=-1).indices

    # Optional token subsampling. ``compute_expert_orth_loss`` returns the mean
    # over the tokens it sees; a uniform subsample yields an unbiased estimate
    # of the full-batch mean and cuts activation memory + compute by ~N/n.
    N = flat.shape[0]
    sample_size = getattr(config, "expert_orth_loss_token_sample_size", None)
    if isinstance(sample_size, int) and 0 < sample_size < N:
        with torch.no_grad():
            perm = torch.randperm(N, device=flat.device)[:sample_size]
        flat_s = flat.index_select(0, perm)
        topk_s = topk_indices.index_select(0, perm)
    else:
        flat_s = flat
        topk_s = topk_indices

    use_checkpoint = bool(getattr(config, "expert_orth_loss_use_checkpoint", False))

    if use_checkpoint:
        # Wrap the full orth-loss compute in a single gradient checkpoint:
        # ``[n, hidden]`` expert outputs and intermediates are NOT kept until
        # backward; the second expert forward is replayed during backward of
        # the orth subgraph. Use this only when memory is tight (e.g. very
        # large ``sample_size`` or no subsampling at all).
        def _compute_orth(flat_in: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return compute_expert_orth_loss(moe, flat_in, idx, use_checkpoint=False)

        orth_loss = torch.utils.checkpoint.checkpoint(
            _compute_orth, flat_s, topk_s, use_reentrant=False,
        )
    else:
        orth_loss = compute_expert_orth_loss(
            moe, flat_s, topk_s, use_checkpoint=False,
        )

    orth_term = config.expert_orth_loss_coef * orth_loss

    layer_metrics["expert_orth_loss"] = orth_loss.detach().item()
    layer_metrics["_expert_orth_addon"] = orth_term


# ---------------------------------------------------------------------------
# Lyapunov-based auxiliary loss
# ---------------------------------------------------------------------------

def compute_lyapunov_aux_loss(
    moe: Any,
    hidden_states: torch.Tensor,
    lyapunov_queue: torch.Tensor,
    constraint_type: str,
    beta: float,
    kernel_backend: Any,
    training: bool,
    tau: float = 0.1,
    queue_type: str = "cumulative",
    top_k_type: str = "weighted",
    isolated_router_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lyapunov drift-plus-penalty auxiliary loss with virtual queue tracking.

    Runs the standard MoE forward, then computes the constraint g_k and its
    differentiable surrogate g_bar_k. The aux loss ``sum_k Q_k * g_bar_k`` is
    formed against ``Q_t`` BEFORE the current step's ``g_k`` is folded in, so
    that the queue follows the lagged recursion

        Q_t = (1 - beta) * Q_{t-1} + (beta *) g_k(t - 1)

    (with the ``beta *`` factor present in the ``ema`` variant and absent in
    the ``cumulative`` variant). The in-place queue update under ``no_grad``
    happens AFTER the loss is computed, so the current step's ``g_k`` does
    not leak into the coefficient multiplying ``g_bar_k(t)``.

    Args:
        moe: sonicmoe MoE layer.
        hidden_states: input to the MoE layer (any shape, last dim = hidden).
        lyapunov_queue: [E] virtual queue buffer, modified in-place.
        constraint_type: "load_balance", "variance", or "cross_entropy".
        beta: exponential decay coefficient for the queue.
        kernel_backend: sonicmoe kernel backend enum.
        training: whether we're in training mode.
        tau: temperature for soft indicator (only used by "cross_entropy").
        queue_type: "cumulative" (Q += g_k) or "ema" (Q += beta * g_k).
        For ``load_balance``, hard ``g_k = f_k - K/E``; surrogate ``g_bar_k = p_k``
        (mean softmax mass per expert), not ``p_k - K/E``.
        top_k_type: For ``cross_entropy`` only. ``weighted`` uses
            ``scores * sigmoid((scores - gamma_i) / tau)`` as the soft indicator
            mass; ``unweighted`` uses plain ``sigmoid``. Differentiable surrogate
            is ``g_bar_k = f_hat_k`` (mean soft mass per expert). Hard queue
            ``g_k`` always uses ``f_k - K/E``.
        isolated_router_grad: if True, the router-logits used to build the
            differentiable surrogate are recomputed from a *detached* copy of
            the MoE-input hidden states. This restricts ``aux_loss``'s
            autograd-graph to the path ``router.weight -> router_logits ->
            scores -> g_bar_k``, so the gradient of ``aux_loss`` reaches only
            this layer's router params and nothing else (no earlier layers,
            no pre-norm, no embeddings, no earlier routers, no expert MLPs).
            The MoE main forward path (``moe_output``) is unaffected.

    Returns:
        (moe_output, aux_loss) where aux_loss has grad through the router
        softmax scores only. The queue is updated in-place as a side effect.
    """
    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    N = flat.size(0)  # micro-batch token count
    E = moe.num_experts
    K = moe.top_k

    # For the aux-loss subgraph, optionally detach the router input so the
    # gradient cannot leak to layers upstream of this MoE block. This does
    # NOT affect the main MoE forward below, which still consumes the
    # original (graph-attached) ``hidden_states``.
    flat_for_aux = flat.detach() if isolated_router_grad else flat
    router_bias = getattr(moe.router, "bias", None)
    router_logits = F.linear(flat_for_aux, moe.router.weight, router_bias)
    scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)  # [N, E]

    with torch.no_grad():
        topk_indices = router_logits.topk(K, dim=-1).indices  # [N, K]

    # --- Run MoE forward (standard path) ---
    moe_output, _ = moe(
        hidden_states,
        kernel_backend_moe=kernel_backend,
        is_inference_mode=not training,
    )

    # --- Compute hard routing statistics (shared by all constraint types) ---
    with torch.no_grad():
        one_hot = torch.zeros(N, E, device=flat.device, dtype=torch.float32)
        for k_slot in range(K):
            one_hot.scatter_add_(
                1, topk_indices[:, k_slot:k_slot+1],
                torch.ones(N, 1, device=flat.device, dtype=torch.float32),
            )
        expert_counts = one_hot.sum(dim=0)  # [E]
        f_k = expert_counts / N  # [E]

    target = K / E  # pi = K/n

    # --- Compute constraint g_k and surrogate g_bar_k ---
    if constraint_type == "load_balance":
        # g_k = f_k - K/n (no grad, discrete)
        with torch.no_grad():
            g_k = f_k - target  # [E]

        # g_bar_k = p_k (differentiable surrogate; queue still driven by g_k)
        p_k = scores.mean(dim=0)  # [E], has grad
        g_bar_k = p_k

    elif constraint_type == "variance":
        # g_k = N/4 - sum_i (delta_{ik} - f_k)^2
        with torch.no_grad():
            deviation_sq = (one_hot - f_k.unsqueeze(0)) ** 2  # [N, E]
            sum_dev_sq = deviation_sq.sum(dim=0)  # [E]
            g_k = N / 4.0 - sum_dev_sq  # [E]

        # g_bar_k = N/4 - sum_i (s_{ik} - p_k)^2 (differentiable)
        p_k = scores.mean(dim=0)  # [E], has grad
        surrogate_dev_sq = (scores - p_k.unsqueeze(0)) ** 2  # [N, E]
        sum_surrogate_dev_sq = surrogate_dev_sq.sum(dim=0)  # [E]
        g_bar_k = N / 4.0 - sum_surrogate_dev_sq  # [E]

    elif constraint_type == "cross_entropy":
        if top_k_type not in ("weighted", "unweighted"):
            raise ValueError(
                f"lyapunov_top_k_type must be 'weighted' or 'unweighted', got {top_k_type!r}",
            )
        # Queue uses same hard constraint as load_balance: g_k = f_k - K/n
        with torch.no_grad():
            g_k = f_k - target  # [E]

        # Surrogate: soft top-k mass per expert, mean over tokens -> f_hat_k; g_bar_k = f_hat_k
        # gamma_i = K-th largest score for token i (stop-gradiented threshold)
        with torch.no_grad():
            topk_scores_sorted = scores.topk(K, dim=-1).values  # [N, K]
            gamma_i = topk_scores_sorted[:, -1]  # [N] -- the K-th largest

        gate = torch.sigmoid((scores - gamma_i.unsqueeze(1)) / tau)  # [N, E]
        if top_k_type == "weighted":
            # Soft indicator: delta_hat_ik = s_ik * sigma((s_ik - sg[gamma_i]) / tau)
            soft_delta = scores * gate
        else:
            # Unweighted: delta_hat_ik = sigma((s_ik - sg[gamma_i]) / tau)
            soft_delta = gate
        # [N, E], has grad through scores

        # Batch soft-load: f_hat_k = (1/N) * sum_i soft_delta_{ik}
        f_hat_k = soft_delta.mean(dim=0)  # [E], has grad
        g_bar_k = f_hat_k

    else:
        raise ValueError(
            f"Unknown lyapunov_constraint_type: {constraint_type!r}. "
            f"Expected 'load_balance', 'variance', or 'cross_entropy'."
        )

    # --- Compute Lyapunov aux loss (sum_k Q_k * g_bar_k, Q detached) ---
    # Use Q_t BEFORE folding in this step's g_k, so that
    #   Q_t = (1 - beta) * Q_{t-1} + (beta *) g_k(t - 1)
    # i.e. the queue summarizes only past batches' constraint values and the
    # current step's g_k cannot leak into the coefficient of g_bar_k(t).
    aux_loss = (lyapunov_queue.detach() * g_bar_k).sum()

    # --- Update virtual queue (in-place, no grad) ---
    # After this update, on entry of step t+1 the queue will hold
    #   Q_{t+1} = (1 - beta) * Q_t + (beta *) g_k(t),
    # so g_k(t) acts as g_k((t+1) - 1) on the next call.
    with torch.no_grad():
        if queue_type == "ema":
            lyapunov_queue.mul_(1.0 - beta).add_(beta * g_k)
        else:
            lyapunov_queue.mul_(1.0 - beta).add_(g_k)

    return moe_output, aux_loss, f_k, scores


# ---------------------------------------------------------------------------
# Quantile Balancing (QB) bias update
# ---------------------------------------------------------------------------

def quantile_bias_update(
    scores: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    num_iters: int = 1,
) -> torch.Tensor:
    """One optimizer-step's worth of Quantile Balancing bias updates.

    Implements the alternating quantile solve from "MoE Odyssey 6: Optimal
    Allocation for Equilibrium" (https://kexue.fm/archives/11619). The blog
    derives QB as the dual of an integer-LP optimal-allocation problem and
    obtains the algorithm:

        Init  beta = 0      # blog state, shape [n]
        Loop:
            alpha[i] = Quantile_{1 - k/n}( s[i, :] - beta[:] )    # per token
            beta[j]  = Quantile_{1 - k/n}( s[:, j] - alpha[:] )   # per expert
        Output: pick top-k of (s_i - beta) per token.

    This codebase stores ``expert_bias = -beta`` (because
    :func:`forward_moe_with_bias` ADDS bias to softmax scores instead of
    subtracting), so the algorithm becomes, with ``b = expert_bias``:

        alpha[i] = Quantile_{1 - k/n}( s[i, :] + b[:] )
        b_new[j] = -Quantile_{1 - k/n}( s[:, j] - alpha[:] )

    which matches the formulation used in the Marin/Levanter QB
    implementation (b is the persistent state; alpha is batch-local).

    Args:
        scores: [N, E] softmax routing probabilities for ALL tokens that
            fed this optimizer step (concatenated across micro-batches,
            rank-local). Should be fp32 and detached.
        expert_bias: [E] current expert bias, used as a warm start. NOT
            mutated by this function; the caller should ``copy_`` the
            returned tensor into the persistent buffer.
        top_k: number of experts selected per token (k in the blog).
        num_iters: T, number of alternating iterations. Default 1 is
            Marin's "stab4_fast" variant; with warm-starting across
            optimizer steps a single iter per step is enough to track the
            optimum (the blog's standalone demo uses T=5 because it
            re-initializes beta=0 each call).

    Returns:
        [E] new expert_bias on the same device/dtype as the input bias.
    """
    n, E = scores.shape[0], scores.shape[1]
    assert expert_bias.shape == (E,), f"expert_bias shape {expert_bias.shape} != ({E},)"
    q = 1.0 - float(top_k) / float(E)

    s = scores.to(torch.float32)
    b = expert_bias.to(torch.float32).clone()
    for _ in range(int(num_iters)):
        # alpha: per-token (1 - k/n) quantile of (s + b) over the expert axis.
        # keepdim=True so it broadcasts cleanly against [N, E] on the next line.
        alpha = torch.quantile(s + b.unsqueeze(0), q, dim=1, keepdim=True)  # [N, 1]
        # beta:  per-expert (1 - k/n) quantile of (s - alpha) over the token axis.
        beta = torch.quantile(s - alpha, q, dim=0, keepdim=False)           # [E]
        b = -beta
    return b.to(expert_bias.dtype)


# ---------------------------------------------------------------------------
# Loss-free bias forward helper
# ---------------------------------------------------------------------------

def compute_bsr(
    scores: torch.Tensor,
    expert_bias: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Bias-to-Score Ratio (BSR).

    Measures how much the loss-free expert bias dominates the router's
    learned per-token score variation:

        BSR = std(bias) / mean_i[std_e(scores_i)]

    where ``scores`` is ``softmax(router_logits)`` because that is the
    quantity the bias is actually added to in :func:`forward_moe_with_bias`
    (DeepSeek-V3 §2.1.2: ``biased = softmax + bias``).

    Args:
        scores: [N, E] per-token softmax probabilities (any dtype).
        expert_bias: [E] loss-free expert bias vector.
        eps: numerical stability term in the denominator.

    Returns:
        Scalar tensor on the same device as ``scores``.
    """
    s = scores.float()
    b = expert_bias.float()
    score_std = s.std(dim=-1).mean()
    bias_std = b.std() if b.numel() > 1 else torch.zeros((), device=b.device, dtype=b.dtype)
    return bias_std / (score_std + eps)


def compute_override_rate(
    scores: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Fraction of each token's top-k slots the loss-free bias flipped.

    Compares the biased selection ``topk(scores + bias)`` -- the experts the
    model actually routed to -- against the unbiased ``topk(scores)`` choice.
    For each token it counts the experts the bias *added* (equivalently removed,
    since both sets have size ``k``) and divides by ``k``, then averages over
    tokens. Range ``[0, 1]``:

      * ``-> 0``: the learned router is already balanced; the bias rarely changes
        the decision (it could be dropped at inference with little harm).
      * persistently high: the router wants a skewed distribution and the bias is
        constantly overriding it (heavy-tailed token density, DeepSeek-V3 §2.1.2).

    This is the same behavioural diagnostic as the geometric power-router's
    ``override_rate`` (see ``custom_models.moe_transformer.geometric_power_router``),
    so the two routing families are comparable on a scale-free axis. ``scores``
    must be whatever the bias is added to (softmax probs for the DeepSeek-V3
    softmax-additive path).

    Args:
        scores: [N, E] per-token scores the bias is added to (fp32, detached).
        expert_bias: [E] loss-free expert bias.
        top_k: number of experts selected per token.

    Returns:
        Scalar tensor (mean override fraction) on ``scores``' device.
    """
    s = scores.float()
    biased = s + expert_bias.float().unsqueeze(0)
    memb = torch.zeros_like(s, dtype=torch.bool)
    raw_memb = torch.zeros_like(s, dtype=torch.bool)
    memb.scatter_(1, biased.topk(top_k, dim=1).indices, True)
    raw_memb.scatter_(1, s.topk(top_k, dim=1).indices, True)
    flipped = (memb & ~raw_memb).sum(1).float() / float(top_k)
    return flipped.mean()


def forward_moe_with_logit_bias_sigmoid(
    moe: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor,
    kernel_backend: Any,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MoE forward with bias added to *logits* and *sigmoid* combine weights.

    Implements the routing recipe used by Marin's grug MoE for Quantile
    Balancing (https://kexue.fm/archives/11619): the bias is applied on
    the RAW LOGIT scale (not on softmax probabilities), and the combine
    (gate) weights for the K selected experts come from the sigmoid of
    the corresponding *un-biased* logits -- no softmax over K, no
    renormalization to sum to 1. The resulting per-token mixture is
    therefore non-convex.

    This is intentionally distinct from :func:`forward_moe_with_bias`
    (DeepSeek-V3 §2.1.2), which adds bias to softmax probabilities and
    uses softmax-renormalized combine weights.

    Returns:
        ``(output, f_k, original_logits, original_scores)``.
          * ``original_logits``: detached, fp32 router logits ``s``. This
            is the same quantity the bias is added to, so it is what the
            QB solver in :func:`quantile_bias_update` must consume.
          * ``original_scores``: detached fp32 ``softmax(original_logits)``,
            retained only for diagnostics (RV, disagreement probe, BSR).
    """
    if not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError(
            "sonicmoe.functional is required for logit-bias forward but is not available."
        )

    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    T = flat.size(0)
    E = moe.num_experts
    K = moe.top_k

    # Router in fp32 for QB numerical stability (matches the existing
    # loss-free path which also upcasts before softmax).
    router_logits = _router_logits(moe, flat).to(torch.float32)
    # Diagnostic softmax. Not used for routing or for gate weights here;
    # kept so RV / disagreement / BSR-on-scores callers still see a valid
    # ``_scores`` tensor.
    original_scores = F.softmax(router_logits, dim=-1)

    # QB: bias lives on the LOGIT scale. ``stop_gradient`` is implicit
    # because ``expert_bias`` is a buffer (no autograd leaf).
    biased_logits = router_logits + expert_bias.unsqueeze(0).to(router_logits.dtype)
    topk_indices = biased_logits.topk(K, dim=-1).indices  # [T, K]

    # Sigmoid of the un-biased logits at the selected experts. No
    # softmax over K and no renormalization -- the K gates are
    # independent scalars in (0, 1).
    topk_unbiased_logits = router_logits.gather(1, topk_indices)
    topk_weights = torch.sigmoid(topk_unbiased_logits).to(flat.dtype)

    router_scores = topk_weights.reshape(-1).contiguous()
    token_indices = (
        torch.arange(T, device=flat.device, dtype=torch.int32)
        .repeat_interleave(K)
        .contiguous()
    )
    expert_indices = topk_indices.reshape(-1).to(torch.int32).contiguous()

    output, _ = moe_general_routing_inputs(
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

    with torch.no_grad():
        f_k = _global_f_k_from_local_indices(expert_indices, E, K)

    return output, f_k, router_logits.detach(), original_scores.detach()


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
# Exploration forward helper
# ---------------------------------------------------------------------------

def forward_moe_with_exploration(
    moe: Any,
    hidden_states: torch.Tensor,
    exploration_lambda_t: float,
    kernel_backend: Any,
    training: bool,
    isolated_router_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MoE forward with per-token uniform exploration, using fused expert kernels.

    Exploration only affects the discrete routing decision (which experts
    process which tokens).  The continuous weighting always uses the
    original router softmax scores so that gradients flow back to
    ``router.weight`` from all tokens, including exploring ones.

    Args:
        isolated_router_grad: if True, the router-logits used to build the
            switch-style ``aux_loss`` are recomputed from a *detached* copy of
            the input hidden states, so ``aux_loss`` has gradient only into
            this layer's router params. The main expert-output path still
            consumes the graph-attached gate weights so the LM loss continues
            to backprop normally.
    """
    if not _SONICMOE_FUNCTIONAL_AVAILABLE:
        raise ImportError(
            "sonicmoe.functional is required for exploration forward but is not available."
        )

    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)
    T = flat.size(0)
    E = moe.num_experts
    K = moe.top_k

    router_logits = _router_logits(moe, flat)
    original_scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)

    explore_mask = torch.rand(T, device=flat.device) < exploration_lambda_t

    if explore_mask.any():
        num_explore = explore_mask.sum()
        routing_logits = router_logits.clone()
        routing_logits[explore_mask] = torch.randn(
            num_explore, E, device=flat.device, dtype=router_logits.dtype
        )
    else:
        routing_logits = router_logits

    # Use plain torch.topk instead of TC_Softmax_Topk_Router_Function to avoid
    # API drift (the fused kernel signature has changed between sonicmoe versions
    # and we only need the indices here -- gate weights come from original_scores).
    # topk(logits) and topk(softmax(logits)) yield the same indices.
    topk_indices = routing_logits.topk(K, dim=-1).indices

    # Gate weights from ORIGINAL (un-perturbed) scores, renormalized to sum to 1
    # across the K selected experts to match sonicmoe's standard convention
    # (`is_softmax_over_topk=True` in moe_TC_softmax_topk_layer).
    topk_scores = original_scores.gather(1, topk_indices.long())
    topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    router_scores = topk_scores.reshape(-1).contiguous()
    token_indices = (
        torch.arange(T, device=flat.device, dtype=torch.int32)
        .repeat_interleave(K)
        .contiguous()
    )
    expert_indices = topk_indices.reshape(-1).to(torch.int32).contiguous()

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

    if isolated_router_grad:
        # Build a detached subgraph for the aux loss so its gradient cannot
        # reach the layer's input or anything upstream. ``router.weight``
        # (and bias if any) is still the only learnable leaf on this path.
        router_bias = getattr(moe.router, "bias", None)
        aux_router_logits = _router_logits(moe, flat.detach(), router_bias)
        aux_scores = F.softmax(aux_router_logits, dim=-1, dtype=torch.float32)
        aux_loss = moe._compute_switch_loss(
            aux_router_logits, aux_scores, expert_frequency,
        )
    else:
        aux_loss = moe._compute_switch_loss(
            router_logits, original_scores, expert_frequency,
        )
    return output, aux_loss


# ---------------------------------------------------------------------------
# Unified dispatch: single entry point for block-level MoE forward + aux loss
# ---------------------------------------------------------------------------

def compute_moe_forward_and_aux_loss(
    config: Any,
    moe: Any,
    hidden_states: torch.Tensor,
    kernel_backend: Any,
    training: bool,
    exploration_lambda_t: float | None = None,
    lyapunov_queue: torch.Tensor | None = None,
    aux_loss_type_override: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Run the MoE forward pass and compute the appropriate auxiliary loss.

    Dispatches based on ``aux_loss_type_override`` if provided, else ``config.aux_loss_type``:
      - ``"switch"``              : standard switch aux loss
      - ``"loss_free"``           : DeepSeek loss-free (bias-based)
      - ``"loss_free_exploration"``: loss-free with uniform exploration
      - ``"expert_div"``          : expert diversification (RV + orth)
      - ``"lyapunov_lb"``         : Lyapunov load-balance; queue on ``f_k - K/E``,
        surrogate ``g_bar_k = p_k`` (mean softmax load per expert)
      - ``"lyapunov_var"``        : Lyapunov with variance constraint
      - ``"lyapunov_ce"``         : Lyapunov CE path: queue on ``f_k - K/E``, surrogate
        ``g_bar_k = f_hat_k`` from soft top-k mass (``lyapunov_top_k_type``:
        ``weighted`` vs ``unweighted``)

    Returns:
        ``(hidden_states, aux_loss, layer_metrics)`` where *layer_metrics* is a
        dict of per-layer scalar metrics that callers can expose for logging.

    Isolated-router-grad mode:
        When ``config.aux_loss_isolated_router_grad`` is ``True``, the
        differentiable ``aux_loss`` of this MoE layer is built from a
        *detached* copy of the layer's input hidden states. Consequently
        ``aux_loss.backward()`` only deposits gradient on **this layer's**
        learnable leaves of the aux subgraph (no propagation to earlier
        layers, this layer's pre-norm, earlier MoE routers, or anything
        upstream). The main MoE forward path (and thus the LM loss) is
        unaffected; the LM gradient still reaches every parameter.

        Per-mode effect:
          - ``switch`` / ``lyapunov_lb`` / ``lyapunov_var`` / ``lyapunov_ce``
            / ``loss_free_exploration``: aux gradient lands ONLY on this
            layer's ``moe.router.weight`` (and ``moe.router.bias`` if any).
          - ``expert_div``: already detaches the pre-MoE hidden state for
            its router subgraph, so this flag is a no-op. Note that
            ``expert_div``'s orthogonalization term is, by design,
            differentiated through ``moe.c_fc.weight`` / ``moe.c_proj.weight``
            (this layer's expert MLPs) -- it never leaked to earlier layers
            even without the flag.
          - ``loss_free``: no differentiable ``aux_loss`` tensor; flag has
            nothing to gate.
    """
    layer_metrics: dict[str, float] = {}
    aux_loss_type = aux_loss_type_override or getattr(config, "aux_loss_type", "switch")
    isolated_router_grad = bool(
        getattr(config, "aux_loss_isolated_router_grad", False)
    )

    # --- Expert diversification (RV + orth) --------------------------------
    if aux_loss_type == "expert_div" and training:
        pre_moe_hidden = hidden_states
        hidden_states, _ = moe(
            hidden_states,
            kernel_backend_moe=kernel_backend,
            is_inference_mode=False,
        )
        flat = pre_moe_hidden.detach().reshape(-1, pre_moe_hidden.shape[-1]).float()
        router_logits = F.linear(flat, moe.router.weight.float())
        scores = F.softmax(router_logits, dim=-1)
        with torch.no_grad():
            topk_indices = router_logits.topk(moe.top_k, dim=-1).indices

        rv_loss = compute_rv_loss(scores)
        orth_loss = compute_expert_orth_loss(moe, flat, topk_indices)
        aux_loss = (
            config.rv_loss_coef * rv_loss
            + config.expert_orth_loss_coef * orth_loss
        )
        layer_metrics["rv_loss"] = rv_loss.detach().item()
        layer_metrics["expert_orth_loss"] = orth_loss.detach().item()
        return hidden_states, aux_loss, layer_metrics

    # --- Loss-free with uniform exploration --------------------------------
    if aux_loss_type == "loss_free_exploration":
        if exploration_lambda_t is not None and exploration_lambda_t > 0:
            pre_moe_hidden_lfe = hidden_states
            hidden_states, aux_loss = forward_moe_with_exploration(
                moe, hidden_states, exploration_lambda_t, kernel_backend, training,
                isolated_router_grad=isolated_router_grad,
            )
            _maybe_compute_expert_orth_addon(
                config, moe, pre_moe_hidden_lfe, layer_metrics,
                aux_loss_type, training,
            )
            return hidden_states, aux_loss, layer_metrics
        # If exploration_lambda_t is not provided yet, fall through to loss_free
        # (this happens at inference or before training_iteration is passed)

    # --- Lyapunov-based auxiliary loss -------------------------------------
    if aux_loss_type in ("lyapunov_lb", "lyapunov_var", "lyapunov_ce") and training and lyapunov_queue is not None:
        _lyapunov_map = {
            "lyapunov_lb": "load_balance",
            "lyapunov_var": "variance",
            "lyapunov_ce": "cross_entropy",
        }
        constraint_type = _lyapunov_map[aux_loss_type]
        beta = getattr(config, "lyapunov_beta", 0.001)
        tau = getattr(config, "lyapunov_tau", 0.1)
        queue_type = getattr(config, "lyapunov_queue_type", "cumulative")
        top_k_type = getattr(config, "lyapunov_top_k_type", "weighted")
        pre_moe_hidden_ly = hidden_states
        hidden_states, aux_loss, f_k, scores = compute_lyapunov_aux_loss(
            moe=moe,
            hidden_states=hidden_states,
            lyapunov_queue=lyapunov_queue,
            constraint_type=constraint_type,
            beta=beta,
            kernel_backend=kernel_backend,
            training=training,
            tau=tau,
            queue_type=queue_type,
            top_k_type=top_k_type,
            isolated_router_grad=isolated_router_grad,
        )
        layer_metrics["lyapunov_aux_loss"] = aux_loss.detach().item()
        layer_metrics["_f_k"] = f_k.detach()
        layer_metrics["_scores"] = scores.detach()
        _maybe_compute_expert_orth_addon(
            config, moe, pre_moe_hidden_ly, layer_metrics,
            aux_loss_type, training,
        )
        return hidden_states, aux_loss, layer_metrics

    # --- Loss-free with bias path --------------------------------------------
    if aux_loss_type in ("loss_free", "loss_free_exploration") and training:
        expert_bias = getattr(moe, '_block_expert_bias', None)
        if expert_bias is not None and _SONICMOE_FUNCTIONAL_AVAILABLE:
            pre_moe_hidden_lf = hidden_states
            # The logit-bias + sigmoid forward (Marin grug QB recipe) is
            # selected by ``loss_free_type`` values that put the bias on the
            # raw logit scale and use sigmoid combine weights:
            #   * ``quantile_logit``                -- QB on logits
            #   * ``lyapunov_rms_norm_logit``       -- Lyapunov logit-bias variants
            #   * ``lyapunov_post_rms_norm_logit``
            #   * ``smebu_logit``
            #   * ``lyapunov_post_tanh_logit``
            # The Lyapunov logit-bias variants additionally need the per-expert
            # Sigmoid Variance SV_k = mean_i sigma(z_ik + b_k)(1 - sigma(z_ik + b_k))
            # (the derivative of the sigmoid surrogate g_bar at the current bias),
            # used to scale the bias step. SV is reduced globally across DP
            # ranks so all replicas apply identical bias updates. Any other
            # ``loss_free_type`` uses DeepSeek-V3's softmax-additive bias.
            loss_free_type = getattr(config, "loss_free_type", "rms_norm")
            _LOGIT_BIAS_FORWARD_TYPES = (
                "quantile_logit",
                "lyapunov_rms_norm_logit",
                "lyapunov_post_rms_norm_logit",
                "smebu_logit",
                "lyapunov_post_tanh_logit",
            )
            _SV_USING_TYPES = (
                "lyapunov_rms_norm_logit",
                "lyapunov_post_rms_norm_logit",
                "smebu_logit",
                "lyapunov_post_tanh_logit",
            )
            if loss_free_type in _LOGIT_BIAS_FORWARD_TYPES:
                hidden_states, f_k, logits, scores = forward_moe_with_logit_bias_sigmoid(
                    moe, hidden_states, expert_bias, kernel_backend, training,
                )
                layer_metrics["_f_k"] = f_k
                # Both keys are exposed: ``_logits`` is what the QB solver
                # consumes (because that is where the bias lives in this
                # recipe), ``_scores`` is the diagnostic softmax used by
                # RV / disagreement-probe / etc.
                layer_metrics["_logits"] = logits
                layer_metrics["_scores"] = scores
                # BSR is defined as std(bias) / mean_i[std_e(x_i)] where x
                # is "whatever the bias is added to". For this recipe that
                # is logits, not softmax probs.
                with torch.no_grad():
                    _b = expert_bias.float()
                    _l = logits.float()
                    _score_std = _l.std(dim=-1).mean()
                    if _b.numel() > 1:
                        _bias_std = _b.std()
                    else:
                        _bias_std = torch.zeros((), device=_b.device, dtype=_b.dtype)
                    layer_metrics["_bsr"] = (_bias_std / (_score_std + 1e-8)).detach()
                # Per-expert Sigmoid Variance, globally reduced. Only computed
                # when the bias-update path actually consumes it (the four
                # Lyapunov logit-bias variants). ``logits`` returned by the
                # forward is the UN-biased fp32 router logits; we add the
                # current ``expert_bias`` here to get the same biased logits
                # the forward applied for top-k selection, then take the
                # derivative of sigmoid at those biased logits.
                if loss_free_type in _SV_USING_TYPES:
                    with torch.no_grad():
                        biased_logits = logits + expert_bias.unsqueeze(0).to(logits.dtype)
                        p = torch.sigmoid(biased_logits)
                        sv_sum_local = (p * (1.0 - p)).sum(dim=0).to(torch.float32)
                        T_local = torch.tensor(
                            [float(logits.size(0))],
                            device=logits.device,
                            dtype=torch.float32,
                        )
                        _all_reduce_sum_(sv_sum_local)
                        _all_reduce_sum_(T_local)
                        sv_global = sv_sum_local / T_local.clamp_min(1.0)
                    layer_metrics["_sv_global"] = sv_global
            else:
                hidden_states, f_k, scores = forward_moe_with_bias(
                    moe, hidden_states, expert_bias, kernel_backend, training,
                )
                layer_metrics["_f_k"] = f_k
                layer_metrics["_scores"] = scores
                # Bias-to-Score Ratio: bias is added to softmax scores, so compare
                # std(bias) to the mean-over-tokens std of softmax probs.
                # Override-rate: how often that bias flips the top-k decision vs
                # the un-biased softmax choice (mirrors the geo-router diagnostic).
                with torch.no_grad():
                    layer_metrics["_bsr"] = compute_bsr(scores, expert_bias).detach()
                    layer_metrics["_override_rate"] = compute_override_rate(
                        scores, expert_bias, moe.top_k
                    ).detach()
            _maybe_compute_expert_orth_addon(
                config, moe, pre_moe_hidden_lf, layer_metrics,
                aux_loss_type, training,
            )
            return hidden_states, None, layer_metrics

    # --- Standard switch / loss-free path ----------------------------------
    pre_moe_hidden = hidden_states
    hidden_states, aux_loss = moe(
        hidden_states,
        kernel_backend_moe=kernel_backend,
        is_inference_mode=not training,
    )

    # Isolated-router-grad: discard the aux_loss produced inside MoE.forward
    # (it is tied to the main forward graph, so its backward would propagate
    # to the layer's input and beyond). Recompute switch loss from a detached
    # subgraph instead, so the only learnable leaf is moe.router.weight.
    # Applies only to the "switch" branch -- the "loss_free*" branches below
    # discard aux_loss explicitly anyway.
    if (
        isolated_router_grad
        and training
        and aux_loss is not None
        and aux_loss_type == "switch"
    ):
        _flat_aux = pre_moe_hidden.detach().view(-1, moe.hidden_size)
        _router_bias = getattr(moe.router, "bias", None)
        _logits_aux = F.linear(_flat_aux, moe.router.weight, _router_bias)
        _probs_aux = F.softmax(_logits_aux, dim=-1, dtype=torch.float32)
        # Discrete expert counts: same value as the one the fused kernel would
        # produce internally (these are non-differentiable counts of top-k
        # indices). Computing them from the detached logits is correct because
        # top-k indices do not depend on whether logits carry grad.
        with torch.no_grad():
            _topk_idx_aux = _logits_aux.topk(moe.top_k, dim=-1).indices
            _expert_frequency_aux = torch.zeros(
                moe.num_experts, device=_logits_aux.device, dtype=torch.int32,
            )
            _expert_frequency_aux.scatter_add_(
                0,
                _topk_idx_aux.reshape(-1).long(),
                torch.ones(
                    _topk_idx_aux.numel(),
                    device=_logits_aux.device,
                    dtype=torch.int32,
                ),
            )
        aux_loss = moe._compute_switch_loss(
            logits=_logits_aux,
            probs=_probs_aux,
            expert_frequency=_expert_frequency_aux,
        )

    # For loss-free without custom routing (inference or no bias yet)
    if aux_loss_type in ("loss_free", "loss_free_exploration"):
        with torch.no_grad():
            _flat = pre_moe_hidden.view(-1, moe.hidden_size)
            _logits = _router_logits(moe, _flat)
            _probs = F.softmax(_logits, dim=-1, dtype=torch.float32)
            _topk_idx = _logits.topk(moe.top_k, dim=-1).indices
            # Global f_k for bias update consistency across DP ranks
            layer_metrics["_f_k"] = _global_f_k_from_local_indices(
                _topk_idx.reshape(-1), moe.num_experts, moe.top_k,
            )
            layer_metrics["_scores"] = _probs
            # Expose logits too so the ``quantile_logit`` accumulator has
            # something to stash in this fallback (inference or no
            # sonicmoe). Harmless for other loss-free rules.
            layer_metrics["_logits"] = _logits.to(torch.float32)
        _maybe_compute_expert_orth_addon(
            config, moe, pre_moe_hidden, layer_metrics,
            aux_loss_type, training,
        )
        return hidden_states, None, layer_metrics
    elif training:
        # For switch path, compute f_k for EMA load tracking (rank-local: used
        # only for monitoring metrics, not bias updates).
        with torch.no_grad():
            _flat = pre_moe_hidden.view(-1, moe.hidden_size)
            _logits = F.linear(_flat, moe.router.weight)
            _topk_idx = _logits.topk(moe.top_k, dim=-1).indices
            _freq = torch.zeros(moe.num_experts, device=_logits.device, dtype=torch.float32)
            _freq.scatter_add_(0, _topk_idx.reshape(-1), torch.ones(_topk_idx.numel(), device=_logits.device))
            layer_metrics["_f_k"] = _freq / _flat.shape[0]
            layer_metrics["_logits"] = _logits

    _maybe_compute_expert_orth_addon(
        config, moe, pre_moe_hidden, layer_metrics,
        aux_loss_type, training,
    )

    return hidden_states, aux_loss, layer_metrics


# ---------------------------------------------------------------------------
# CausalLM-level loss combiner
# ---------------------------------------------------------------------------

def combine_aux_loss(
    loss: torch.Tensor,
    aux_loss: torch.Tensor | None,
    config: Any,
    model_layers: nn.ModuleList | list,
    training: bool,
    training_iteration: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Combine the main CE loss with auxiliary MoE losses.

    Behaviour depends on ``config.aux_loss_type``:
      - ``"expert_div"``              : add aux_loss directly (coef already baked in)
      - ``"loss_free"`` / ``"loss_free_exploration"`` : aux_loss is for logging only
      - all others (switch, lyapunov_lb/var/ce): multiply by ``aux_loss_coef`` (with optional decay)

    On every training step with MoE layers, mean SimBal (router orthogonality) is
    computed and returned as ``orth_loss`` for ``router_health/router_orth_loss``
    monitoring. If ``orth_loss_coef > 0``, that same term is also added to ``loss``
    and ``lm_loss`` (auxiliary regularizer); if the coefficient is zero, SimBal is
    evaluated under ``torch.no_grad()`` so it does not affect the autograd graph.
    SimBal depends on ``router.weight`` only (no hidden-state dependence), so when it
    is part of the objective its gradient lands on router weights regardless of
    ``aux_loss_isolated_router_grad``.

    Returns ``(loss, orth_loss, lm_loss)`` where:
      - ``loss`` is the fully combined objective (LM CE + aux + optional orth term),
        used by the standard (coupled) optimizer path.
      - ``orth_loss`` may be ``None`` when not ``training`` or when there are no MoE layers.
      - ``lm_loss`` is the combined objective **without** the ``aux_loss_coef * aux_loss`` term
        (and includes the orth term when ``orth_loss_coef > 0``). It is what the LM-side
        optimizer should backpropagate when ``--optimizer.decouple_aux`` is enabled.
        For purely additive aux (switch / lyapunov_*), ``lm_loss`` equals
        ``loss - aux_loss_coef * aux_loss``. For logging-only or baked-in aux
        (``loss_free`` / ``loss_free_exploration`` / ``expert_div``), ``lm_loss == loss``.
    """
    orth_loss = None
    aux_loss_type = getattr(config, "aux_loss_type", "switch")
    last_layer_type = getattr(config, "last_layer_aux_loss_type", None)

    # lm_loss starts as the raw CE; we'll add orth (LM-side regularizer) below.
    lm_loss = loss

    if aux_loss is not None and training:
        if aux_loss_type == "expert_div":
            loss = loss + aux_loss
            # expert_div bakes the coef into aux_loss itself; the decoupled path treats
            # the entire aux contribution as belonging to the aux optimizer, so lm_loss
            # remains the raw CE here.
        elif aux_loss_type in ("loss_free", "loss_free_exploration") and not last_layer_type:
            pass  # aux_loss is for logging only -> lm_loss == loss
        else:
            aux_loss_coef = getattr(config, "aux_loss_coef", 0.01)
            aux_loss_decay = getattr(config, "aux_loss_decay", False)
            if aux_loss_decay and training_iteration is not None:
                aux_loss_coef = aux_loss_coef / math.sqrt(max(training_iteration, 1))
            loss = loss + aux_loss_coef * aux_loss

    # --- Expert-orth add-on aggregation ------------------------------------
    # When ``enable_expert_orth_loss=True`` and ``aux_loss_type != "expert_div"``,
    # each MoE layer stashes its already-coef'd term at
    # ``layer.latest_expert_orth_addon_term``. Sum across layers and add to
    # the objective. Treat it as aux-side (matches expert_div policy):
    # add to ``loss`` but NOT ``lm_loss``. Gradients of this term land only
    # on expert MLP weights, so under ``--optimizer.decouple_aux`` it belongs
    # naturally to the aux backward pass.
    enable_expert_orth = bool(getattr(config, "enable_expert_orth_loss", False))
    if training and enable_expert_orth and aux_loss_type != "expert_div":
        addon_total = None
        for layer in model_layers:
            term = getattr(layer, "latest_expert_orth_addon_term", None)
            if term is not None:
                addon_total = term if addon_total is None else addon_total + term
        if addon_total is not None:
            loss = loss + addon_total

    orth_loss_coef = getattr(config, "orth_loss_coef", 0.0)
    if training:
        cm = torch.no_grad() if orth_loss_coef <= 0 else nullcontext()
        with cm:
            total_orth = torch.tensor(0.0, device=loss.device)
            num_moe = 0
            for layer in model_layers:
                # Skip geometric-power-router layers: their self.moe.router is
                # frozen and unused (routing is done by cosine centroids, not a
                # gradient-trained weight), so SimBal orthogonality is meaningless
                # there. ``orth_loss`` stays None if every MoE layer is geometric.
                if hasattr(layer, "moe") and not getattr(layer, "use_geometric_router", False):
                    total_orth = total_orth + compute_simbal_loss(layer.moe.router.weight)
                    num_moe += 1
            if num_moe > 0:
                orth_loss = total_orth / num_moe
        if orth_loss is not None and orth_loss_coef > 0:
            loss = loss + orth_loss_coef * orth_loss
            lm_loss = lm_loss + orth_loss_coef * orth_loss

    return loss, orth_loss, lm_loss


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        bsr = compute_bsr(learned_scores, learned_bias).detach()
        override_rate = compute_override_rate(learned_scores, learned_bias, top_k).detach()
    return (
        output,
        f_k,
        learned_scores.detach(),
        route["raw_hidden"],
        learned_topk_indices.detach(),
        bsr,
        override_rate,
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
def apply_hybrid_v3_router_update(
    old_weight: torch.Tensor,
    optimized_weight: torch.Tensor,
    old_target: torch.Tensor,
    next_target: torch.Tensor,
    lambda_: float,
    rule: str,
    *,
    geometry_delta: bool = True,
) -> torch.Tensor:
    """Apply the I008 Direct movement or Anchor endpoint update."""
    if not (
        old_weight.shape
        == optimized_weight.shape
        == old_target.shape
        == next_target.shape
    ):
        raise ValueError("router weights and centroid targets must have the same shape")
    lam = float(lambda_)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lambda_ must be in [0, 1], got {lambda_!r}")
    old_w_f = old_weight.to(torch.float32)
    optimized_w_f = optimized_weight.to(torch.float32)
    old_target_f = old_target.to(torch.float32)
    next_target_f = next_target.to(torch.float32)
    if rule == "direct":
        updated = old_w_f + (1.0 - lam) * (optimized_w_f - old_w_f)
        if geometry_delta:
            updated = updated + lam * (next_target_f - old_target_f)
    elif rule == "anchor":
        updated = (1.0 - lam) * optimized_w_f + lam * next_target_f
    else:
        raise ValueError(f"rule must be 'direct' or 'anchor', got {rule!r}")
    return updated.to(optimized_weight.dtype)
