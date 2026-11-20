from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

FORMAL_V1_METHODS = ("aux", "lf", "online-kmeans", "direct", "anchor")
FORMAL_V1_APPLICABLE = "applicable"
FORMAL_V1_NOT_APPLICABLE = "not_applicable"
FORMAL_V1_RECORD_GAP = "record_gap"
_FORMAL_V1_ALLOWED_STATES = {
    FORMAL_V1_APPLICABLE,
    FORMAL_V1_NOT_APPLICABLE,
    FORMAL_V1_RECORD_GAP,
}


def _all_methods(state: str) -> dict[str, str]:
    return {method: state for method in FORMAL_V1_METHODS}


def _metric_contract_entry(
    *,
    template: str,
    owner: str,
    population: str,
    formula: str,
    unit: str,
    aggregation: str,
    update_time: str,
    lifecycle: str,
    direction: str,
    applicability: dict[str, str],
    producer_state: str = "producer_reachable",
    successor_templates: tuple[str, ...] = (),
    score_convention: dict[str, str] | str | None = None,
) -> dict[str, Any]:
    if set(applicability) != set(FORMAL_V1_METHODS):
        raise ValueError(f"metric {template!r} must cover every formal-v1 method")
    bad_states = set(applicability.values()) - _FORMAL_V1_ALLOWED_STATES
    if bad_states:
        raise ValueError(f"metric {template!r} has invalid applicability states: {sorted(bad_states)}")
    if all(state == FORMAL_V1_NOT_APPLICABLE for state in applicability.values()):
        raise ValueError(f"metric {template!r} is not applicable to any formal-v1 method")
    return {
        "template": template,
        "owner": owner,
        "population": population,
        "formula": formula,
        "unit": unit,
        "aggregation": aggregation,
        "update_time": update_time,
        "lifecycle": lifecycle,
        "direction": direction,
        "applicability": dict(applicability),
        "producer_state": producer_state,
        "successor_templates": tuple(successor_templates),
        "score_convention": score_convention,
    }


_FORMAL_V1_METRIC_CONTRACT: tuple[dict[str, Any], ...] = (
    _metric_contract_entry(
        template="loss/lm_loss",
        owner="flame.train_formal_v1",
        population="language-model training or validation tokens",
        formula="cross-entropy loss over non-ignored target tokens",
        unit="nats",
        aggregation="token-weighted mean",
        update_time="train log step or validation pass",
        lifecycle="stateless log value",
        direction="lower_is_better",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
    _metric_contract_entry(
        template="loss/aux_coef",
        owner="flame.train_formal_v1",
        population="resolved method configuration",
        formula="configured auxiliary-loss coefficient",
        unit="coefficient",
        aggregation="resolved scalar",
        update_time="run initialization",
        lifecycle="config constant",
        direction="metadata",
        applicability={
            "aux": FORMAL_V1_APPLICABLE,
            "lf": FORMAL_V1_NOT_APPLICABLE,
            "online-kmeans": FORMAL_V1_NOT_APPLICABLE,
            "direct": FORMAL_V1_NOT_APPLICABLE,
            "anchor": FORMAL_V1_NOT_APPLICABLE,
        },
    ),
    _metric_contract_entry(
        template="maxvio_micro_batch_mean",
        owner="custom_models.moe_transformer.modeling_moe_transformer_formal_v1",
        population="training micro-batches in the current log window",
        formula="mean over micro-batches of (max_e c_e - mean(c)) / mean(c)",
        unit="ratio",
        aggregation="mean across micro-batches, then layer summary",
        update_time="train forward and log aggregation",
        lifecycle="per-log-window value",
        direction="lower_is_better",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
    _metric_contract_entry(
        template="maxvio_optimizer_batch_merged",
        owner="flame.train_formal_v1._aggregate_custom_metrics",
        population="all training micro-batches in the completed optimizer step",
        formula="(max_e merged_count_e - mean(merged_count)) / mean(merged_count)",
        unit="ratio",
        aggregation="merge optimizer-step expert counts, compute once, then layer summary",
        update_time="optimizer-step log aggregation",
        lifecycle="per-optimizer-step value",
        direction="lower_is_better",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
    _metric_contract_entry(
        template="maxvio_train_history_cumulative",
        owner="custom_models.moe_transformer.modeling_moe_transformer_formal_v1",
        population="cumulative training tokens since run start or checkpoint restore",
        formula="(max_e cumulative_count_e - mean(cumulative_count)) / mean(cumulative_count)",
        unit="ratio",
        aggregation="latest cumulative value at optimizer-step log time, then layer summary",
        update_time="after each train forward updates cumulative counts",
        lifecycle="checkpoint-restored cumulative state",
        direction="lower_is_better",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
    _metric_contract_entry(
        template="maxvio_validation_global",
        owner="flame.train_formal_v1.run_validation",
        population="fixed validation population at validation time",
        formula="(max_e validation_count_e - mean(validation_count)) / mean(validation_count)",
        unit="ratio",
        aggregation="pooled validation counts, compute once, then layer summary",
        update_time="post-training validation pass",
        lifecycle="validation-pass value; does not alter training accumulators",
        direction="lower_is_better",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
    _metric_contract_entry(
        template="router_health/bsr",
        owner="custom_components.*formal_v1_moe_load_balance",
        population="same token population and base-score scale as the active bias path",
        formula="std_e(bias_e) / mean_i std_e(base_score_i,e)",
        unit="ratio",
        aggregation="mean across applicable layers",
        update_time="train forward when a bias path produces base scores",
        lifecycle="stateless per-forward diagnostic",
        direction="scale_diagnostic",
        applicability={
            "aux": FORMAL_V1_NOT_APPLICABLE,
            "lf": FORMAL_V1_APPLICABLE,
            "online-kmeans": FORMAL_V1_RECORD_GAP,
            "direct": FORMAL_V1_APPLICABLE,
            "anchor": FORMAL_V1_APPLICABLE,
        },
        producer_state=(
            "lf_bsr_producer_reachable;"
            "direct_anchor_bsr_producer_reachable;"
            "online_kmeans_geometric_bsr_record_gap"
        ),
        score_convention={
            "lf:formal_v1_bias_rule=sigmoid_aligned": "sigmoid_probability",
            "lf:formal_v1_bias_rule=softmax_bias": "softmax_probability",
            "direct:formal_v1_bias_rule=sigmoid_aligned": "sigmoid_probability",
            "anchor:formal_v1_bias_rule=sigmoid_aligned": "sigmoid_probability",
            "direct:formal_v1_bias_rule=softmax_bias": "softmax_probability",
            "anchor:formal_v1_bias_rule=softmax_bias": "softmax_probability",
            "online-kmeans": "record_gap_geometric_affinity",
        },
    ),
    _metric_contract_entry(
        template="router_health/override_rate",
        owner="custom_components.*formal_v1_moe_load_balance",
        population="live training tokens routed by the active bias path",
        formula="mean_i |topk(base_score_i) \\ topk(base_score_i + bias)| / top_k",
        unit="fraction",
        aggregation="mean across applicable layers",
        update_time="train forward",
        lifecycle="stateless per-forward diagnostic",
        direction="interpret_with_loss_and_load",
        applicability={
            "aux": FORMAL_V1_NOT_APPLICABLE,
            "lf": FORMAL_V1_APPLICABLE,
            "online-kmeans": FORMAL_V1_APPLICABLE,
            "direct": FORMAL_V1_APPLICABLE,
            "anchor": FORMAL_V1_APPLICABLE,
        },
        producer_state=(
            "lf_override_producer_reachable;"
            "geometric_override_producer_reachable;"
            "direct_anchor_override_producer_reachable"
        ),
    ),
    _metric_contract_entry(
        template="router_health/val_override_rate",
        owner="flame.train_formal_v1._run_router_health_probe",
        population="fixed validation-anchor tokens routed by the active bias path",
        formula="mean_i |topk(base_score_i) \\ topk(base_score_i + bias)| / top_k",
        unit="fraction",
        aggregation="mean across applicable layers",
        update_time="fixed-anchor probe at log cadence",
        lifecycle="stateless probe value",
        direction="interpret_with_live_override",
        applicability={
            "aux": FORMAL_V1_NOT_APPLICABLE,
            "lf": FORMAL_V1_APPLICABLE,
            "online-kmeans": FORMAL_V1_APPLICABLE,
            "direct": FORMAL_V1_APPLICABLE,
            "anchor": FORMAL_V1_APPLICABLE,
        },
        producer_state=(
            "lf_and_geometric_validation_override_producers_reachable;"
            "direct_anchor_validation_override_producer_reachable"
        ),
    ),
    _metric_contract_entry(
        template="functional_router_weight_similarity/mean",
        owner="custom_metrics_formal_v1.compute_router_cosine_similarity",
        population="learned-router weight rows on functional learned-router layers",
        formula="mean pairwise cosine similarity of learned per-expert router weight rows",
        unit="cosine",
        aggregation="mean/min/max across emitting functional layers",
        update_time="router diagnostics probe",
        lifecycle="stateless diagnostic",
        direction="collapse_diagnostic",
        applicability={
            "aux": FORMAL_V1_APPLICABLE,
            "lf": FORMAL_V1_APPLICABLE,
            "online-kmeans": FORMAL_V1_NOT_APPLICABLE,
            "direct": FORMAL_V1_APPLICABLE,
            "anchor": FORMAL_V1_APPLICABLE,
        },
        producer_state="functional_learned_router_producer_reachable",
    ),
    _metric_contract_entry(
        template="geometric_router_direction_similarity/mean",
        owner="custom_metrics_formal_v1.compute_centroid_cosine_similarity",
        population="geometric-router centroid or projected direction rows on geometric-router layers",
        formula="mean pairwise cosine similarity of per-expert geometric routing directions",
        unit="cosine",
        aggregation="mean/min/max across emitting geometric-router layers",
        update_time="router diagnostics probe",
        lifecycle="stateless diagnostic",
        direction="collapse_diagnostic",
        applicability={
            "aux": FORMAL_V1_NOT_APPLICABLE,
            "lf": FORMAL_V1_NOT_APPLICABLE,
            "online-kmeans": FORMAL_V1_APPLICABLE,
            "direct": FORMAL_V1_NOT_APPLICABLE,
            "anchor": FORMAL_V1_NOT_APPLICABLE,
        },
        producer_state="geometric_router_producer_reachable_for_online_kmeans",
    ),
    _metric_contract_entry(
        template="centroidal/override_rate/mean",
        owner="custom_metrics_formal_v1.compute_centroidal_convergence_metrics",
        population="functional-router probe tokens rerouted by reconstructed centroid geometry",
        formula="mean_i |functional_topk_i \\ reconstructed_centroid_topk_i| / top_k",
        unit="fraction",
        aggregation="mean across functional layers",
        update_time="router diagnostics probe",
        lifecycle="stateless probe value",
        direction="lower_means_more_centroidal",
        applicability={
            "aux": FORMAL_V1_APPLICABLE,
            "lf": FORMAL_V1_APPLICABLE,
            "online-kmeans": FORMAL_V1_NOT_APPLICABLE,
            "direct": FORMAL_V1_APPLICABLE,
            "anchor": FORMAL_V1_APPLICABLE,
        },
    ),
    _metric_contract_entry(
        template="geo_router/load_cv",
        owner="custom_models.moe_transformer.geometric_power_router_formal_v1",
        population="geometric-router live expert assignment counts",
        formula="std(expert_load) / mean(expert_load)",
        unit="ratio",
        aggregation="mean/min/max across geometric layers",
        update_time="geometric-router train forward",
        lifecycle="stateless per-forward diagnostic",
        direction="lower_is_better",
        applicability={
            "aux": FORMAL_V1_NOT_APPLICABLE,
            "lf": FORMAL_V1_NOT_APPLICABLE,
            "online-kmeans": FORMAL_V1_APPLICABLE,
            "direct": FORMAL_V1_NOT_APPLICABLE,
            "anchor": FORMAL_V1_NOT_APPLICABLE,
        },
    ),
    _metric_contract_entry(
        template="expert_tokens/layer_*/expert_*",
        owner="custom_components.moe_load_balance_formal_v1.record_expert_token_metrics_from_layers",
        population="latest train-forward expert assignment counts by layer and expert",
        formula="count of selected slots per expert",
        unit="tokens_or_slots",
        aggregation="per-layer, per-expert value",
        update_time="train forward",
        lifecycle="latest-forward diagnostic",
        direction="distribution_diagnostic",
        applicability=_all_methods(FORMAL_V1_APPLICABLE),
    ),
)


_FORMAL_V1_METRIC_LEGACY_ALIASES: dict[str, dict[str, Any]] = {
    "maxvio_batch": {
        "legacy_population": "training micro-batch MaxVio values averaged under an ambiguous name",
        "successor_templates": (
            "maxvio_micro_batch_mean",
            "maxvio_optimizer_batch_merged",
        ),
        "producer_state": "retired_legacy_name_collision",
    },
    "maxvio_global": {
        "legacy_population": "training cumulative or validation cumulative MaxVio under one ambiguous name",
        "successor_templates": (
            "maxvio_train_history_cumulative",
            "maxvio_validation_global",
        ),
        "producer_state": "retired_legacy_name_collision",
    },
    "router_sim/mean": {
        "legacy_population": "learned-router rows or geometric-router directions under one ambiguous family",
        "successor_templates": (
            "functional_router_weight_similarity/mean",
            "geometric_router_direction_similarity/mean",
        ),
        "producer_state": "retired_legacy_name_collision",
    },
}


def formal_v1_metric_contract() -> tuple[dict[str, Any], ...]:
    """Return the current formal-v1 code-level metric union and applicability."""
    out = []
    for metric in _FORMAL_V1_METRIC_CONTRACT:
        copied = dict(metric)
        copied["applicability"] = dict(metric["applicability"])
        out.append(copied)
    return tuple(out)


def formal_v1_metric_legacy_aliases() -> dict[str, dict[str, Any]]:
    """Return retired ambiguous legacy fields and their formal-v1 successors."""
    return {
        key: dict(value)
        for key, value in _FORMAL_V1_METRIC_LEGACY_ALIASES.items()
    }


def formal_v1_metric_applicability_manifest(method: str) -> dict[str, dict[str, Any]]:
    """Return explicit applicable, N/A, and record-gap states for one method."""
    if method not in FORMAL_V1_METHODS:
        raise ValueError(f"Unknown formal-v1 method: {method!r}")
    manifest: dict[str, dict[str, Any]] = {}
    for metric in _FORMAL_V1_METRIC_CONTRACT:
        state = metric["applicability"][method]
        if state == FORMAL_V1_APPLICABLE:
            reason = f"producer state: {metric['producer_state']}"
            emit_value: str | None = "producer_value"
        elif state == FORMAL_V1_RECORD_GAP:
            reason = f"record gap: applicable by contract, but producer state is {metric['producer_state']}"
            emit_value = None
        else:
            reason = f"N/A: {method} does not own the measured object for this field"
            emit_value = None
        manifest[metric["template"]] = {
            "state": state,
            "reason": reason,
            "emit_value": emit_value,
        }
    return manifest


def formal_v1_maxvio_from_counts(counts: torch.Tensor | list[float] | tuple[float, ...]) -> float | None:
    """Compute ``(max_e c_e - mean(c)) / mean(c)`` for one expert-count vector."""
    c = torch.as_tensor(counts, dtype=torch.float32).detach()
    if c.numel() == 0:
        return None
    expected = c.mean()
    if expected <= 0:
        return None
    return float(((c.max() - expected) / expected).item())


def formal_v1_maxvio_micro_batch_mean(micro_batch_counts: Any) -> float | None:
    """Mean of per-micro-batch MaxVio values over one logging window."""
    values = [
        value
        for value in (formal_v1_maxvio_from_counts(counts) for counts in micro_batch_counts)
        if value is not None
    ]
    if not values:
        return None
    return float(sum(values) / len(values))


def formal_v1_maxvio_optimizer_batch_merged(micro_batch_counts: Any) -> float | None:
    """MaxVio after merging all micro-batch expert counts in one optimizer step."""
    rows = [torch.as_tensor(counts, dtype=torch.float32).detach() for counts in micro_batch_counts]
    if not rows:
        return None
    return formal_v1_maxvio_from_counts(torch.stack(rows, dim=0).sum(dim=0))


def formal_v1_maxvio_train_history_cumulative(cumulative_counts: torch.Tensor) -> float | None:
    """MaxVio over checkpoint-restored cumulative training expert counts."""
    return formal_v1_maxvio_from_counts(cumulative_counts)


def formal_v1_maxvio_validation_global(validation_counts: torch.Tensor) -> float | None:
    """MaxVio over the fixed validation population at validation time."""
    return formal_v1_maxvio_from_counts(validation_counts)


def formal_v1_true_override_rate(
    base_scores: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
) -> float:
    """Fraction of base-score Top-K slots replaced after adding persistent bias."""
    scores = base_scores.detach().float()
    bias = expert_bias.detach().float()
    if scores.dim() != 2:
        raise ValueError("base_scores must have shape [tokens, experts]")
    if bias.dim() != 1 or bias.numel() != scores.shape[-1]:
        raise ValueError("expert_bias must have shape [experts]")
    if top_k <= 0 or top_k > scores.shape[-1]:
        raise ValueError("top_k must be in [1, num_experts]")
    base_topk = scores.topk(top_k, dim=-1).indices
    biased_topk = (scores + bias.unsqueeze(0)).topk(top_k, dim=-1).indices
    base_members = torch.zeros_like(scores, dtype=torch.bool)
    biased_members = torch.zeros_like(scores, dtype=torch.bool)
    base_members.scatter_(1, base_topk, True)
    biased_members.scatter_(1, biased_topk, True)
    replaced = (base_members & ~biased_members).sum(dim=-1).float() / float(top_k)
    return float(replaced.mean().item())


def formal_v1_bias_spread_ratio(
    base_scores: torch.Tensor,
    expert_bias: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Bias spread divided by per-token base-score spread for one score convention."""
    scores = base_scores.detach().float()
    bias = expert_bias.detach().float()
    if scores.dim() != 2:
        raise ValueError("base_scores must have shape [tokens, experts]")
    if bias.dim() != 1 or bias.numel() != scores.shape[-1]:
        raise ValueError("expert_bias must have shape [experts]")
    score_std = scores.std(dim=-1).mean()
    bias_std = bias.std() if bias.numel() > 1 else torch.zeros((), device=bias.device)
    return float((bias_std / (score_std + eps)).item())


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

    raise ValueError(f"Unsupported MoE activation function for PES: {activation_function}")


def _select_token_indices(
    num_tokens: int,
    max_tokens: int | None,
    device: torch.device,
) -> torch.Tensor | None:
    if max_tokens is None or max_tokens <= 0 or max_tokens >= num_tokens:
        return None

    stride = num_tokens / max_tokens
    return torch.floor(torch.arange(max_tokens, device=device) * stride).to(torch.long)


def compute_router_spectral_norm(moe_layer: Any) -> float | None:
    """Return the spectral norm (largest singular value) of the router weight matrix."""
    router = getattr(moe_layer, "router", None)
    if router is None:
        return None
    W = router.weight.detach().float()
    return torch.linalg.matrix_norm(W, ord=2).item()


def compute_router_svd_metrics(
    moe_layer: Any,
    prev_W: torch.Tensor | None = None,
) -> dict[str, Any] | None:
    """Run a single SVD on the router weight and derive several diagnostics.

    Returns a dict with:
      - ``spectral_norm``: largest singular value ``sigma_1``.
      - ``condition_number``: ``sigma_1 / sigma_min`` (inf if min is 0).
      - ``top2_gap``: ``(sigma_1 - sigma_2) / sigma_1`` (omitted if fewer
        than 2 singular values).
      - When ``prev_W`` is provided (single-step update ``delta_W = W - prev_W``):
          - ``E``: (r, r) tensor of energy fractions in W's singular basis,
            ``E[i, j] = (u_i^T delta_W v_j)^2 / ||delta_W||_F^2``. Returned on
            CPU as fp32 for downstream visualization.
          - ``spec``: ``E.diagonal().sum()`` -- energy along existing sigma_i.
          - ``internal_rot``: ``E.sum() - E.diagonal().sum()`` -- energy
            rotating within ``span(U) x span(V)`` (off-diagonal).
          - ``external_rot``: ``1 - E.sum()`` -- energy orthogonal to col(U)
            (rotating col(W) outside its current span). Zero iff W is square
            and full-rank.
        Reference baselines for a Haar-random update on a (1024, 32) router:
        ``spec ~= 1/1024``, ``internal_rot ~= 31/1024``, ``external_rot ~=
        992/1024``. Fully aligned update: ``spec = 1, int_rot = 0, ext_rot = 0``.
    """
    router = getattr(moe_layer, "router", None)
    if router is None:
        return None
    W = router.weight.detach().float()
    if W.dim() != 2 or W.numel() == 0:
        return None

    # Validation only consumes the singular-value diagnostics when ``prev_W``
    # is absent.  Data-parallel ranks have the same unsharded router at this
    # point in the forward, so one full decomposition and a scalar-vector
    # broadcast preserves those diagnostics while avoiding concurrent cuSOLVER
    # handle creation on every visible GPU.
    validation_metrics_mode = os.environ.get("FORMAL_V3_CHECKPOINT_METRICS_MODE") == "enabled"
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if prev_W is None and validation_metrics_mode and distributed:
        if torch.distributed.get_rank() == 0:
            _, S, _ = torch.linalg.svd(W, full_matrices=False)
        else:
            S = torch.empty(min(W.shape), device=W.device, dtype=W.dtype)
        torch.distributed.broadcast(S, src=0)
        U = Vh = None
    else:
        # The update decomposition needs the singular vectors, so its existing
        # full-SVD behavior remains unchanged.
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    if S.numel() == 0:
        return None

    sigma_1 = float(S[0].item())
    sigma_min = float(S[-1].item())
    if sigma_min > 0.0:
        condition_number = sigma_1 / sigma_min
    else:
        condition_number = float("inf")

    out: dict[str, Any] = {
        "spectral_norm": sigma_1,
        "condition_number": condition_number,
    }
    if S.numel() >= 2 and sigma_1 > 0.0:
        sigma_2 = float(S[1].item())
        out["top2_gap"] = (sigma_1 - sigma_2) / sigma_1

    if prev_W is not None and prev_W.shape == W.shape:
        delta_W = W - prev_W.to(device=W.device, dtype=W.dtype)
        total = delta_W.square().sum().clamp_min(1e-30)
        A = U.T @ delta_W @ Vh.T  # (r, r)
        E = (A.square() / total).detach().cpu()
        spec = float(E.diagonal().sum().item())
        in_plane = float(E.sum().item())
        out["E"] = E
        out["spec"] = spec
        out["internal_rot"] = in_plane - spec
        # ``external_rot`` measures energy outside span(U) x span(V); guard
        # against tiny negative values from fp32 roundoff.
        out["external_rot"] = max(0.0, 1.0 - in_plane)

    return out


def compute_attention_qk_spectral_norms(
    attn: Any,
) -> tuple[float | None, float | None]:
    """Return (query, key) projection spectral norms for an attention block."""
    q_sn: float | None = None
    k_sn: float | None = None
    q_proj = getattr(attn, "q_proj", None)
    if q_proj is not None and hasattr(q_proj, "weight"):
        Wq = q_proj.weight.detach().float()
        q_sn = torch.linalg.matrix_norm(Wq, ord=2).item()
    k_proj = getattr(attn, "k_proj", None)
    if k_proj is not None and hasattr(k_proj, "weight"):
        Wk = k_proj.weight.detach().float()
        k_sn = torch.linalg.matrix_norm(Wk, ord=2).item()
    return q_sn, k_sn


def compute_pairwise_row_cosine_similarity(
    W: "torch.Tensor | None",
    eps: float = 1e-12,
) -> float | None:
    """Mean pairwise cosine similarity between the rows of ``W``.

    Given ``W ∈ R^{n×d}`` whose i-th row is the per-expert direction ``w_i``,
    returns the average of ``cos_sim(w_i, w_j)`` over all unordered pairs
    ``i < j``. Higher values mean the per-expert directions are more collinear
    (less diverse). Returns ``None`` when ``W`` is missing or has < 2 rows.
    """
    if W is None:
        return None
    W = W.detach().float()
    if W.dim() != 2 or W.shape[0] < 2:
        return None
    n = W.shape[0]
    W_normed = F.normalize(W, p=2, dim=-1, eps=eps)
    cos_matrix = W_normed @ W_normed.transpose(0, 1)
    # Sum of strict upper triangle = (total_sum - diagonal_sum) / 2
    offdiag_sum = (cos_matrix.sum() - torch.diagonal(cos_matrix).sum()) * 0.5
    num_pairs = n * (n - 1) // 2
    return float((offdiag_sum / num_pairs).item())


def compute_router_cosine_similarity(
    moe_layer: Any,
    eps: float = 1e-12,
) -> float | None:
    """Mean pairwise cosine similarity between router weight rows (per-expert vectors).

    Reads the gradient-trained router weight matrix ``moe_layer.router.weight``;
    see :func:`compute_pairwise_row_cosine_similarity`.
    """
    router = getattr(moe_layer, "router", None)
    if router is None:
        return None
    return compute_pairwise_row_cosine_similarity(router.weight, eps=eps)


def _weighted_pairwise_row_cosine_similarity(
    mu: "torch.Tensor",
    w: "torch.Tensor",
    eps: float = 1e-12,
) -> float | None:
    """Mean pairwise cosine between centroid rows in the geometric-mean metric.

    For the per-feature-weighted route space each expert ``j`` scores tokens in
    its OWN diagonal metric ``D_j = diag(w_{.j})``, so there is no single space in
    which to compare two experts. We measure each pair ``(i, j)`` in the
    geometric-mean metric ``g_ij = sqrt(w_i ⊙ w_j)`` (the symmetric combination of
    the two experts' metrics — the same construction Bhattacharyya / Fisher–Rao
    use for diagonal-Gaussian pairs)::

        sim_ij = Σ_q g_ij_q mu_iq mu_jq
                 / sqrt(Σ_q g_ij_q mu_iq² · Σ_q g_ij_q mu_jq²).

    Symmetric, and reduces EXACTLY to plain row cosine when ``w ≡ 1`` (``D = I``,
    the ``s_hat`` init), matching the bare ``"hidden"`` route space until the
    dispersion EMA fills. Returns the mean over unordered pairs ``i < j`` (``None``
    when fewer than 2 rows).
    """
    if mu is None or w is None:
        return None
    mu = mu.detach().float()
    w = w.detach().float()
    if mu.dim() != 2 or mu.shape != w.shape or mu.shape[0] < 2:
        return None
    n = mu.shape[0]
    sw = w.clamp_min(0.0).sqrt()                       # (E, d) = √w
    a = sw * mu                                        # (E, d) = √w ⊙ mu
    num = a @ a.t()                                    # num_ij = Σ_q (√w_iq mu_iq)(√w_jq mu_jq)
    msq = (mu * mu) * sw                               # (E, d) = mu² ⊙ √w
    norm_i = msq @ sw.t()                              # M_ij = ||√g_ij ⊙ mu_i||²
    norm_j = norm_i.t()                                # M_ji = ||√g_ij ⊙ mu_j||²
    denom = (norm_i * norm_j).clamp_min(eps * eps).sqrt()
    cos_matrix = num / denom
    offdiag_sum = (cos_matrix.sum() - torch.diagonal(cos_matrix).sum()) * 0.5
    num_pairs = n * (n - 1) // 2
    return float((offdiag_sum / num_pairs).item())


def compute_centroid_cosine_similarity(
    geo_router: Any,
    eps: float = 1e-12,
) -> float | None:
    """Geometric-router direction similarity for the geometric power-router.

    The geometric router has no trained ``router.weight``; its per-expert routing
    directions are the unit-norm ``centroids`` buffer (``R^{n×d}``). This returns
    the mean pairwise cosine similarity between the directions the router routes
    by. The directions depend on ``route_space``:

      * ``"hidden"`` / ``"meancenter"``: routing is on the centroids directly
        (``mu = centroids``), so this is the bare pairwise cosine of the buffer.
      * ``"projection"``: routing is on ``mu = normalize(W xbar)`` in ``R^r``, NOT
        on the raw centroids ``xbar``. We push the centroids through the CURRENT
        projection ``W`` and measure the cosine of the PROJECTED directions, so the
        metric reflects the geometry the cosine affinity is actually measured in
        (and stays comparable as ``W`` moves).
      * ``"feature_weighted"``: routing uses each expert's diagonal metric
        ``D_j``; we measure each pair in the geometric-mean metric (see
        :func:`_weighted_pairwise_row_cosine_similarity`).
      * ``"attn_proj"``: routing is on ``mu = normalize(P xbar)`` with ``P`` a
        FROZEN attention projection held by the block (not the router), so it is
        not available here. We fall back to the bare pairwise cosine of the raw
        ``xbar`` centroids — i.e. this reports the centroid-IDENTITY geometry
        (comparable to the ``"hidden"`` geo runs), NOT the projected routing
        directions. (The projected geometry would need ``P`` threaded in.)
    """
    if geo_router is None:
        return None
    centroids = getattr(geo_router, "centroids", None)
    if centroids is None:
        return None
    centroids = centroids.detach().float()
    if centroids.dim() != 2 or centroids.shape[0] < 2:
        return None

    # Projection route space: experts route by mu = normalize(W xbar) in R^r, not
    # by the raw R^{hidden} centroids. Re-project through the live W so the metric
    # measures the directions used for routing. proj is None outside the
    # "projection" route space.
    proj = getattr(geo_router, "proj", None)
    if proj is not None and hasattr(proj, "weight"):
        proj_in = int(proj.weight.shape[1])
        if centroids.shape[1] != proj_in:
            return compute_pairwise_row_cosine_similarity(centroids, eps=eps)
        with torch.no_grad():
            mu = proj(centroids.to(proj.weight.dtype)).float()  # (E, r) = W xbar
        return compute_pairwise_row_cosine_similarity(mu, eps=eps)

    # Feature-weighted route space: score in each expert's diagonal metric D_j.
    # Compare experts in the geometric-mean metric so the similarity reflects the
    # whitened routing geometry rather than the bare cosine. _feature_weights()
    # returns w = 1 (D = I) until the dispersion EMA fills, so this matches the
    # "hidden" route space at init.
    if getattr(geo_router, "feature_weighted", False) and hasattr(
        geo_router, "_feature_weights"
    ):
        with torch.no_grad():
            w = geo_router._feature_weights()                   # (E, d), mean-1 per expert
        return _weighted_pairwise_row_cosine_similarity(centroids, w, eps=eps)

    # hidden / meancenter: the centroids ARE the routing directions.
    return compute_pairwise_row_cosine_similarity(centroids, eps=eps)


def compute_router_bias_stats(moe_layer: Any) -> dict[str, float] | None:
    """Return summary statistics of the loss-free expert bias vector."""
    expert_bias = getattr(moe_layer, "expert_bias", None)
    if expert_bias is None:
        gate = getattr(moe_layer, "gate", None)
        if gate is not None:
            expert_bias = getattr(gate, "expert_bias", None)
    if expert_bias is None or not isinstance(expert_bias, (torch.Tensor, torch.nn.Parameter)):
        return None
    bias = expert_bias.detach().float()
    return {
        "mean": bias.mean().item(),
        "std": bias.std().item() if bias.numel() > 1 else 0.0,
        "min": bias.min().item(),
        "max": bias.max().item(),
    }


def compute_exact_token_pes(
    moe_layer: Any,
    hidden_states: torch.Tensor,
    max_tokens: int | None = 64,
    eps: float = 1e-12,
) -> tuple[float, int] | None:
    """Compute exact token-level PES over all experts for a sampled token subset."""

    if hidden_states.numel() == 0:
        return None

    num_experts = int(getattr(moe_layer, "num_experts", 0))
    if num_experts < 2:
        return None

    flat_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    token_indices = _select_token_indices(
        num_tokens=flat_hidden_states.shape[0],
        max_tokens=max_tokens,
        device=flat_hidden_states.device,
    )
    if token_indices is not None:
        flat_hidden_states = flat_hidden_states.index_select(0, token_indices)

    sum_normalized_outputs = torch.zeros(
        (flat_hidden_states.shape[0], flat_hidden_states.shape[-1]),
        device=flat_hidden_states.device,
        dtype=torch.float32,
    )

    c_fc_weight = moe_layer.c_fc.weight
    c_fc_bias = moe_layer.c_fc.bias
    c_proj_weight = moe_layer.c_proj.weight
    c_proj_bias = moe_layer.c_proj.bias

    for expert_idx in range(num_experts):
        expert_hidden = F.linear(
            flat_hidden_states,
            c_fc_weight[expert_idx],
            None if c_fc_bias is None else c_fc_bias[expert_idx],
        )
        expert_hidden = _apply_moe_activation(
            expert_hidden,
            moe_layer.activation_function,
        )
        expert_output = F.linear(
            expert_hidden,
            c_proj_weight[expert_idx],
            None if c_proj_bias is None else c_proj_bias[expert_idx],
        )
        sum_normalized_outputs.add_(
            F.normalize(expert_output.float(), p=2, dim=-1, eps=eps)
        )

    pes_per_token = (
        sum_normalized_outputs.square().sum(dim=-1) - num_experts
    ) / (num_experts * (num_experts - 1))
    pes_per_token = pes_per_token.clamp(min=-1.0, max=1.0)

    return float(pes_per_token.mean().item()), int(flat_hidden_states.shape[0])


def compute_centroidal_convergence_metrics(
    moe_layer: Any,
    hidden_states: torch.Tensor,
    expert_bias: torch.Tensor | None = None,
    bias_on_logits: bool = False,
    qb_iters: int = 5,
    max_tokens: int | None = None,
    eps: float = 1e-12,
) -> dict[str, float] | None:
    """Centroidal Convergence diagnostics for a *functional* MoE router.

    Tests the Centroidal Convergence Hypothesis (``geometric_routing_blog.md``):
    over training each learned router row ``w_j`` should approach the centroid
    ``mu_j`` of the tokens expert ``j`` receives, so the functional routing
    pattern approaches a centroidal power diagram. Two metrics, both measured on
    the standard gradient-trained softmax router (NOT the geometric power-router):

      * ``alignment`` -- mean over populated experts of ``cos(w_j, mu_j)`` where
        ``w_j = router.weight[j]`` and ``mu_j`` is the unit-norm barycenter (vMF
        mean direction) of the routing-space token directions ``z_i/||z_i||``
        assigned to expert ``j`` under the functional top-k. The blog predicts
        this GROWS toward 1.
      * ``override_rate`` -- fraction of the functional pattern ``P^fun``'s top-k
        slots that FLIP when the SAME batch is re-routed geometrically. This is
        the blog's fixed-point operator ``T(P^fun)`` (Core result 3): re-route on
        ``<z_hat_i, mu_hat_j> + b_j`` where ``mu_hat_j`` are the cells'
        barycenters and ``b_j`` is a freshly Quantile-Balancing-solved capacity
        dual. The blog predicts this DECAYS to ~0; ``override_rate == 0`` iff
        ``P^fun`` is already a centroidal power diagram (the exact fixed-point
        test).

    The geometry mirrors :mod:`custom_models.moe_transformer.geometric_power_router`
    exactly (unit-sphere ``z``, vMF-mean centroids, cosine affinity, QB bias) so
    ``override_rate`` is directly comparable to the live geometric power-router's
    bias-flip override_rate (logged under ``router_health/override_rate``).

    The reconstructed ``P^fun`` uses the SAME score the model routes on: for the
    cosine functional router (``moe_layer._cosine_router``) that is the tempered
    cosine ``(ẑ · ŵ_j)/temp`` rather than the bare dot product, so the cells,
    barycenters, and override re-route stay consistent with actual routing. The
    ``alignment`` metric is score-form-invariant (it already compares the
    unit-normalized row ``ŵ_j`` to ``μ_j``).

    Args:
        moe_layer: sonicmoe MoE module (provides ``router.weight``,
            ``num_experts``, ``top_k``).
        hidden_states: the router-input activations -- the post-``mlp_norm``
            hidden states the functional router scores. Any shape, last dim =
            hidden. Detached internally; pass the grad-attached tensor freely.
        expert_bias: optional loss-free balancing bias ``[E]`` added to the
            functional score before top-k so ``P^fun`` matches what the model
            actually routes on (the "match actual routing" convention). ``None``
            for the switch path (no balancing bias) -- then ``P^fun`` is the raw
            ``topk(logits)``.
        bias_on_logits: when ``expert_bias`` is given, whether it is added on the
            raw-logit scale (Marin/QB-logit + sigmoid recipe) or, by default, on
            the softmax scale (DeepSeek-V3 loss-free). Ignored if no bias.
        qb_iters: alternating Quantile-Balancing iterations for the geometric
            re-route's capacity bias. The probe solves from a cold (zero) start
            each call, so a handful (default 5) is used rather than the
            warm-started single iter of the live geo-router.
        max_tokens: optional cap on tokens used (uniform-stride subsample via
            :func:`_select_token_indices`). ``None`` (default) uses the FULL
            micro-batch -- the QB quantile and the per-expert barycenters want a
            large token pool. Set this if the two transient ``[N, hidden]`` fp32
            tensors are a memory concern.

    Returns:
        ``{"alignment", "alignment_min", "override_rate", "token_count",
        "active_experts"}`` or ``None`` when the layer/inputs are unusable.
    """
    router = getattr(moe_layer, "router", None)
    if router is None or not hasattr(router, "weight"):
        return None
    W = router.weight
    # DTensor-safe: replicate to a plain tensor for the local math.
    if hasattr(W, "full_tensor"):
        try:
            W = W.full_tensor()
        except Exception:
            W = router.weight
    W = W.detach().float()
    if W.dim() != 2 or W.shape[0] < 2:
        return None
    E, d = W.shape

    top_k = int(getattr(moe_layer, "top_k", 0) or 0)
    if top_k <= 0 or top_k >= E:
        return None

    if hidden_states.numel() == 0:
        return None
    z = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
    if z.shape[-1] != d:
        return None
    token_idx = _select_token_indices(z.shape[0], max_tokens, z.device)
    if token_idx is not None:
        z = z.index_select(0, token_idx)
    N = int(z.shape[0])
    if N < top_k:
        return None
    z = z.float()

    # --- Functional routing pattern P^fun (match the model's actual decision) ---
    # Use the SAME score the router actually routes on. For the COSINE functional
    # router (``moe._cosine_router``, see moe_load_balance._router_logits) that is
    # the tempered cosine ``(ẑ_i · ŵ_j)/temp`` (token optionally L2-normalized,
    # rows always unit-norm) -- NOT the bare dot product -- so the reconstructed
    # P^fun cells (and hence the barycenters / override re-route) match the model.
    # Otherwise it is the plain dot-product logit ``S_ij = <z_i, w_j>``.
    if bool(getattr(moe_layer, "_cosine_router", False)):
        temp = float(getattr(moe_layer, "_cosine_router_temp", 0.1))
        Wc = F.normalize(W, p=2, dim=-1, eps=eps)                       # (E, d) unit rows
        zc = (
            F.normalize(z, p=2, dim=-1, eps=eps)
            if getattr(moe_layer, "_cosine_router_normalize_token", True)
            else z
        )
        logits = (zc @ Wc.t()) / temp                     # (N, E): cosine / temp
    else:
        logits = z @ W.t()                                # (N, E): S_ij = <z_i, w_j>
    scores = torch.softmax(logits, dim=-1)
    if expert_bias is not None:
        b = expert_bias.detach().float().unsqueeze(0)     # (1, E)
        decision_scores = (logits + b) if bias_on_logits else (scores + b)
    else:
        decision_scores = logits
    topk_fun = decision_scores.topk(top_k, dim=-1).indices  # (N, k)
    memb_fun = torch.zeros(N, E, device=z.device, dtype=torch.bool)
    memb_fun.scatter_(1, topk_fun, True)
    memb_f = memb_fun.float()
    counts = memb_f.sum(0)                                # (E,) tokens per expert
    active = counts > 0

    # --- Centroids mu_j: vMF mean direction of the unit token dirs in cell j ---
    z_hat = F.normalize(z, p=2, dim=-1, eps=eps)          # (N, d)
    with torch.autocast(device_type=z.device.type, enabled=False):
        centroid_sum = memb_f.t() @ z_hat                 # (E, d): sum of z_hat in cell
    mu = torch.zeros_like(centroid_sum)                   # (E, d), unit-norm where active
    if bool(active.any()):
        mu[active] = F.normalize(
            centroid_sum[active] / counts[active].clamp_min(1.0).unsqueeze(1),
            p=2, dim=-1, eps=eps,
        )

    # --- Metric 1: direction alignment cos(w_j, mu_j) over populated experts ---
    W_hat = F.normalize(W, p=2, dim=-1, eps=eps)          # (E, d)
    cos_wm = (W_hat * mu).sum(-1)                         # (E,)
    cos_active = cos_wm[active]
    if cos_active.numel() == 0:
        return None
    alignment = float(cos_active.mean().item())
    alignment_min = float(cos_active.min().item())

    # --- Metric 2: override rate between P^fun and the geometric re-route T(P^fun) ---
    # Lazy import: custom_components.moe_load_balance imports this module at top,
    # so importing it at module scope here would be circular. By call time both
    # modules are fully loaded.
    from custom_components.moe_load_balance_formal_v1 import quantile_bias_update

    affinity = z_hat @ mu.t()                             # (N, E): cosine geo score
    b_geo = quantile_bias_update(
        scores=affinity,
        expert_bias=torch.zeros(E, device=z.device, dtype=torch.float32),
        top_k=top_k,
        num_iters=qb_iters,
    )                                                     # cold-start QB capacity dual
    topk_geo = (affinity + b_geo.unsqueeze(0)).topk(top_k, dim=-1).indices
    memb_geo = torch.zeros(N, E, device=z.device, dtype=torch.bool)
    memb_geo.scatter_(1, topk_geo, True)
    # Slots in P^fun that the geometric re-route did NOT keep, as a fraction of k
    # (both patterns pick exactly k per token, so this equals the symmetric
    # per-token disagreement / k -- the same convention as compute_override_rate
    # and the geo-router's own override_rate).
    flipped = (memb_fun & ~memb_geo).sum(1).float() / float(top_k)
    override_rate = float(flipped.mean().item())

    return {
        "alignment": alignment,
        "alignment_min": alignment_min,
        "override_rate": override_rate,
        "token_count": N,
        "active_experts": int(active.sum().item()),
    }
