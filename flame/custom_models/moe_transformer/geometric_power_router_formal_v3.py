"""Geometric Power-Router for Mixture-of-Experts — an alternative routing scheme.

See ``geometric_power_router_handout.md``. Routing is treated as balanced
(equal-mass) clustering on the unit hypersphere — equivalently a semi-discrete
optimal-transport / centroidal-power-diagram problem:

  * route each token to the nearest of ``E`` expert CENTROIDS by cosine
    similarity ``<z, mu_e>``;
  * equal expert load is enforced by an additive per-expert BIAS ``b_e`` that is
    the OT dual potential, solved per optimizer step by Quantile Balancing
    (Su Jianlin, https://kexue.fm/archives/11619), reusing the codebase's
    :func:`custom_components.moe_load_balance.quantile_bias_update`;
  * selection is the per-token power-argmax ``argmax_e (<z,mu_e> + b_e)``;
  * in copied non-paper modes, the centroids are cluster barycenters updated by
    post-optimizer EMA and re-normalized; in Online K-means paper mode, each
    micro-batch updates them from routed raw-hidden means with old weight 0.99
    and no post-EMA normalization. Centroids are never gradient-trained.

In copied non-paper modes, the per-step side-state solve is a single
Lloyd/Gauss–Seidel ``bias -> barycenter`` sweep: solve the QB balancing bias on
the full token pool via the stashed affinity rows ``(N, E)``, then step the
centroids toward the balanced-cell barycenter. Online K-means paper mode instead
updates centroids inside each training forward and retains only the copied
post-optimizer sign-bias update over accumulated assignment counts. The optional
post-centroid bias re-solve is disabled in every route space; the accepted
``resolve_bias_post_centroid`` flag remains inert.

The router carries no task gradient on its prototypes (centroids/bias are
buffers); balance is a property of the per-token decision rule, so the forward
rule is identical at train and inference.

Implementation decisions for *this* codebase (differ from the handout's bare
reference where noted):

  * **Low-rank routing projection W with RAW-space centroids**
    (``route_space="projection"``; legacy ``use_projection`` + ``proj_dim``).
    A learnable, bias-free ``W ∈ R^{r×hidden_size}`` (X-MoE ``f_proj(h)=Wh``, Chi
    et al., 2022, https://openreview.net/pdf?id=mWaYC6CZf5; ``r`` defaults to
    16 = N/2 for N=32). Unlike plain X-MoE the centroids are kept in the **RAW
    pre-W hidden space** ``R^{hidden_size}``, NOT the projected space, and at
    routing time BOTH the token and the centroid pass through the CURRENT ``W``::

        z_i  = normalize(W x_i)            # query, current W           (T, r)
        xbar_j = EMA of raw unit tokens    # centroid IDENTITY (W-free) (E, d)
        mu_j = normalize(W xbar_j)         # centroid, SAME live W       (E, r)
        a_ij = <z_i, mu_j>                 # cosine affinity in R^r

    So the token and the centroid share the same space no matter how fast ``W``
    moves — there is no lag between a volatile ``W`` and the slow EMA centroid
    (the lag plain X-MoE suffers, where the centroid EMA sits in the OLD projected
    space). ``W`` receives task gradient from BOTH sides (``z`` and ``mu``)
    through the differentiable gate ``softmax(<z,mu>/tau)`` (the geometric router
    has no aux loss); it is trained by the main matrix optimizer (Muon/Pion) —
    NOT grouped with ``".router."`` params, so ``router_use_adamw`` does not
    govern it. The score is cosine (both sides L2-normalized, paper Eq. 7), so
    ``W`` only changes the *space* the cosine is measured in. ``xbar``/``bias``
    remain non-grad buffers (EMA barycenter of raw unit tokens + QB dual) in
    ``R^{hidden_size}``; the barycenter VALUE is W-independent (only the cell
    membership depends on ``W``), which is precisely what removes the lag. When
    ``use_projection`` is off (or no ``route_space="projection"``) the router
    routes on ``z = normalize(x)`` directly (``W = I``, centroids in
    ``R^{hidden_size}``).
  * **Mean-center routing** (``route_space="meancenter"``): a zero-parameter
    alternative to the projection. Route on
    ``z = normalize(x - mean_d(x))`` where ``x = u (.) gamma`` is the POST-gamma
    MoE input (the same tensor the experts consume) and the mean is over the
    feature dim. Mean-subtraction pulls tokens onto the zero-mean hyperplane
    before the final L2-normalize (cosine geometry), while ``gamma`` still shapes
    the routing directions. No ``W`` (mutually exclusive with the projection);
    task gradient from the gate flows through the mean-subtraction into the MoE
    input (and thus into ``gamma`` and the pre-norm residual stream).
  * **Layer-mean routing** (``route_space="layer_mean"``): route on
    ``z = normalize(x - mean_l)`` where ``mean_l`` is one hidden-size vector shared
    by every token in this MoE layer. Experts still consume the original ``x``.
  * **Projection true-mean routing** (``route_space="projection_true_mean"``):
    first subtract the same shared ``mean_l`` vector, then apply the learnable
    routing projection ``W`` and score in the projected route space:
    ``z = normalize(W (x - mean_l))``. Experts still consume the original ``x``.
  * **Standardization routing** (``route_space="standardization"``): route on
    ``z = normalize((x - mean_l) / (std_l + 1e-5))`` where ``mean_l`` and
    ``std_l`` are hidden-size vectors shared by every token in this MoE layer.
    Experts still consume the original ``x``.
  * **Per-feature-weighted routing** (``route_space="feature_weighted"``): a
    zero-parameter, ACMoE-style add-on (Nielsen et al., ICLR 2025) that scores
    each token against each expert in that expert's diagonal metric
    ``D_j = diag(w_{.j})``. Route on ``z = normalize(x)`` in ``R^{hidden}`` (the
    same input as the bare ``"hidden"`` mode), but replace the bare cosine with
    the FULL weighted squared distance ``S_ij = -sum_q w_qj (z_iq - mu_jq)^2``,
    where the per-expert weights ``w_qj propto 1/(s_hat_qj + eps)`` (mean-1) are
    the INVERSE within-cluster dispersion: dimensions along which expert ``j``'s
    cluster is tight are up-weighted, diffuse ones down-weighted. The dispersion
    ``s_hat`` is the EMA within-cell VARIANCE (``mean z^2 - (mean z)^2``),
    computed from the second moment of the same balanced cells the centroid
    barycenter already uses -- one extra ``z^2`` scatter, essentially free
    (§4.2). Because the metric is per-expert the token/expert norm terms no
    longer cancel, so both are kept (cross-expert comparability, §3.4). ``s_hat``
    inits to 1 (``w = 1``, ``D_j = I``) so the router STARTS as plain ``"hidden"``
    geometric routing and the whitening fades in as the EMA fills; the dispersion
    EMA shares the centroid momentum / warm-up schedule (same timescale, §4.5).
    No ``W`` (mutually exclusive with the projection). The metric, centroids, and
    balanced assignment are the three coordinate-descent blocks of one balanced
    feature-weighted clustering objective. See
    ``geometric_routing_per_feature_weights.md``.
  * **Copied-mode fixed gate temperature** ``tau`` (config constant, not
    learnable): copied modes scale cosine gates because an unscaled full-expert
    gate is near-flat. Online K-means paper mode has no temperature.
  * **Two copied-mode gate families** (``gate_type``), selection-independent
    because selection is the cosine power-argmax on ``<z,mu>+bias``:
      - ``"softmax"`` (default, ``tau=0.5``): ``softmax(<z,mu>/tau)`` over all
        experts, gathered at the top-k and **renormalized to sum to 1**
        (sonicmoe / DeepSeek convention used everywhere else in this model),
        rather than the handout's raw ``softmax(affinity)[topk]``.
      - ``"sigmoid"`` (``tau=0.1``): independent ``sigmoid(<z,mu>/tau)`` at the
        selected top-k, **no renormalization** (non-convex mixture). Mirrors the
        Quantile-Balancing sigmoid recipe in
        :func:`custom_components.moe_load_balance.forward_moe_with_logit_bias_sigmoid`
        (Marin grug / kexue.fm/11619), with the cosine affinity playing the role
        of the router logit.
    Online K-means paper mode instead applies Softmax only to the selected
    unbiased cosine scores, with no temperature.
  * **Side-state timing differs by mode.** Copied modes update bias and centroids
    post-optimizer from accumulated statistics. Online K-means paper mode
    DP-all-reduces and applies each raw-hidden centroid mean per micro-batch, then
    applies only its copied sign-bias update post-optimizer.

The expert MLPs are the standard :class:`sonicmoe.MoE` experts; we bypass that
module's gradient-trained softmax router and dispatch the experts through the
same fused ``moe_general_routing_inputs`` kernel used by
:func:`forward_moe_with_bias`.
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from custom_components.moe_load_balance import (
    _all_reduce_sum_,
    _global_f_k_from_local_indices,
    quantile_bias_update,
)
from custom_components.scattermoe_dispatch import scattermoe_general_routing_inputs

try:
    from sonicmoe.functional import moe_general_routing_inputs
    _SONICMOE_FUNCTIONAL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where sonicmoe is absent
    moe_general_routing_inputs = None
    _SONICMOE_FUNCTIONAL_AVAILABLE = False


_I002_LAYER_MEAN_METHOD = "i002_first_ordered_canonical_global_batch_layer_means"
_I002_CANONICAL_TOKEN_BATCH_DIGEST = "7e5eff197d83cef649a8c21c9e1c4269a2475203ba2b0314554a494eb756e6e8"
_I002_D003_TOKEN_BATCH_DIGEST = "e86dfae70a5a146ea877b57a01581db9db4448995a0ea14515bff91786373935"
_I002_LAYER_MEAN_TOKEN_COUNT = 384 * 4096
_I002_LAYER_MEAN_DTYPE = "torch.float32"
_I002_D003_DATASET_ROOT = (
    "nemotron-cc-v2/"
    "d003_group_shuffle_seed42_full_20260721T013000Z"
)
_I002_ALLOWED_DATASET_ROOTS = {_I002_D003_DATASET_ROOT}
_I002_ALLOWED_TOKENIZER_PATHS = {"hf_assets/deepseek-ai/DeepSeek-V3-0324"}
_I002_D003_TRAIN_PREFIX = f"{_I002_D003_DATASET_ROOT}/parquet/train/"
_I002_D003_TRAIN_FILE_COUNT = 1323
_I002_D003_TRAIN_FILES = tuple(
    f"{_I002_D003_TRAIN_PREFIX}train_{idx:06d}.parquet"
    for idx in range(_I002_D003_TRAIN_FILE_COUNT)
)


def _i002_portable_dataset_path(path: str) -> str:
    normalized = os.path.normpath(path)
    marker = "nemotron-cc-v2/"
    marker_index = normalized.find(marker)
    return normalized[marker_index:] if marker_index >= 0 else normalized


def _i002_tokenizer_identity(path: str) -> str:
    normalized = os.path.normpath(path)
    marker = "hf_assets/deepseek-ai/"
    marker_index = normalized.find(marker)
    return normalized[marker_index:] if marker_index >= 0 else normalized


class GeometricPowerRouter(nn.Module):
    """Side-state container + updater for the geometric power-router.

    Holds the clustering state as **buffers** (no task gradient):
      * ``centroids`` ``(E, d)`` — unit-norm EMA prototypes in copied modes;
        Online K-means paper mode stores its unnormalized raw-hidden EMA state.
      * ``bias``      ``(E,)``   — OT dual potential / load-balancing bias (QB).
      * ``override_rate`` / ``load_cv`` / ``centroid_momentum`` — scalar
        diagnostics (the last tracks the warm-up schedule's applied momentum).

    Per-optimizer-step accumulators are plain Python attributes (NOT registered
    buffers) so FSDP2 ``reshard_after_forward`` cannot drop their in-place
    growth — registered non-persistent buffers were observed to freeze under
    reshard (see the ``ema_load`` note in ``modeling_moe_transformer``). They are
    lazily allocated on the input device and cleared every optimizer step, so
    they never need checkpointing (checkpoints land at step boundaries, when
    these are empty).
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        top_k: int,
        gate_type: str = "softmax",
        gate_temp: float | None = None,
        centroid_momentum: float = 0.99,
        centroid_momentum_start: float | None = None,
        centroid_momentum_warmup_steps: int = 1000,
        qb_iters: int = 1,
        proj_dim: int | None = None,
        use_projection: bool = True,
        route_space: str | None = None,
        attn_proj_which: str = "V",
        attn_proj_input: str = "moe",
        attn_proj_detach: bool = True,
        fw_eps: float = 1e-4,
        resolve_bias_post_centroid: bool = False,
        bias_update_type: str = "quantile",
        bias_update_alpha: float = 0.001,
        online_kmeans_paper: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.online_kmeans_paper = bool(online_kmeans_paper)
        self.q = 1.0 - float(top_k) / float(num_experts)   # QB quantile level (1 - k/n)
        self.gate_type = str(gate_type)
        if self.gate_type not in ("softmax", "sigmoid"):
            raise ValueError(
                f"gate_type must be 'softmax' or 'sigmoid', got {self.gate_type!r}."
            )
        # Resolve the per-gate-type default temperature when unspecified: the
        # softmax gate needs only mild sharpening (0.5); the independent sigmoid
        # gates want a sharper 0.1 (cos in [-1,1] -> logit in [-10,10]).
        if self.online_kmeans_paper:
            if gate_temp is not None:
                raise ValueError(
                    "Online K-means paper mode requires gate_temp=None."
                )
            self.gate_temp = None
        else:
            if gate_temp is None:
                gate_temp = 0.1 if self.gate_type == "sigmoid" else 0.5
            self.gate_temp = float(gate_temp)
        # Lloyd EMA rate eta = 1 - momentum. The momentum can either be a fixed
        # constant (``centroid_momentum``) or follow a linear WARM-UP schedule,
        # mirroring an LR warm-up: grow linearly from ``centroid_momentum_start``
        # (X) at step 1 to ``centroid_momentum`` (Y) at
        # ``centroid_momentum_warmup_steps`` (default 1000), then hold at Y for
        # the remaining training. Low momentum early lets the centroids chase the
        # rapidly-moving early geometry; high momentum later gives the stable,
        # slow-moving "knowledge regions" (handout §6). The schedule is OFF
        # (constant Y) unless ``centroid_momentum_start`` is set, preserving the
        # original behavior / existing checkpoints. ``self.eta`` is the constant
        # fallback used when the schedule is off or no step is supplied.
        self.centroid_momentum_end = float(centroid_momentum)              # Y (steady-state)
        self.centroid_momentum_start = (
            float(centroid_momentum_start) if centroid_momentum_start is not None else None
        )                                                                  # X (step 1), None => no schedule
        self.centroid_momentum_warmup_steps = int(centroid_momentum_warmup_steps)
        self.eta = 1.0 - self.centroid_momentum_end        # Lloyd EMA rate (constant fallback)
        self.qb_iters = int(qb_iters)
        # Re-solve the QB bias against the UPDATED centroids after the Lloyd
        # step (flow: bias -> barycenter -> bias), so the (centroids, bias) pair
        # handed to the next forward is mutually consistent. The step-3 re-solve
        # needs per-token affinities vs the MOVED centroids, i.e. the raw z rows
        # (N, d) stashed for the whole step -- cheap in the projected space
        # (d == proj_dim, e.g. 16) but ~13 GB for full-hidden routing
        # (196k tokens x 1024 x fp32 x 16 layers) -> OOM. So the re-solve is
        # GATED on the routing projection being active: with projection it is a
        # real toggle; without projection it is forced off (only step-1 bias +
        # Lloyd run, with the bias re-balancing against the moved centroids one
        # step later via the next forward's free affinity rows). The public
        # config field is still accepted for old configs, but it is intentionally
        # no-op below.
        _ = resolve_bias_post_centroid

        # Routing-INPUT mode (``route_space``) selects WHAT the cosine affinity
        # is measured on; selection / gate / centroid machinery are otherwise
        # identical. ``route_space`` is authoritative (the model config already
        # folds the legacy ``use_projection``/``proj_dim`` flags into it):
        #   * "hidden"     -> W = I, route on normalize(x) in R^{hidden}.
        #   * "projection" -> learnable bias-free W: hidden -> R^{proj_dim}, route
        #     on normalize(W x) (X-MoE). ``proj_dim`` required.
        #   * "projection_mean" -> I002 R2: project first, subtract a shared
        #     projection-space mean, and keep centroids in projection space.
        #   * "meancenter" -> ZERO-parameter. Route on normalize(x - mean_d(x))
        #     on the POST-gamma MoE input x (``hidden_states`` / ``flat``); no W.
        #   * "layer_mean" -> Route on normalize(x - mean_l), where mean_l is one
        #     hidden-size buffer shared by all tokens in this MoE layer; no W.
        #   * "standardization" -> Route on normalize((x - mean_l)/(std_l+eps)),
        #     with one mean vector and one std vector shared by the layer; no W.
        #     ``centroid_dim`` is the space the centroids / barycenters live in.
        # Default None -> resolve from the legacy use_projection/proj_dim flags
        # ("projection" iff both set, else "hidden"), mirroring the model config
        # so direct router construction stays backward-compatible.
        if route_space is None:
            route_space = "projection" if (use_projection and proj_dim) else "hidden"
        self.route_space = str(route_space)
        # The current D003 launcher selects only hidden/layer_mean/projection_mean.
        # The remaining route spaces are retained for older research configs, not
        # as new D003 runnable inputs.
        if self.route_space not in (
            "hidden", "projection", "projection_true_mean", "projection_mean", "meancenter",
            "layer_mean", "standardization", "feature_weighted", "attn_proj"
        ):
            raise ValueError(
                "route_space must be 'hidden', 'projection', 'projection_true_mean', "
                "'projection_mean', 'meancenter', 'layer_mean', 'standardization', "
                f"'feature_weighted' or 'attn_proj', got {self.route_space!r}."
            )
        self.mean_center = self.route_space == "meancenter"
        self.layer_mean_center = self.route_space == "layer_mean"
        self.projection_true_mean = self.route_space == "projection_true_mean"
        self.projection_mean = self.route_space == "projection_mean"
        self.standardization = self.route_space == "standardization"
        # "attn_proj": reuse a FROZEN attention projection (W_Q/W_K/W_V) as the
        # routing matrix P instead of a learnable W. Same raw-space-centroid
        # mechanics as "projection" (mu = normalize(P xbar), recomputed each
        # forward), but no parameter is created here — the block passes the live
        # (detached) attention weight into ``geometric_moe_forward`` per call, so
        # the router never holds a cross-module reference (which would
        # double-register attention params under FSDP / the optimizer groups).
        self.attn_proj = self.route_space == "attn_proj"
        self.attn_proj_which = str(attn_proj_which).upper()
        self.attn_proj_input = str(attn_proj_input).lower()
        # When True (AGV, default) P = detach(W_{Q,K,V}): routing never perturbs
        # attention. When False (AGVG) P is grad-attached so the routing gate
        # trains W_V (both token and centroid sides), AGP-style, while attention's
        # own gradient keeps it anchored.
        self.attn_proj_detach = bool(attn_proj_detach)
        if self.attn_proj:
            if self.attn_proj_which not in ("Q", "K", "V"):
                raise ValueError(
                    f"attn_proj_which must be 'Q', 'K' or 'V', got {self.attn_proj_which!r}."
                )
            if self.attn_proj_input not in ("moe", "attn"):
                raise ValueError(
                    f"attn_proj_input must be 'moe' or 'attn', got {self.attn_proj_input!r}."
                )
        # Per-feature-weighted routing (route_space="feature_weighted"): route on
        # z = normalize(x) in R^{hidden} (like "hidden") but score in a per-expert
        # diagonal metric D_j = diag(w_{.j}) from the EMA within-cell variance
        # ``s_hat`` (inverse-within-dispersion). See the w-block buffer set up
        # below and ``geometric_routing_per_feature_weights.md``. fw_eps is the
        # variance floor in the mean-1 inverse weight ``1/(s_hat+fw_eps)``.
        self.feature_weighted = self.route_space == "feature_weighted"
        self.fw_eps = float(fw_eps)
        self.bias_update_type = str(bias_update_type)
        if self.bias_update_type not in ("quantile", "sign"):
            raise ValueError(
                "bias_update_type must be 'quantile' or 'sign', "
                f"got {self.bias_update_type!r}."
            )
        self.bias_update_alpha = float(bias_update_alpha)
        if self.online_kmeans_paper:
            if self.route_space != "hidden":
                raise ValueError(
                    "Online K-means paper mode requires route_space='hidden'."
                )
            if self.gate_type != "softmax":
                raise ValueError(
                    "Online K-means paper mode requires gate_type='softmax'."
                )
            if abs(self.centroid_momentum_end - 0.99) > 1e-12:
                raise ValueError(
                    "Online K-means paper mode requires centroid_momentum=0.99."
                )
            if self.centroid_momentum_start is not None:
                raise ValueError(
                    "Online K-means paper mode does not permit momentum warm-up."
                )
            if self.bias_update_type != "sign":
                raise ValueError(
                    "Online K-means paper mode preserves the copied sign-bias update."
                )
        # Projection is active ONLY in the "projection" route space (and needs a
        # proj_dim); "hidden"/"meancenter" carry no W. ``use_projection`` is kept
        # for back-compat but ``route_space`` governs.
        self.use_projection = bool(use_projection) and self.route_space in (
            "projection", "projection_true_mean", "projection_mean"
        )
        # Routing dimension r for projection route spaces (default 16 = N/2 for
        # N=32 experts, X-MoE). Plain projection keeps raw-space centroids;
        # I002 R2 ``projection_mean`` keeps centroids in projection space.
        if self.route_space in ("projection", "projection_true_mean", "projection_mean") and not proj_dim:
            proj_dim = 16
        self.proj_dim = (
            int(proj_dim)
            if (self.route_space in ("projection", "projection_true_mean", "projection_mean") and proj_dim)
            else None
        )
        # Plain projection centroids/barycenters live in raw hidden space
        # (R^{hidden}). There the centroid IDENTITY
        # ``xbar`` is the EMA of RAW unit tokens and is re-projected through the
        # CURRENT W on every forward (``mu = normalize(W xbar)``), so it never lags
        # a fast-moving W. I002 R2 ``projection_mean`` uses projected centroids.
        self.centroid_dim = self.proj_dim if self.projection_mean else self.hidden_size
        if self.proj_dim is not None:
            # bias=False per the paper's f_proj(h) = W h. Initialized by the
            # model's _init_weights (normal, std=initializer_range) like every
            # other nn.Linear; the absolute scale is washed out by the
            # subsequent L2 normalization, so only the direction matters.
            self.proj = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        else:
            self.proj = None

        # Post-centroid bias re-solve (bias -> barycenter -> bias) is currently
        # DISABLED under the raw-centroid projection. The re-solve would need the
        # per-token affinity vs the MOVED centroids, i.e. recompute
        # ``mu = normalize(W xbar_new)`` and re-score the stashed projected z rows
        # against it -- deferred. Without it the bias simply re-balances against
        # the moved centroids one step later via the next forward's free affinity
        # rows (a negligible lag under slow EMA momentum). Kept as a no-op flag so
        # configs that set ``geo_router_resolve_bias_post_centroid`` (e.g. AGRPS)
        # still load without error; the request is recorded but inert.
        self.resolve_bias_post_centroid = False

        # Unit-norm random centroids; fp32 so cosine routing keeps precision
        # even under a bf16 mixed-precision policy (buffers keep their dtype).
        centroids = torch.randn(num_experts, self.centroid_dim, dtype=torch.float32)
        if self.mean_center:
            # The routed z are mean-centered (sum_d == 0), so the centroids'
            # all-ones component never affects affinity; start them in that same
            # zero-mean hyperplane for a clean init (the EMA barycenters keep
            # them there since the per-cell means are mean-centered too).
            centroids = centroids - centroids.mean(dim=-1, keepdim=True)
        centroids = F.normalize(centroids, dim=-1)
        self.register_buffer("centroids", centroids, persistent=True)
        self.register_buffer("bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)
        if self.layer_mean_center or self.projection_true_mean or self.standardization:
            self.register_buffer(
                "layer_mean", torch.zeros(self.hidden_size, dtype=torch.float32), persistent=True
            )
        if self.projection_mean:
            self.register_buffer(
                "layer_mean", torch.zeros(self.hidden_size, dtype=torch.float32), persistent=True
            )
        if self.layer_mean_center or self.projection_mean:
            self.register_buffer("layer_mean_token_count", torch.zeros((), dtype=torch.long), persistent=True)
            self.register_buffer("layer_mean_load_time_sec", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("layer_mean_source_code", torch.zeros((), dtype=torch.float32), persistent=True)
        if self.standardization:
            self.register_buffer(
                "layer_std", torch.ones(self.hidden_size, dtype=torch.float32), persistent=True
            )
        # Diagnostics (persistent=False: resume re-seeds them on the first step).
        self.register_buffer("override_rate", torch.zeros(()), persistent=False)
        self.register_buffer("load_cv", torch.zeros(()), persistent=False)
        # Current centroid momentum m (= 1 - eta) actually applied this step;
        # tracks the warm-up schedule for logging. Seeded to the steady-state Y.
        self.register_buffer(
            "centroid_momentum", torch.tensor(float(self.centroid_momentum_end)), persistent=False
        )
        self.reset_runtime_state()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Reinitialize buffers after meta -> to_empty allocation."""

        centroids = torch.randn(
            self.num_experts,
            self.centroid_dim,
            device=self.centroids.device,
            dtype=torch.float32,
        )
        if self.mean_center:
            centroids = centroids - centroids.mean(dim=-1, keepdim=True)
        centroids = F.normalize(centroids, dim=-1)
        self.centroids.copy_(centroids.to(dtype=self.centroids.dtype))
        self.bias.zero_()
        if hasattr(self, "layer_mean"):
            self.layer_mean.zero_()
        if hasattr(self, "layer_mean_token_count"):
            self.layer_mean_token_count.zero_()
        if hasattr(self, "layer_mean_load_time_sec"):
            self.layer_mean_load_time_sec.zero_()
        if hasattr(self, "layer_mean_source_code"):
            self.layer_mean_source_code.zero_()
        if hasattr(self, "layer_std"):
            self.layer_std.fill_(1.0)
        if hasattr(self, "override_rate"):
            self.override_rate.zero_()
        if hasattr(self, "load_cv"):
            self.load_cv.zero_()
        if hasattr(self, "centroid_momentum"):
            self.centroid_momentum.fill_(float(self.centroid_momentum_end))
        if hasattr(self, "s_hat"):
            self.s_hat.fill_(1.0)
        if hasattr(self, "fw_weight_cv"):
            self.fw_weight_cv.zero_()

        # Per-feature-weighted w-block state (only for route_space="feature_weighted").
        #   * ``s_hat`` (E, d): EMA of the balanced within-cell VARIANCE per expert
        #     per feature dim. Persistent (checkpointed) stateful EMA like the
        #     centroids/bias. INIT 1 => weights w = 1 => metric D = I => the router
        #     starts EXACTLY as plain "hidden" geometric routing; the whitening
        #     fades in as the EMA fills with observed dispersion. Damped by the
        #     same momentum schedule as the centroids (same timescale, §4.5).
        #   * ``fw_weight_cv`` scalar: diagnostic, mean over experts of the
        #     coefficient of variation of the per-expert feature weights (0 when
        #     uniform / D = I; grows as the metric sharpens).
        # Registered only in the feature-weighted route space so other configs'
        # checkpoints are unchanged.
        if self.feature_weighted:
            self.register_buffer(
                "s_hat", torch.ones(num_experts, self.centroid_dim, dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer("fw_weight_cv", torch.zeros(()), persistent=False)

        self.reset_runtime_state()

    def reset_runtime_state(self) -> None:
        # Per-step accumulators (plain attrs; see class docstring).
        #   * ``_step_affinity_rows`` (N, E): full token pool, always stashed;
        #     feeds the step-1 (pre-centroid) QB solve.
        self._step_affinity_rows: list[torch.Tensor] = []
        self._step_centroid_sum: torch.Tensor | None = None    # (E, d) fp32
        self._step_centroid_count: torch.Tensor | None = None  # (E,)  fp32
        # Per-cell sum of z^2 (E, d) fp32 -- the SECOND moment, only accumulated
        # in the feature-weighted route space. Reuses the SAME membership scatter
        # as the centroid sum, so the within-cell variance s = mean(z^2) - mean(z)^2
        # is essentially free (§4.2). None outside feature-weighted routing.
        self._step_centroid_sq_sum: torch.Tensor | None = None  # (E, d) fp32

    def _materialize_standardization_stats_from_cache(self) -> None:
        mean_l = getattr(self, "_standardization_mean_l_cpu", None)
        std_l = getattr(self, "_standardization_std_l_cpu", None)
        if not self.standardization or mean_l is None or std_l is None:
            return
        with torch.no_grad():
            if self.layer_mean.device.type == "meta":
                self.layer_mean = mean_l.clone()
            else:
                self.layer_mean.copy_(mean_l.to(device=self.layer_mean.device))
            if self.layer_std.device.type == "meta":
                self.layer_std = std_l.clone()
            else:
                self.layer_std.copy_(std_l.to(device=self.layer_std.device))

    def _materialize_layer_mean_stats_from_cache(self) -> None:
        mean_l = getattr(self, "_layer_mean_l_cpu", None)
        token_count = getattr(self, "_layer_mean_token_count_cpu", None)
        if (
            not (self.layer_mean_center or self.projection_mean)
            or mean_l is None
            or token_count is None
        ):
            return
        load_time_sec = float(getattr(self, "_layer_mean_load_time_sec_cpu", 0.0))
        with torch.no_grad():
            if self.layer_mean.device.type == "meta":
                self.layer_mean = mean_l.clone()
            else:
                self.layer_mean.copy_(mean_l.to(device=self.layer_mean.device))
            token_count_t = torch.tensor(int(token_count), dtype=torch.long)
            if self.layer_mean_token_count.device.type == "meta":
                self.layer_mean_token_count = token_count_t
            else:
                self.layer_mean_token_count.copy_(token_count_t.to(device=self.layer_mean_token_count.device))
            load_time_t = torch.tensor(load_time_sec, dtype=torch.float32)
            if self.layer_mean_load_time_sec.device.type == "meta":
                self.layer_mean_load_time_sec = load_time_t
            else:
                self.layer_mean_load_time_sec.copy_(load_time_t.to(device=self.layer_mean_load_time_sec.device))
            source_t = torch.tensor(1.0, dtype=torch.float32)
            if self.layer_mean_source_code.device.type == "meta":
                self.layer_mean_source_code = source_t
            else:
                self.layer_mean_source_code.copy_(source_t.to(device=self.layer_mean_source_code.device))

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._materialize_standardization_stats_from_cache()
        self._materialize_layer_mean_stats_from_cache()
        return result

    # -- side-state accumulation (called in the forward, no_grad) -----------

    @torch.no_grad()
    def accumulate(
        self,
        centroid_repr: torch.Tensor,
        affinity_det: torch.Tensor,
        topk_idx: torch.Tensor,
        override_rate: torch.Tensor | None = None,
    ) -> None:
        """Fold this micro-batch's statistics into the per-step accumulators.

        Args:
            centroid_repr: ``(N, d)`` detached fp32 centroid observations. Online
                          K-means paper mode receives routed raw-hidden vectors.
                          Copied modes receive unit token directions: for
                          "hidden"/"meancenter"/"feature_weighted" this is routed
                          ``z``; for "projection" it is ``normalize(x)`` because
                          the raw-space centroid is re-projected through W later.
            affinity_det: ``(N, E)`` fp32 cosine scores (detached).
            topk_idx:     ``(N, k)`` expert ids actually routed to this step
                          (top-k of ``affinity + bias`` — the membership the
                          model used, which drives the barycenter).
            override_rate: optional pre-computed scalar override_rate (the
                          forward already derives it for ``lb_metrics`` so we
                          accept it here to avoid recomputing). ``None`` ->
                          compute it locally (back-compat).
        """
        E = self.num_experts
        # QB needs the full per-token score matrix (a quantile is not additive),
        # so we stash the affinity rows like the loss-free QB path does -- this
        # is the FULL token pool for the step-1 (pre-centroid) bias solve.
        self._step_affinity_rows.append(affinity_det)

        memb = torch.zeros_like(affinity_det, dtype=torch.bool)   # (N, E)
        memb.scatter_(1, topk_idx, True)
        memb_f = memb.float()

        if self._step_centroid_sum is None:
            self._step_centroid_sum = torch.zeros(
                E, self.centroid_dim, device=centroid_repr.device, dtype=torch.float32
            )
            self._step_centroid_count = torch.zeros(
                E, device=centroid_repr.device, dtype=torch.float32
            )
            if self.feature_weighted:
                self._step_centroid_sq_sum = torch.zeros(
                    E, self.centroid_dim, device=centroid_repr.device, dtype=torch.float32
                )
        # Per-expert barycenter sufficient statistics (additive across
        # micro-batches and DP-all-reducible). In the raw hidden space, so for the
        # projection route space this EMAs the RAW unit tokens into ``xbar``.
        micro_sum = memb_f.t() @ centroid_repr
        micro_count = memb_f.sum(0)
        if self.online_kmeans_paper:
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
                    0.99 * self.centroids[populated].float()
                    + 0.01 * micro_means
                ).to(self.centroids.dtype)
            self.centroid_momentum.fill_(0.99)
        self._step_centroid_sum += micro_sum
        self._step_centroid_count += micro_count
        if self.feature_weighted:
            # SECOND moment over the SAME balanced cells -- one extra scatter of
            # z^2 (already cheap; the only added op for the w-block variance, §4.2).
            self._step_centroid_sq_sum += memb_f.t() @ (centroid_repr * centroid_repr)

        # Diagnostic: fraction of each token's k slots the bias flipped vs the
        # raw-cosine top-k (handout §3 / §6). Latest-micro-batch value. The
        # forward derives this for ``lb_metrics`` and passes it in; recompute
        # only when called without it.
        if override_rate is None:
            raw_idx = affinity_det.topk(self.top_k, dim=1).indices
            raw_memb = torch.zeros_like(memb)
            raw_memb.scatter_(1, raw_idx, True)
            override_rate = ((memb & ~raw_memb).sum(1).float() / float(self.top_k)).mean()
        self.override_rate = override_rate

    # -- exact side-state solve (called POST optimizer-step, no_grad) -------

    @torch.no_grad()
    def _balance_bias(self, scores: torch.Tensor) -> None:
        """Solve + store the QB balancing bias for ``scores`` (N_local, E).

        EXACT balancing bias via Quantile Balancing, warm-started from the
        running ``self.bias``. b = -beta (we ADD bias; QB derives beta which is
        SUBTRACTED), q = 1 - k/n. Reuses the codebase's QB solver, then mirrors
        the loss-free QB path in ``MoETransformerForCausalLM.update_expert_biases``:
        solve rank-locally, all-reduce so every DP rank ends with identical
        buffers. Factored out so it can run both before and after the Lloyd step.
        """
        new_bias = quantile_bias_update(
            scores=scores,
            expert_bias=self.bias,
            top_k=self.top_k,
            num_iters=self.qb_iters,
        )
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(new_bias, op=dist.ReduceOp.SUM)
            new_bias.div_(float(dist.get_world_size()))
        # Mean-center: adding a constant to every bias is a no-op for top-k
        # selection; pins the mean at 0 to prevent long-run drift.
        new_bias.sub_(new_bias.mean())
        self.bias.copy_(new_bias.to(self.bias.dtype))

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
    def _feature_weights(self) -> torch.Tensor:
        """Mean-1 inverse-within-dispersion feature weights ``w`` ``(E, d)``.

        ``w_qj = (1/(s_hat_qj + eps)) / mean_q(1/(s_hat_qj + eps))`` -- the §3.3
        ACMoE-style closed form (the sharp-end simplex member, ``alpha_j ~ 0``
        with a fixed ``fw_eps`` floor, rescaled to mean 1 per expert so the metric
        is scale-comparable across experts). ``s_hat`` is a buffer (no grad), so
        ``w`` is a constant w.r.t. autograd; gradient in the score flows only
        through ``z``. With the init ``s_hat = 1`` this returns ``w = 1`` exactly
        (``D_j = I``), recovering plain geometric routing until the EMA fills.
        Only valid in the feature-weighted route space.
        """
        inv = 1.0 / (self.s_hat + self.fw_eps)                       # (E, d) in [1, 1/eps]
        return inv * (self.centroid_dim / inv.sum(-1, keepdim=True))  # mean-1 per expert

    def _eta_for_step(self, step: int | None) -> float:
        """Lloyd EMA rate ``eta = 1 - m(step)`` for the centroid update.

        When no schedule is configured (``centroid_momentum_start is None``) or
        no ``step`` is supplied, returns the constant ``self.eta`` (= 1 - Y).
        Otherwise the momentum ``m`` ramps LINEARLY from ``X`` at step 1 to ``Y``
        at ``centroid_momentum_warmup_steps`` (W), then holds at ``Y`` -- an
        LR-warm-up-style schedule for the centroid EMA. eta = 1 - m, so a rising
        momentum means a SHRINKING Lloyd step.
        """
        if self.centroid_momentum_start is None or step is None:
            return self.eta
        s = max(1, int(step))
        W = self.centroid_momentum_warmup_steps
        if W <= 1 or s >= W:
            m = self.centroid_momentum_end
        else:
            # frac: 0 at step 1, 1 at step W -> linear X..Y over [1, W].
            frac = (s - 1) / (W - 1)
            m = self.centroid_momentum_start + frac * (
                self.centroid_momentum_end - self.centroid_momentum_start
            )
        return 1.0 - m

    @torch.no_grad()
    def update_state(self, step: int | None = None) -> None:
        """One Lloyd sweep: bias -> barycenter -> bias, then reset.

        (1) solve the balancing bias (QB) for the CURRENT centroids, (2) step
        the centroids toward the balanced-cell barycenter (Lloyd EMA), then
        (3) re-solve the bias against the UPDATED centroids so the buffers are
        mutually consistent for the next forward (gated by
        ``resolve_bias_post_centroid``). The centroid (2) step is independent of
        the bias: it uses the forward-time membership, so the re-solve does not
        perturb it.

        ``step`` (1-based optimizer step) drives the centroid-momentum warm-up
        schedule; when omitted the constant ``self.eta`` is used.
        """
        # Resolve this step's Lloyd EMA rate from the momentum schedule and
        # record the applied momentum for logging (done before the early-return
        # so the diagnostic still tracks the schedule on empty steps).
        eta = self._eta_for_step(step)
        self.centroid_momentum.fill_(1.0 - eta)

        if not self._step_affinity_rows:
            return

        # (2) Copied non-paper modes move centroids toward the balanced-cell
        #     barycenter with optimizer-boundary EMA and re-normalization. Online
        #     K-means paper mode already applied raw-hidden unnormalized EMA in
        #     each forward, so the guarded block below does not move it again.
        csum = self._step_centroid_sum.clone()
        ccount = self._step_centroid_count.clone()
        _all_reduce_sum_(csum)
        _all_reduce_sum_(ccount)
        # (1) Balancing bias for the CURRENT (pre-step) centroids. QCC uses the
        # actual top-k assignment counts from the forward; existing geometry
        # roles keep the Quantile Balancing score-matrix update.
        affinity_pre = torch.cat(self._step_affinity_rows, dim=0)  # (N_step, E) fp32, rank-local
        if self.bias_update_type == "sign":
            self._apply_sign_bias_update(ccount)
        else:
            self._balance_bias(affinity_pre)
        # Feature-weighted w-block needs the second moment over the same cells;
        # all-reduce it on the same DP boundary as the first moment / counts.
        csqsum = None
        if self.feature_weighted and self._step_centroid_sq_sum is not None:
            csqsum = self._step_centroid_sq_sum.clone()
            _all_reduce_sum_(csqsum)
        if not self.online_kmeans_paper:
            has = ccount > 0
            if bool(has.any()):
                den = ccount[has].clamp_min(1.0).unsqueeze(1)
                means = csum[has] / den                                   # (n_has, d) = z̄_j
                upd = (1.0 - eta) * self.centroids[has].float() + eta * means
                self.centroids[has] = F.normalize(upd, dim=1).to(self.centroids.dtype)

                # (2b) w-block: EMA the balanced WITHIN-CELL VARIANCE
                #      s = mean(z^2) - mean(z)^2 over the cell (free moment
                #      subtraction, §4.2), at the SAME momentum/timescale as the
                #      centroid EMA (β_s = m = 1 - eta, §4.5). Damped block coordinate
                #      descent on the clustering objective F; the metric whitens the
                #      configuration the centroids just moved to. Only populated cells
                #      update, mirroring the centroid step; s_hat init 1 (=> D = I).
                if csqsum is not None:
                    sqmeans = csqsum[has] / den                           # (n_has, d) = z̄²_j
                    var = (sqmeans - means * means).clamp_min(0.0)        # within-cell variance in [0,1]
                    self.s_hat[has] = (1.0 - eta) * self.s_hat[has] + eta * var

        # load_cv diagnostic over the DP-global counts (0 == perfectly balanced).
        total = ccount.sum().clamp_min(1.0)
        load = ccount / total
        self.load_cv = (load.std() / load.mean().clamp_min(1e-9)).to(self.load_cv)

        # Feature-weight sharpness diagnostic: mean over experts of the per-expert
        # weight coefficient of variation (0 when weights are uniform / D = I,
        # grows as the metric whitens). Cheap; computed from the just-updated s_hat.
        if self.feature_weighted:
            w = self._feature_weights()                              # (E, d), mean 1 per expert
            self.fw_weight_cv = w.std(dim=-1).mean().to(self.fw_weight_cv)

        # Reset per-step accumulators.
        self._step_affinity_rows = []
        self._step_centroid_sum = None
        self._step_centroid_count = None
        self._step_centroid_sq_sum = None


def _layer_stats_entry(payload: Any, layer_idx: int) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("standardization stats file must contain a dictionary.")

    layer_keys = (layer_idx, str(layer_idx), f"layer_{layer_idx}", f"moe_layer_{layer_idx}")
    for container_name in ("layers", "router_stats", "geo_router_stats"):
        container = payload.get(container_name)
        if isinstance(container, dict):
            for key in layer_keys:
                if key in container:
                    entry = container[key]
                    if isinstance(entry, dict):
                        return entry
        elif isinstance(container, (list, tuple)) and 0 <= layer_idx < len(container):
            entry = container[layer_idx]
            if isinstance(entry, dict):
                return entry

    for key in layer_keys:
        if key in payload and isinstance(payload[key], dict):
            return payload[key]

    if any(key in payload for key in ("mean_l", "layer_mean", "mean")):
        return payload

    raise ValueError(f"standardization stats file has no entry for layer {layer_idx}.")


def _stats_vector(entry: dict[str, Any], names: tuple[str, ...], hidden_size: int) -> torch.Tensor:
    for name in names:
        if name in entry:
            raw_value = entry[name]
            if isinstance(raw_value, torch.Tensor):
                if raw_value.device.type == "meta":
                    raise ValueError(f"standardization stats key {name!r} is a meta tensor.")
                value = raw_value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            else:
                value = torch.tensor(raw_value, dtype=torch.float32, device="cpu").reshape(-1)
            if value.numel() != hidden_size:
                raise ValueError(
                    f"standardization stats key {name!r} has {value.numel()} values; "
                    f"expected hidden_size={hidden_size}."
                )
            return value.contiguous()
    raise ValueError(f"standardization stats entry is missing one of {names}.")


def load_standardization_stats(
    geo_router: GeometricPowerRouter,
    stats_path: str,
    layer_idx: int,
) -> None:
    """Load fixed offline mean_l/std_l vectors for Standardization routing."""
    if not getattr(geo_router, "standardization", False):
        raise ValueError("load_standardization_stats requires route_space='standardization'.")
    if not stats_path:
        raise ValueError("route_space='standardization' requires a stats file path.")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"standardization stats file does not exist: {stats_path}")

    payload = torch.load(stats_path, map_location="cpu")
    entry = _layer_stats_entry(payload, int(layer_idx))
    mean_l = _stats_vector(entry, ("mean_l", "layer_mean", "mean"), geo_router.hidden_size)
    std_l = _stats_vector(entry, ("std_l", "layer_std", "std"), geo_router.hidden_size)

    if not torch.isfinite(mean_l).all():
        raise ValueError("standardization mean_l contains non-finite values.")
    if (not torch.isfinite(std_l).all()) or bool((std_l <= 0).any().item()):
        raise ValueError("standardization std_l must be finite and strictly positive.")
    if bool((mean_l == 0).all().item()) and bool((std_l == 1).all().item()):
        raise ValueError("standardization stats file contains placeholder zero-mean/unit-std values.")

    geo_router._standardization_mean_l_cpu = mean_l.clone()
    geo_router._standardization_std_l_cpu = std_l.clone()
    geo_router._materialize_standardization_stats_from_cache()


def _stats_token_count(entry: dict[str, Any], payload: dict[str, Any]) -> int:
    for container in (entry, payload.get("metadata", {}), payload):
        if not isinstance(container, dict):
            continue
        for name in ("token_count", "N", "num_tokens", "mean_token_count"):
            if name in container:
                value = container[name]
                if isinstance(value, torch.Tensor):
                    value = int(value.detach().cpu().item())
                else:
                    value = int(value)
                if value <= 0:
                    raise ValueError("layer-mean stats token count must be > 0.")
                return value
    raise ValueError("layer-mean stats must record token_count/N > 0.")


def _i002_layer_mean_entry(payload: Any, layer_idx: int) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("I002 layer-mean stats file must contain a dictionary.")
    layers = payload.get("layers")
    if not isinstance(layers, dict):
        raise ValueError("I002 layer-mean stats must contain a layers dictionary.")
    entry = layers.get(str(layer_idx))
    if not isinstance(entry, dict):
        raise ValueError(f"I002 layer-mean stats has no layers[{layer_idx!r}] entry.")
    return entry


def _i002_layer_mean_vector(entry: dict[str, Any], hidden_size: int) -> torch.Tensor:
    if "layer_mean" not in entry:
        raise ValueError("I002 layer-mean stats entry must contain layer_mean.")
    raw_value = entry["layer_mean"]
    if isinstance(raw_value, torch.Tensor):
        if raw_value.device.type == "meta":
            raise ValueError("I002 layer-mean stats layer_mean is a meta tensor.")
        value = raw_value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    else:
        value = torch.tensor(raw_value, dtype=torch.float32, device="cpu").reshape(-1)
    if value.numel() != hidden_size:
        raise ValueError(
            f"I002 layer-mean stats layer_mean has {value.numel()} values; "
            f"expected hidden_size={hidden_size}."
        )
    return value.contiguous()


def _i002_layer_mean_token_count(entry: dict[str, Any]) -> int:
    if "token_count" not in entry:
        raise ValueError("I002 layer-mean stats entry must contain token_count.")
    value = entry["token_count"]
    if isinstance(value, torch.Tensor):
        value = int(value.detach().cpu().item())
    else:
        value = int(value)
    if value <= 0:
        raise ValueError("I002 layer-mean stats token_count must be > 0.")
    return value


def _validate_i002_layer_mean_metadata(
    payload: dict[str, Any],
    expected_role: str | None,
    token_count: int,
    expected_model_state_sha256: str | None = None,
) -> None:
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("I002 layer-mean stats must contain dictionary metadata.")
    method = metadata.get("method")
    if method != _I002_LAYER_MEAN_METHOD:
        raise ValueError(
            "I002 layer-mean stats metadata method must be "
            f"{_I002_LAYER_MEAN_METHOD!r}, got {method!r}."
        )
    role = metadata.get("role")
    if expected_role is not None and role != expected_role:
        raise ValueError(f"I002 layer-mean stats role must be {expected_role!r}, got {role!r}.")
    digest = metadata.get("ordered_token_batch_digest")
    if token_count != _I002_LAYER_MEAN_TOKEN_COUNT:
        raise ValueError(
            f"I002 layer-mean stats token_count must be {_I002_LAYER_MEAN_TOKEN_COUNT}, got {token_count}."
        )
    model_config = str(metadata.get("model_config", ""))
    if not model_config:
        raise ValueError("I002 layer-mean stats metadata missing model_config.")
    if expected_role is not None:
        role_tag = f"i002_{expected_role.lower()}_"
        if role_tag not in model_config:
            raise ValueError(
                f"I002 layer-mean stats model_config must contain {role_tag!r}, got {model_config!r}."
            )
    dataset_root = str(metadata.get("dataset_root", ""))
    portable_dataset_root = _i002_portable_dataset_path(dataset_root)
    if portable_dataset_root not in _I002_ALLOWED_DATASET_ROOTS:
        raise ValueError(f"I002 layer-mean stats dataset_root is not canonical: {dataset_root!r}.")
    tokenizer_path = str(metadata.get("tokenizer_path", ""))
    if _i002_tokenizer_identity(tokenizer_path) not in _I002_ALLOWED_TOKENIZER_PATHS:
        raise ValueError(f"I002 layer-mean stats tokenizer_path is not canonical: {tokenizer_path!r}.")
    data_files = metadata.get("data_files")
    if isinstance(data_files, str):
        data_files = [data_files]
    if not isinstance(data_files, (list, tuple)):
        raise ValueError(f"I002 layer-mean stats data_files are not canonical: {data_files!r}.")
    data_files = [str(path) for path in data_files]
    d003_contract = (
        digest == _I002_D003_TOKEN_BATCH_DIGEST
        and portable_dataset_root == _I002_D003_DATASET_ROOT
        and tuple(_i002_portable_dataset_path(path) for path in data_files)
        == _I002_D003_TRAIN_FILES
    )
    if not d003_contract:
        raise ValueError(
            "I002 layer-mean stats data_files/digest do not match a supported "
            "D003 group-shuffled contract."
        )
    model_state_sha256 = str(metadata.get("model_state_sha256", ""))
    if (
        len(model_state_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in model_state_sha256)
        or model_state_sha256 == "0" * 64
    ):
        raise ValueError("I002 layer-mean stats model_state_sha256 must be a nonzero lowercase SHA256.")
    if expected_model_state_sha256 is not None and model_state_sha256 != expected_model_state_sha256:
        raise ValueError(
            "I002 layer-mean stats model_state_sha256 does not match the expected "
            "initialized model checksum."
        )
    code_commit = str(metadata.get("code_commit", ""))
    if (
        len(code_commit) < 7
        or len(code_commit) > 64
        or any(ch not in "0123456789abcdef" for ch in code_commit.lower())
    ):
        raise ValueError("I002 layer-mean stats code_commit must be a recorded git hex commit.")
    config_content_sha256 = str(metadata.get("config_content_sha256", ""))
    if (
        len(config_content_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in config_content_sha256)
        or config_content_sha256 == "0" * 64
    ):
        raise ValueError("I002 layer-mean stats config_content_sha256 must be a nonzero lowercase SHA256.")
    if os.path.exists(model_config):
        with open(model_config, "rb") as f:
            actual_config_hash = hashlib.sha256(f.read()).hexdigest()
        if config_content_sha256 != actual_config_hash:
            raise ValueError("I002 layer-mean stats config_content_sha256 does not match model_config.")
    if str(metadata.get("mean_dtype", "")) != _I002_LAYER_MEAN_DTYPE:
        raise ValueError(f"I002 layer-mean stats mean_dtype must be {_I002_LAYER_MEAN_DTYPE}.")
    compute_time_sec = float(metadata.get("compute_time_sec", 0.0))
    if compute_time_sec <= 0.0:
        raise ValueError("I002 layer-mean stats compute_time_sec must be > 0 from materialization.")
    if int(metadata.get("seq_len", -1)) != 4096:
        raise ValueError("I002 layer-mean stats metadata seq_len must be 4096.")
    if int(metadata.get("seed", -1)) != 42:
        raise ValueError("I002 layer-mean stats metadata seed must be 42.")
    expected_grad_accum = 6
    if int(metadata.get("grad_accum", -1)) != expected_grad_accum:
        raise ValueError(f"I002 layer-mean stats metadata grad_accum must be {expected_grad_accum}.")


def load_layer_mean_stats(
    geo_router: GeometricPowerRouter,
    stats_path: str,
    layer_idx: int,
    expected_role: str | None = None,
    expected_model_state_sha256: str | None = None,
) -> None:
    """Load fixed offline mean vectors for I002 R1/R2 layer-mean routing."""
    if not (
        getattr(geo_router, "layer_mean_center", False)
        or getattr(geo_router, "projection_mean", False)
    ):
        raise ValueError(
            "load_layer_mean_stats requires route_space='layer_mean' or "
            "route_space='projection_mean'."
        )
    if not stats_path:
        raise ValueError("layer-mean route spaces require a stats file path.")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"layer-mean stats file does not exist: {stats_path}")

    t0 = time.perf_counter()
    payload = torch.load(stats_path, map_location="cpu")
    entry = _i002_layer_mean_entry(payload, int(layer_idx))
    expected_dim = geo_router.hidden_size
    mean_l = _i002_layer_mean_vector(entry, int(expected_dim))
    token_count = _i002_layer_mean_token_count(entry)
    _validate_i002_layer_mean_metadata(
        payload,
        expected_role,
        token_count,
        expected_model_state_sha256=expected_model_state_sha256,
    )
    if not torch.isfinite(mean_l).all():
        raise ValueError("layer-mean stats contain non-finite values.")
    entry_mean_dtype = str(entry.get("mean_dtype", payload.get("metadata", {}).get("mean_dtype", "")))
    if entry_mean_dtype != _I002_LAYER_MEAN_DTYPE:
        raise ValueError(f"layer-mean stats entry mean_dtype must be {_I002_LAYER_MEAN_DTYPE}.")

    geo_router._layer_mean_l_cpu = mean_l.clone()
    geo_router._layer_mean_token_count_cpu = int(token_count)
    geo_router._layer_mean_load_time_sec_cpu = float(time.perf_counter() - t0)
    geo_router._materialize_layer_mean_stats_from_cache()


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
    route_input: torch.Tensor | None = None,
    proj_weight: torch.Tensor | None = None,
    learned_scores: torch.Tensor | None = None,
    mix_geometry_weight: float | None = None,
    mix_learned_weight: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Geometric power-router MoE forward.

    Routing decision + gate are computed here (cosine power-argmax by default,
    or an explicit geometry/learned score mix when requested); the expert MLPs
    are dispatched through ``moe.c_fc`` / ``moe.c_proj`` via the fused
    ``moe_general_routing_inputs`` kernel (the same path
    :func:`forward_moe_with_bias` uses).

    ``route_input`` is required ONLY for the ``attn_proj`` route space when
    ``attn_proj_input == 'attn'`` (the post-attn_norm attention input that ``P``
    is applied to). For ``hidden`` / ``projection`` / ``meancenter`` /
    ``layer_mean`` — and for ``attn_proj`` with ``attn_proj_input == 'moe'`` — it
    is ignored (routing is derived from ``hidden_states`` / ``flat``).

    ``proj_weight`` is required ONLY for the ``attn_proj`` route space: the live
    attention projection weight ``W_{Q,K,V}`` of shape ``(r, hidden_size)`` from
    this block's attention module, used as the routing matrix ``P``
    (``z = normalize(src @ Pᵀ)``, ``mu = normalize(xbar @ Pᵀ)``). When
    ``geo_router.attn_proj_detach`` is True (AGV, default) it is ``detach()``-ed
    here so routing carries NO gradient into attention; when False (AGVG) it is
    used grad-attached so the gate trains ``W_V`` from both the token and centroid
    sides. The caller reads it fresh each forward (block-wrapped FSDP keeps it
    unsharded mid-block); the router holds no reference to it. Ignored in every
    other route space.

    ``update_side_state`` (default True) controls whether this micro-batch is
    folded into the per-step Lloyd/QB accumulators via ``geo_router.accumulate``.
    A diagnostic probe forward (e.g. the fixed validation-anchor PES probe) sets
    it False so the read-only probe does NOT corrupt the centroid/bias
    accumulators or the live ``override_rate`` buffer; the probe still gets a
    fresh per-batch override via ``lb_metrics['_override_rate']``.

    ``learned_scores`` plus ``mix_geometry_weight`` / ``mix_learned_weight`` are
    used only for the I002 linear geometry/learned mix. They must all be set
    together. The mixed base score is
    ``geometry_weight * affinity + learned_weight * learned_scores``; the
    geometric QB bias remains an extra load-balancing term for selection.

    Returns ``(output, lb_metrics)`` where ``lb_metrics`` carries ``_f_k``
    (DP-global token fraction per expert, for the block's EMA/maxvio buffers),
    ``_scores`` (softmax(affinity), for the persistence/RV diagnostics) and
    ``_override_rate`` (this batch's bias-flip fraction; consumed by both the
    live read-out and the diagnostic probe).
    """
    original_shape = hidden_states.shape
    flat = hidden_states.view(-1, moe.hidden_size)          # (T, d), grad-attached
    T = flat.size(0)
    E = moe.num_experts
    K = moe.top_k

    # We compute three quantities, per ``route_space``:
    #   * ``c`` (T, d): the RAW HIDDEN-space unit token direction that the centroid
    #     EMA ``xbar`` tracks. It is what gets folded into the barycenter via
    #     ``accumulate`` (always R^{hidden}).
    #   * ``z`` (T, r): the routing-space QUERY the affinity is measured on.
    #   * ``mu`` (E, r): the routing-space CENTROID the affinity is measured
    #     against.
    # Per route space:
    #   * "meancenter": route on the POST-gamma MoE input ``x`` (``flat``),
    #     mean-shifted over the feature dim then L2-normalized. Router and experts
    #     share the same input tensor; only the router applies mean-center before
    #     the unit-sphere cosine. Zero new params (no W). ``c == z``, ``mu`` is
    #     the centroid buffer directly (R^{hidden}).
    #   * "layer_mean": route on ``flat - mean_l`` using one hidden-size buffer
    #     shared by all tokens in this MoE layer; experts still consume ``flat``.
    #   * "standardization": route on ``(flat - mean_l)/(std_l+1e-5)`` using
    #     one hidden-size mean buffer and one hidden-size std buffer shared by
    #     the layer; experts still consume ``flat``.
    #   * "projection": RAW-space centroids re-projected through the CURRENT W.
    #     ``c = normalize(x)`` (R^{hidden}, the barycenter source),
    #     ``z = normalize(W x)`` (R^r, the query), and
    #     ``mu = normalize(W xbar)`` (R^r, the centroid buffer ``xbar`` pushed
    #     through the SAME live W). Both ``z`` AND ``mu`` carry gradient to ``W``,
    #     and there is no lag between a fast W and the slow EMA ``xbar`` because
    #     ``xbar`` is re-projected every step rather than EMA'd in the projected
    #     space. (``normalize(W x) == normalize(W c)``: the per-token norm is a
    #     positive scalar that cancels under the L2-normalize, so the query is
    #     computed straight from ``flat``.)
    #   * "hidden" / "feature_weighted": route on ``normalize(x)`` in R^{hidden}
    #     (original); ``c == z``, ``mu`` is the centroid buffer directly.
    # ``z``/``mu`` are grad-attached (through ``route_input``/``flat``, and ``W``
    # when projected); ``centroids``/``xbar`` is a buffer (no grad — only W carries
    # grad on the centroid side). The score is cosine on the unit hypersphere
    # (both sides L2-normalized — paper Eq. 7), measured in the routing space.
    # fp32 for a stable cosine / quantile.
    if geo_router.mean_center:
        r = flat - flat.mean(dim=-1, keepdim=True)         # (T, d) post-gamma MoE input x, mean-shifted
        c = F.normalize(r.float(), dim=-1)                  # (T, d) unit hypersphere
        z = c                                               # route space == centroid space
        mu = geo_router.centroids.float()                   # (E, d) buffer, no grad
    elif geo_router.layer_mean_center:
        mean_l = geo_router.layer_mean.to(device=flat.device, dtype=flat.dtype)
        r = flat - mean_l.unsqueeze(0)                      # (T, d), shared layer mean vector
        c = F.normalize(r.float(), dim=-1)                  # (T, d) unit hypersphere
        z = c                                               # route space == centroid space
        mu = geo_router.centroids.float()                   # (E, d) buffer, no grad
    elif geo_router.standardization:
        mean_l = geo_router.layer_mean.to(device=flat.device, dtype=flat.dtype)
        std_l = geo_router.layer_std.to(device=flat.device, dtype=flat.dtype)
        valid_std = bool(torch.isfinite(std_l).all().item()) and bool((std_l > 0).all().item())
        default_stats = bool((mean_l == 0).all().item()) and bool((std_l == 1).all().item())
        if not valid_std or default_stats:
            raise RuntimeError(
                "route_space='standardization' requires fixed offline layer_mean "
                "and layer_std buffers before training."
            )
        r = (flat - mean_l.unsqueeze(0)) / (std_l.unsqueeze(0) + 1e-5)
        if not torch.isfinite(r).all():
            raise RuntimeError(
                "route_space='standardization' produced non-finite routing features."
            )
        c = F.normalize(r.float(), dim=-1)                  # (T, d) unit hypersphere
        z = c                                               # route space == centroid space
        mu = geo_router.centroids.float()                   # (E, d) buffer, no grad
    elif geo_router.attn_proj:
        # Frozen attention projection P = detach(W_{Q,K,V}) as the routing matrix.
        # Same raw-space-centroid scheme as the learnable "projection" branch,
        # but P is detached (no routing gradient into attention) and the routing
        # query is read from the chosen residual-stream tensor ``src``:
        #   * attn_proj_input == "moe":  src = flat (post-mlp_norm MoE input; the
        #     SAME token the experts consume — drop-in analogue of "projection").
        #   * attn_proj_input == "attn": src = route_input (post-attn_norm
        #     attention input, what W_V was trained on) — routing SELECTION only;
        #     experts still consume ``flat`` via moe_general_routing_inputs below.
        # ``c`` (the barycenter source the centroid EMA tracks) is the raw unit
        # token of ``src`` (R^{hidden}); ``mu = normalize(P xbar)`` re-projects the
        # raw centroid buffer through the SAME P each forward (lag-free). Grad
        # flows through ``z``/``mu`` into ``src`` only (P is detached); xbar/bias
        # stay non-grad buffers.
        if proj_weight is None:
            raise ValueError(
                "geometric_moe_forward: route_space='attn_proj' requires "
                "`proj_weight` (the block's attention W_{Q,K,V}); got None."
            )
        if geo_router.attn_proj_input == "attn":
            if route_input is None:
                raise ValueError(
                    "geometric_moe_forward: attn_proj_input='attn' requires "
                    "`route_input` (the post-attn_norm attention input); got None."
                )
            src = route_input.reshape(-1, route_input.shape[-1])   # (T, d) attn input, grad-attached
        else:
            src = flat                                             # (T, d) MoE input, grad-attached
        # ``attn_proj_detach`` (AGV, default True): freeze P so routing carries NO
        # gradient into attention. False (AGVG): let the differentiable gate train
        # W_V from BOTH the token side (z) and the centroid side (mu), AGP-style,
        # while attention's own gradient keeps W_V anchored (cosine strips scale,
        # so routing only ROTATES the metric PᵀP; under Muon the routing grad is
        # summed with the attention grad before orthonormalization, bounding its
        # effective step).
        P = proj_weight.detach() if geo_router.attn_proj_detach else proj_weight
        # Project in the ACTIVATION dtype and upcast only the small (T, r)/(E, r)
        # results — NEVER the full (T, hidden) activation. A naive
        # ``src.float() @ P.t()`` upcasts the activation to fp32 first, allocating
        # a (T, hidden) fp32 temporary per layer (hundreds of MB at T=batch*seq);
        # AGP avoids this by projecting in bf16 then upcasting the small result,
        # and so do we. This matters doubly for AGVG, where the matmul's backward
        # would otherwise retain that fp32 activation to compute dW_V.
        Pw = P.to(src.dtype)                                # (r, d) activation dtype (small: r*d)
        c = F.normalize(src.float(), dim=-1)                # (T, d) fp32 raw unit token (barycenter src)
        z = F.normalize((src @ Pw.t()).float(), dim=-1)     # (T, r)  query  = normalize(P src)
        cen = geo_router.centroids.to(src.dtype)            # (E, d) match Pw dtype for the matmul
        mu = F.normalize((cen @ Pw.t()).float(), dim=-1)    # (E, r)  centroid = normalize(P xbar)
    elif getattr(geo_router, "projection_true_mean", False):
        if geo_router.proj is None:
            raise RuntimeError("route_space='projection_true_mean' requires a projection.")
        mean_l = geo_router.layer_mean.to(device=flat.device, dtype=flat.dtype)
        r = flat - mean_l.unsqueeze(0)                      # (T, d), shared true layer mean first
        c = F.normalize(r.float(), dim=-1)                  # (T, d) barycenter source after true mean
        z = F.normalize(geo_router.proj(r).float(), dim=-1) # (T, r) query = normalize(W (x - mean_l))
        cen = geo_router.centroids.to(flat.dtype)
        mu = F.normalize(geo_router.proj(cen).float(), dim=-1)
    elif getattr(geo_router, "projection_mean", False):
        if geo_router.proj is None:
            raise RuntimeError("route_space='projection_mean' requires a projection.")
        mean_x = geo_router.layer_mean.to(device=flat.device, dtype=flat.dtype)
        mean_y = geo_router.proj(mean_x.unsqueeze(0)).squeeze(0)
        y = geo_router.proj(flat)                            # (T, r), project first
        r = y - mean_y.unsqueeze(0)                           # (T, r), subtract live projection-space mean
        c = F.normalize(r.float(), dim=-1)                    # (T, r), centroid EMA source in projection space
        z = c
        mu = geo_router.centroids.float()                     # (E, r), projection-space centroids
    elif geo_router.proj is not None:
        c = F.normalize(flat.float(), dim=-1)               # (T, d) raw unit token (barycenter src)
        z = F.normalize(geo_router.proj(flat).float(), dim=-1)   # (T, r)  query  = normalize(W x), grad via W
        cen = geo_router.centroids.to(flat.dtype)           # (E, d) raw centroids xbar, match proj dtype
        mu = F.normalize(geo_router.proj(cen).float(), dim=-1)   # (E, r)  centroid = normalize(W xbar), live W (grad)
    else:
        raw_hidden = flat.float()
        z = F.normalize(raw_hidden, dim=-1)                 # (T, d) cosine query
        if geo_router.online_kmeans_paper:
            c = raw_hidden                                  # (T, d) raw centroid observation
            mu = F.normalize(geo_router.centroids.float(), dim=-1)
        else:
            c = z
            mu = geo_router.centroids.float()               # (E, d) buffer, no grad

    if geo_router.feature_weighted:
        # Per-feature-weighted score: the FULL weighted squared distance in each
        # expert's diagonal metric D_j = diag(w_{.j}) (§3.4), NOT bare cosine.
        #   S_ij = -sum_q w_qj (z_iq - mu_jq)^2
        #        = 2 sum_q w_qj z_iq mu_jq  -  sum_q w_qj z_iq^2  -  sum_q w_qj mu_jq^2.
        # Once the metric is per-expert the token- and expert-norm terms no longer
        # cancel across experts (as they do for unit-norm z, mu in plain cosine
        # routing), so BOTH are kept for cross-expert comparability. ``w`` is a
        # buffer-derived constant (no grad); gradient flows through ``z`` exactly
        # as in the cosine path. ``affinity`` then carries S, and every downstream
        # consumer (selection, gate, QB bias, override, _scores) uses it unchanged.
        w = geo_router._feature_weights()                   # (E, d), mean-1 per expert
        cross = z @ (w * mu).t()                            # (T, E)  sum_q w_qj z_iq mu_jq
        tok_norm = (z * z) @ w.t()                          # (T, E)  sum_q w_qj z_iq^2
        exp_norm = (w * mu * mu).sum(-1)                    # (E,)    sum_q w_qj mu_jq^2
        affinity = 2.0 * cross - tok_norm - exp_norm.unsqueeze(0)   # (T, E) = S
    else:
        affinity = z @ mu.t()                               # (T, E) cosine

    use_score_mix = learned_scores is not None or mix_geometry_weight is not None or mix_learned_weight is not None
    if use_score_mix:
        if learned_scores is None or mix_geometry_weight is None or mix_learned_weight is None:
            raise ValueError(
                "learned_scores, mix_geometry_weight, and mix_learned_weight must be set together."
            )
        if learned_scores.shape != affinity.shape:
            raise ValueError(
                f"learned_scores shape {tuple(learned_scores.shape)} must match "
                f"affinity shape {tuple(affinity.shape)}."
            )
        geometry_weight = torch.as_tensor(mix_geometry_weight, device=affinity.device, dtype=affinity.dtype)
        learned_weight = torch.as_tensor(mix_learned_weight, device=affinity.device, dtype=affinity.dtype)
        if bool((geometry_weight < 0.0).any().item()) or bool((learned_weight < 0.0).any().item()):
            raise ValueError("mix weights must be non-negative.")
        weight_sum = geometry_weight + learned_weight
        if bool((weight_sum - 1.0).abs().max().item() > 1e-6):
            raise ValueError(
                "mix weights must sum to 1, got "
                f"geometry={float(geometry_weight.detach().mean().item())}, "
                f"learned={float(learned_weight.detach().mean().item())}."
            )
        learned_scores = learned_scores.to(device=affinity.device, dtype=affinity.dtype)
        base_score = geometry_weight * affinity + learned_weight * learned_scores
    else:
        geometry_weight = 1.0
        learned_weight = 0.0
        base_score = affinity

    # Power-argmax selection uses detached ``base_score + bias``. Online K-means
    # paper mode keeps that raw biased cosine scale; copied modes divide by their
    # positive gate temperature, which leaves the selected Top-K unchanged.
    selection_score = base_score.detach() + geo_router.bias.float().unsqueeze(0)
    score = (
        selection_score
        if geo_router.online_kmeans_paper
        else selection_score / geo_router.gate_temp
    )
    topk_idx = score.topk(K, dim=-1).indices                # (T, K)
    selected_mask = torch.zeros_like(base_score, dtype=torch.bool)
    selected_mask.scatter_(1, topk_idx, True)

    # Forward gains exclude the selection-only bias. Online K-means paper mode
    # applies untempered Softmax to the selected-mask scores; copied modes retain
    # their temperature-scaled Sigmoid or full-expert Softmax behavior.
    if geo_router.gate_type == "sigmoid":
        # Independent sigmoid at the selected top-k; NO renormalization
        # (non-convex mixture). Matches the QB sigmoid recipe in
        # forward_moe_with_logit_bias_sigmoid, with cosine affinity as the logit.
        topk_gate = torch.sigmoid(base_score.gather(1, topk_idx) / geo_router.gate_temp)  # (T, K)
    elif geo_router.online_kmeans_paper:
        selected_logits = base_score.masked_fill(~selected_mask, float("-inf"))
        gate_all = torch.softmax(selected_logits, dim=-1)
        topk_gate = gate_all.gather(1, topk_idx)
    else:
        # softmax over all experts, gather top-k, renormalize to sum 1
        # (sonicmoe / DeepSeek convention).
        gate_all = torch.softmax(base_score / geo_router.gate_temp, dim=-1)   # (T, E)
        topk_gate = gate_all.gather(1, topk_idx)                            # (T, K)
        topk_gate = topk_gate / topk_gate.sum(-1, keepdim=True).clamp_min(1e-9)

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
        # DP-global token fraction per expert (sum_e f_k == K), used by the
        # block to update ema_load / cumulative_expert_counts / maxvio.
        lb_metrics["_f_k"] = _global_f_k_from_local_indices(expert_indices, E, K)
        # softmax(base_score) for RV consumers (the QB selection bias is not
        # added here).
        lb_metrics["_scores"] = torch.softmax(base_score, dim=-1).detach()
        # ``_logits`` exposes the detached biased selection score so diagnostic
        # Top-K reconstruction includes the balancing bias. Online K-means paper
        # mode reports raw ``affinity + bias``; copied modes report the same score
        # divided by their gate temperature. ``score`` is otherwise unused by the
        # live training path.
        lb_metrics["_logits"] = score
        # Bias-flip override_rate (handout §6): fraction of each token's k slots
        # the QB selection bias (``+ bias``) flips vs the raw-cosine top-k.
        # Derived here (cheap) so BOTH the live read-out and a side-effect-free
        # diagnostic probe can consume it without depending on the side-state
        # accumulation below. ``topk_idx`` is the actual (biased) selection.
        base_det = base_score.detach()
        raw_idx = base_det.topk(K, dim=-1).indices
        sel_memb = selected_mask
        raw_memb = torch.zeros_like(sel_memb)
        raw_memb.scatter_(1, raw_idx, True)
        override_val = (sel_memb & ~raw_memb).sum(1).float().div_(float(K)).mean()
        lb_metrics["_override_rate"] = override_val
        if use_score_mix:
            lb_metrics["_geometry_weight"] = geometry_weight.detach()
            lb_metrics["_learned_weight"] = learned_weight.detach()
            lb_metrics["_geometry_scores"] = affinity.detach()
            lb_metrics["_learned_scores"] = learned_scores.detach()
        if training and update_side_state:
            # The centroid EMA tracks the RAW hidden representation ``c`` (== ``z``
            # except in the projection route space, where ``c`` is the raw unit
            # token and ``z`` is its projection); the barycenter / ``xbar`` lives
            # in R^{hidden}.
            geo_router.accumulate(
                c.detach(), base_det, topk_idx, override_rate=override_val
            )

    return output, lb_metrics
