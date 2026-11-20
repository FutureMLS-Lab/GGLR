
import warnings

from transformers.configuration_utils import PretrainedConfig


class MoETransformerConfig(PretrainedConfig):

    model_type = 'moe_transformer'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        num_heads: int = 32,
        num_kv_heads: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        window_size: int | None = None,
        rope_theta: float | None = 10000.,
        max_position_embeddings: int = 2048,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        initializer_range: float = 0.02,
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        vocab_size: int = 32000,

        use_output_gate: bool = False,
        gate_fn: str = 'sigmoid',
        gate_logit_normalizer: int = 16,

        use_l2_softmax: bool = False,

        # MoE specific parameters
        num_dense_layers: int = 0,
        num_experts: int = 8,
        num_experts_per_tok: int = 2,
        moe_intermediate_size: int | None = None,
        moe_hidden_ratio: int | None = 4,
        moe_activation: str = "swiglu",
        moe_add_bias: bool = False,
        moe_std: float = 0.02,
        # === Alternative MoE architecture: Geometric Power-Router ===
        # When True, MoE layers replace the gradient-trained softmax router with
        # the centroidal-power-diagram router from geometric_power_router_handout.md.
        # Routing is balanced (equal-mass) clustering on the unit hypersphere:
        #   * route each token to the nearest of E expert CENTROIDS by cosine
        #     similarity (centroids are buffers, EMA barycenters / Lloyd step --
        #     NOT gradient-trained);
        #   * equal load is enforced by an additive per-expert BIAS = the OT dual
        #     potential, solved per optimizer step by Quantile Balancing
        #     (kexue.fm/11619), reusing the existing ``quantile_bias_update``;
        #   * selection is ``argmax_e (<z,mu_e> + b_e)``; combine weights come
        #     from ``softmax(<z,mu>/tau)`` over the top-k, renormalized to 1.
        # This codebase's variant routes on ``z = normalize(x)`` directly when
        # ``geo_router_proj_dim`` is None (centroids in R^{hidden_size}), or on
        # ``z = normalize(W x)`` in R^{r} when a learnable low-rank routing
        # projection W is enabled (X-MoE). With the projection the centroids are
        # kept in the RAW hidden space and re-projected through the CURRENT W each
        # forward (``mu = normalize(W xbar)``), so the token and centroid never
        # lag W. The gate is still differentiable, so task gradient reaches the
        # residual stream (and W, from both the token and the centroid side)
        # through it; the gradient-trained softmax router is frozen (unused)
        # on these layers.
        # Side-state (bias + centroids) is updated POST optimizer-step from
        # micro-batch-accumulated, DP-all-reduced statistics (handout §7).
        moe_geometric_router: bool = False,
        # I002 extension-only ablation. When True, skip the post-empty
        # GeometricPowerRouter buffer reset that repaired E011, while keeping
        # every other model/data/training behavior unchanged.
        i002_disable_geo_router_reinit_after_to_empty: bool = False,
        # Restrict the geometric router to a SUBSET of MoE layers (per-layer
        # heterogeneous routing). Only meaningful when ``moe_geometric_router``
        # is True:
        #   * None (default) -> EVERY MoE layer uses the geometric router
        #     (the original, all-layers behavior; backward compatible).
        #   * list[int]      -> ONLY the listed layer indices (absolute
        #     ``layer_idx``, counting dense layers) use the geometric router;
        #     all other MoE layers fall back to the normal gradient-trained
        #     softmax router with the configured ``aux_loss_type`` (switch /
        #     loss_free / lyapunov / ...). Geometric layers carry NO aux-loss
        #     state (no ``expert_bias`` / lyapunov queue); balance there comes
        #     from the geometric router's own QB bias buffer, updated post
        #     optimizer-step. Example: ``[0]`` makes only the FIRST MoE layer
        #     geometric (when ``num_dense_layers=0`` the first MoE layer is
        #     ``layer_idx=0``).
        moe_geometric_router_layers: list | None = None,
        # Convenience flag for INTERLEAVED geometric/functional routing. When
        # True (and ``moe_geometric_router`` is True), the geometric router is
        # placed on ALTERNATING MoE layers — the first MoE layer
        # (``layer_idx == num_dense_layers``) is geometric, the next is
        # functional, and so on — by auto-deriving ``moe_geometric_router_layers``
        # as the even-offset MoE layers ``[num_dense_layers, num_dense_layers+2,
        # ...]``. This scales the pattern with depth without hand-listing
        # indices. Mutually exclusive with an explicit
        # ``moe_geometric_router_layers`` (set one or the other). The functional
        # (non-geometric) layers fall back to the normal gradient-trained softmax
        # router with the configured ``aux_loss_type`` exactly as in the explicit
        # subset case. To put the FUNCTIONAL layer first instead, pass an explicit
        # ``moe_geometric_router_layers`` of the odd-offset indices.
        moe_geometric_router_interleave: bool = False,
        # Gate (combine-weight) family for the geometric router:
        #   * "softmax" - softmax(<z,mu>/tau) over all experts, gather top-k,
        #     renormalize to sum 1 (convex mixture; sonicmoe/DeepSeek convention).
        #   * "sigmoid" - independent sigmoid(<z,mu>/tau) at the selected top-k,
        #     NO renormalization (non-convex mixture). Matches the Quantile-
        #     Balancing sigmoid recipe (`forward_moe_with_logit_bias_sigmoid`,
        #     Marin grug / kexue.fm/11619). Selection is still the cosine
        #     power-argmax on <z,mu>+bias; only the combine weights differ.
        geo_router_gate_type: str = "softmax",
        # Fixed gate temperature for the geometric router (non-learnable). Cosines
        # live in [-1,1], so an unscaled gate (tau=1) is near-flat; a small tau
        # sharpens the top-k combine weights. When left as ``None`` the default is
        # resolved per gate type: 0.5 for "softmax", 0.1 for "sigmoid" (the
        # independent sigmoids want sharper scaling: cos/0.1 spans logits [-10,10]).
        geo_router_gate_temp: float | None = None,
        # EMA momentum for the Lloyd/barycenter centroid update. High (~0.99) =
        # slow, stable "knowledge regions" (handout §6). eta = 1 - momentum.
        # When the warm-up schedule below is active this is the STEADY-STATE
        # target Y (held for the rest of training after warm-up).
        geo_router_centroid_momentum: float = 0.95,
        # Optional linear WARM-UP schedule for the centroid momentum, analogous
        # to an LR warm-up. When set (not None), the momentum grows linearly from
        # ``geo_router_centroid_momentum_start`` (X) at step 1 to
        # ``geo_router_centroid_momentum`` (Y) at
        # ``geo_router_centroid_momentum_warmup_steps`` (W), then holds at Y for
        # the rest of training. Low momentum early lets the centroids track the
        # fast-moving early geometry; high momentum later yields stable knowledge
        # regions. None (default) disables the schedule -> constant Y, preserving
        # the original behavior and existing geometric-router checkpoints.
        geo_router_centroid_momentum_start: float | None = None,
        # Number of steps W over which the momentum ramps X -> Y (linear); after
        # step W the momentum is pinned at Y. Ignored when the schedule is off
        # (``geo_router_centroid_momentum_start`` is None).
        geo_router_centroid_momentum_warmup_steps: int = 1000,
        # Alternating quantile iterations per optimizer step for the QB bias.
        # 1 = Su's warm-started single step (light anti-overfit damping).
        geo_router_qb_iters: int = 1,
        # Low-rank routing projection W for the geometric router (X-MoE
        # dimension reduction, Chi et al. 2022, https://openreview.net/pdf?id=mWaYC6CZf5),
        # with RAW-space centroids (see ``geo_router_route_space="projection"``).
        #   * None (default) -> NO projection: route on ``normalize(x)`` in
        #     R^{hidden_size} (W = I); centroids live in R^{hidden_size}. This is
        #     the original behavior, kept for backward compatibility with
        #     existing geometric-router checkpoints/configs.
        #   * positive int ``r`` -> route on ``normalize(W x)`` in R^{r} with a
        #     learnable, bias-free ``W in R^{r x hidden_size}`` (paper
        #     ``f_proj(h)=Wh``). The paper uses ``r = N/2`` (16 for N=32 experts;
        #     this is also the default applied when the projection route space is
        #     selected without an explicit value). The centroids are kept in the
        #     RAW R^{hidden_size} space (NOT R^{r}) and re-projected through the
        #     CURRENT W each forward as ``mu = normalize(W xbar)``, so the token
        #     and centroid share one space with no W-vs-EMA lag and W gets gradient
        #     from both sides. The score stays cosine (both sides L2-normalized,
        #     paper Eq. 7) — only the space the cosine is measured in changes.
        #     ``W`` is a plain 2-D weight trained by the main matrix optimizer
        #     (Muon/Pion); it is NOT a ``".router."`` param, so
        #     ``router_use_adamw`` does not govern it. Gate temperature stays
        #     FIXED (``geo_router_gate_temp``), not the paper's learnable tau.
        geo_router_proj_dim: int | None = None,
        # Toggle the low-rank routing projection W on/off independently of
        # ``geo_router_proj_dim`` (so the dimension can stay configured while
        # the projection is flipped for ablations). The projection is active
        # iff this is True AND ``geo_router_proj_dim`` is set; when False the
        # router routes on ``normalize(x)`` in R^{hidden} (W = I) regardless of
        # ``geo_router_proj_dim``. Default True preserves existing proj configs.
        geo_router_use_projection: bool = True,
        # Unified routing-INPUT selector for the geometric router. Picks WHAT the
        # cosine affinity ``<z, mu>`` is measured on (selection / gate / centroid
        # geometry are otherwise identical). One of:
        #   * "hidden"     - route on ``z = normalize(x)`` in R^{hidden_size},
        #     where ``x = u (.) gamma`` is the post-RMSNorm hidden state (the
        #     original no-projection behavior, W = I).
        #   * "projection" - route on ``z = normalize(W x)`` in R^{r}, the
        #     learnable X-MoE low-rank projection (``r = geo_router_proj_dim``,
        #     default 16), but with the centroids kept in the RAW R^{hidden_size}
        #     space and re-projected through the CURRENT W each forward
        #     (``mu = normalize(W xbar)``): the token and centroid never lag W and
        #     W gets gradient from both sides.
        #   * "projection_true_mean" - route on
        #     ``z = normalize(W (x - mean_l))`` using one shared true layer mean
        #     vector per MoE layer, then measure geometry in the same learnable
        #     projected route space as "projection". Experts still consume
        #     original ``x``.
        #   * "projection_mean" - I002 R2. Project first, subtract one shared
        #     projection-space mean, and keep centroids in projection space.
        #     Experts still consume original ``x``.
        #   * "meancenter" - ZERO-parameter mean-centered routing. Route on
        #     ``z = normalize(x - mean_d(x))`` where ``x = u (.) gamma`` is the
        #     POST-gamma MoE input (the same tensor the experts consume) and the
        #     mean is over the feature dim. Mean-subtraction removes the all-ones
        #     component before the unit-sphere cosine; ``gamma`` still shapes the
        #     routing directions. No projection W (mutually exclusive with
        #     "projection"); task gradient from the gate flows through the
        #     mean-subtraction into the MoE input.
        #   * "layer_mean" - route on ``z = normalize(x - mean_l)`` where
        #     ``mean_l`` is one hidden-size vector shared by every token in this
        #     MoE layer. The router buffer starts at zero and can be populated from
        #     an offline layer-mean state dict; experts still consume original ``x``.
        #   * "standardization" - route on
        #     ``z = normalize((x - mean_l) / (std_l + 1e-5))`` where ``mean_l``
        #     and ``std_l`` are hidden-size vectors shared by every token in this
        #     MoE layer. Experts still consume original ``x``.
        #   * "feature_weighted" - PER-FEATURE-WEIGHTED routing (ACMoE-style
        #     inverse-within-dispersion metric), zero new parameters. Route on
        #     ``z = normalize(x)`` in R^{hidden_size} (the same input as
        #     "hidden"), but score each token against each expert in that
        #     expert's diagonal metric ``D_j = diag(w_{.j})`` that up-weights the
        #     dimensions along which expert ``j``'s cluster is TIGHT and
        #     down-weights diffuse ones. The score is the full weighted squared
        #     distance ``S_ij = -sum_q w_qj (z_iq - mu_jq)^2`` (NOT bare cosine):
        #     once the metric is per-expert the token/expert norm terms no longer
        #     cancel, so both are kept for cross-expert comparability. The weights
        #     are the mean-1 inverse of the EMA within-cell variance ``s_hat``,
        #     ``w_qj propto 1/(s_hat_qj + fw_eps)`` (see ``geo_router_fw_eps``),
        #     computed from second moments the routing score already materializes
        #     (essentially free). ``s_hat`` inits to 1 => ``w = 1`` => ``D = I``,
        #     so the router STARTS exactly as plain "hidden" geometric routing and
        #     the whitening fades in as the EMA fills. The dispersion EMA tracks
        #     the centroid momentum (same timescale, incl. its warm-up schedule).
        #     No projection W (mutually exclusive with "projection"); orthogonal
        #     in spirit to the input-space choice but exposed here as a 4th
        #     route space operating on the hidden representation. See
        #     ``geometric_routing_per_feature_weights.md``.
        #   * "attn_proj" - route on ``z = normalize(P x)`` where ``P`` is a
        #     FROZEN (detached) attention projection from THIS block's attention
        #     module — one of ``W_Q`` / ``W_K`` / ``W_V`` selected by
        #     ``geo_router_attn_proj_which``. Same RAW-space-centroid mechanics as
        #     "projection" (``mu = normalize(P xbar)`` recomputed each forward, no
        #     W↔EMA lag), but ``P`` is NOT a freshly-initialized learnable matrix:
        #     it reuses an attention subspace that already has strong training
        #     signal, and the detach means routing never perturbs attention. The
        #     routing dimension ``r`` is the attention projection's output width
        #     (``num_heads*head_dim`` for Q, ``num_kv_heads*head_dim`` for K/V),
        #     NOT ``geo_router_proj_dim`` (no learnable W is created). The token
        #     ``P`` is applied to is chosen by ``geo_router_attn_proj_input``:
        #     "moe" (default) projects the MoE-router input ``flat`` (post-mlp_norm,
        #     the same token the experts consume — the drop-in analogue of
        #     "projection"); "attn" projects the attention INPUT (post-attn_norm
        #     residual, the tensor ``W_V`` was actually trained on), used for
        #     ROUTING SELECTION ONLY — the chosen experts still consume the MoE
        #     input. No new parameters (mutually exclusive with "projection").
        # Default None -> derive from the legacy ``use_projection``/``proj_dim``
        # flags ("projection" iff both set, else "hidden") so existing configs
        # are unchanged. When set explicitly it is authoritative.
        geo_router_route_space: str | None = None,
        # Optional per-layer override for geometric router route spaces. Keys are
        # absolute layer indices; unlisted geometric layers use
        # ``geo_router_route_space``.
        geo_router_route_space_by_layer: dict | None = None,
        # Which frozen attention projection to reuse as ``P`` in the "attn_proj"
        # route space: "Q" (W_Q, r=num_heads*head_dim), "K" or "V"
        # (W_K/W_V, r=num_kv_heads*head_dim). Ignored unless
        # ``geo_router_route_space == 'attn_proj'``.
        geo_router_attn_proj_which: str = "V",
        # Which residual-stream tensor ``P`` is applied to in the "attn_proj"
        # route space: "moe" projects the MoE-router input (post-mlp_norm; routing
        # and experts share the same token), "attn" projects the attention input
        # (post-attn_norm; routing selection only — experts still get the MoE
        # input). Ignored unless ``geo_router_route_space == 'attn_proj'``.
        geo_router_attn_proj_input: str = "moe",
        # Whether ``P`` is frozen in the "attn_proj" route space. True (default,
        # AGV): ``P = detach(W_{Q,K,V})`` so routing carries no gradient into
        # attention. False (AGVG): ``P`` is grad-attached, so the differentiable
        # gate trains ``W_V`` from both the token and centroid sides (AGP-style)
        # while attention's own gradient keeps it anchored. ``W_V`` stays in its
        # existing attention optimizer group; it just receives extra gradient.
        # Ignored unless ``geo_router_route_space == 'attn_proj'``.
        geo_router_attn_proj_detach: bool = True,
        # Variance floor ``eps`` for the "feature_weighted" route space. The
        # per-expert feature weights are ``w_qj = (1/(s_hat_qj+eps)) / mean_q(.)``
        # (mean-1 inverse within-cell variance); ``eps`` keeps the inverse bounded
        # (with unit-norm ``z`` each ``s_hat_qj in [0,1]`` so the unnormalized
        # weight ``1/(s_hat+eps) in [1, 1/eps]``) and sets the maximum whitening
        # aggressiveness (smaller eps => sharper metric). Only used when
        # ``geo_router_route_space == 'feature_weighted'``; ignored otherwise.
        geo_router_fw_eps: float = 1e-4,
        # Torch-saved file containing fixed offline mean vectors for layer-mean
        # route spaces, and fixed ``mean_l``/``std_l`` vectors for standardization.
        geo_router_stats_path: str | None = None,
        geo_router_require_layer_mean_stats: bool = False,
        geo_router_expected_model_state_sha256: str | None = None,
        # Optional score-composition mode for geometric-router layers. Default
        # None keeps pure geometric scoring. "linear_geometry_learned" computes
        # both geometric score and the gradient-trained router score in every
        # selected MoE layer, then linearly changes the base-score mix by
        # MoE-layer index: first MoE layer geometry-only, last MoE layer
        # learned-score-only. The geometric QB bias remains the active
        # load-balancing signal for selection. "learned_alpha_geometry" is I002
        # M1: one learned per-layer scalar alpha mixes geometry with learned logits.
        geo_router_score_mix: str | None = None,
        geo_router_m1_alpha_logit_init: float = 0.0,
        # Re-solve the QB balancing bias against the UPDATED centroids after the
        # Lloyd step (per-step flow: bias -> barycenter -> bias). The QB bias is
        # the OT dual potential for a specific centroid geometry, so once the
        # barycenter step moves the centroids the dual solved beforehand is stale
        # (it balanced the OLD cells); re-solving leaves the (centroids, bias)
        # pair mutually consistent for the next forward. The re-solve stashes the
        # raw per-token ``z`` rows for the step, which is only affordable in the
        # reduced routing space, so it is GATED on the projection being active:
        # it is a real toggle when ``geo_router_use_projection`` + proj_dim are
        # set, and is FORCED OFF (no z stash, no step-3) for full-hidden routing
        # to avoid OOM (~13 GB/step across layers). Without the re-solve the bias
        # still re-balances against the moved centroids one step later via the
        # next forward, a negligible lag under slow EMA momentum. Default OFF
        # (opt-in): defaulting it on would silently enable the re-solve for every
        # projection-enabled geometric config, so only configs that explicitly
        # set it True (e.g. the AGRPS sweep) get it.
        geo_router_resolve_bias_post_centroid: bool = False,
        aux_loss_coef: float = 0.01,
        router_z_loss_coef: float = 0.001,
        aux_loss_decay: bool = False,
        orth_loss_coef: float = 0.0,
        moe_kernel_backend: str = "sonicmoe",
        # Unified auxiliary loss type selector:
        #   "switch"              - standard switch aux loss (default)
        #   "loss_free"           - DeepSeek auxiliary-loss-free load balancing
        #   "loss_free_exploration" - loss-free with uniform exploration
        #   "expert_div"          - expert diversification (RV + orth)
        #   "lyapunov_lb"         - Lyapunov with load-balance constraint
        #   "lyapunov_var"        - Lyapunov with variance constraint
        #   "lyapunov_ce"         - Lyapunov CE: queue on f_k-K/E, surrogate g_bar = f_hat_k
        aux_loss_type: str = "switch",
        # Parameters for loss_free / loss_free_exploration
        loss_free_alpha: float = 0.001,
        # Bias update rule. All lyapunov_* / smebu rules use the PROACTIVE
        # Lyapunov form: advance Q to Q_{t+1} first, then take the bias step
        # using Q_{t+1}. error_k = target - f_k where target = K/E.
        # Options:
        #   "sign"                  -> bias += alpha * sign(error)
        #   "rms_norm"              -> bias += alpha * error / RMS(error)
        #   "lyapunov_sign"         -> Q_{t+1} = (1-beta)*Q_t + beta*sign(error);
        #                              bias += alpha * Q_{t+1}
        #                              (no mean-center: sign(error) is not mean-zero)
        #   "lyapunov_rms_norm"     -> g = error/RMS(error);
        #                              Q_{t+1} = (1-beta)*Q_t + beta*g;
        #                              Q_{t+1} -= mean(Q_{t+1});  (numerical hygiene)
        #                              bias += alpha * Q_{t+1}
        #   "lyapunov_lf_raw"       -> Q_{t+1} = (1-beta)*Q_t + beta*error;
        #                              bias += alpha * Q_{t+1} (no sign/RMS, no mean-center)
        #   "lyapunov_post_rms_norm" -> Q_{t+1} = (1-beta)*Q_t + beta*error;
        #                              Q_{t+1} -= mean(Q_{t+1});  (numerical hygiene)
        #                              bias += alpha * Q_{t+1} / RMS(Q_{t+1})
        #                              (RMS on Q AFTER the EMA, not on g before it)
        #   "lyapunov_rms_norm_wsd" -> Same proactive update as lyapunov_rms_norm, but
        #                              alpha and beta track the WSD learning-rate
        #                              schedule (see `loss_free_alpha_lr_ratio`,
        #                              `loss_free_beta_lr_ratio`). In that case
        #                              `loss_free_alpha` / `loss_free_lyapunov_beta`
        #                              are ignored at update time.
        #   "lyapunov_post_rms_norm_wsd" -> Same proactive update as
        #                              lyapunov_post_rms_norm, but alpha follows the
        #                              LR's WSD schedule directly:
        #                                alpha = peak_lr during warmup and stable
        #                                alpha = peak_lr * (min_lr_factor + (1-min_lr_factor)*decay_mult)
        #                                during decay (matches the LR with floor).
        #                              `beta` stays fixed at `loss_free_lyapunov_beta`
        #                              (NOT scheduled). `loss_free_alpha` is ignored.
        #   "lyapunov_post_tanh"    -> g_k_norm = (target - f_k) / target;
        #                              Q_{t+1} = (1-beta)*Q_t + beta*g_k_norm;
        #                              Q_{t+1} -= mean(Q_{t+1});
        #                              bias += alpha * tanh(gamma * Q_{t+1}).
        #                              Uses `loss_free_alpha` for alpha,
        #                              `loss_free_lyapunov_beta` for the EMA factor
        #                              (weight on the new value), and
        #                              `loss_free_smebu_gamma` for the tanh slope.
        #   "smebu"                 -> Soft-clamped Momentum Expert Bias Updates
        #                              (Trinity Large), proactive form. Per-step:
        #                                g_k        = (target - f_k) / target,  target = K/E
        #                                g_tilde_k  = tanh(gamma * g_k)
        #                                g_tilde_k -= mean_j g_tilde_j        (mean-center)
        #                                Q_{t+1}    = (1 - beta_smebu)*Q_t + beta_smebu * g_tilde
        #                                bias_k    += alpha * Q_{k,t+1}
        #                              Centering g_tilde before the EMA is equivalent
        #                              to mean-centering Q_{t+1} after it (the EMA of
        #                              mean-zero inputs from Q_0=0 stays mean-zero).
        #                              Uses `loss_free_alpha` for alpha, `loss_free_smebu_beta`
        #                              for the EMA factor (weight on the new value), and
        #                              `loss_free_smebu_gamma` for the tanh slope.
        #
        # Logit-bias Lyapunov variants (Marin grug routing recipe). The
        # FORWARD path for these rules uses ``forward_moe_with_logit_bias_sigmoid``:
        # bias is added to raw router LOGITS (not softmax probs), top-k is
        # taken on the biased logits, and combine weights are sigmoid(z) at
        # the K selected (un-biased) logits -- no softmax over K, no
        # renormalization. The BIAS UPDATE multiplies the per-expert step
        # direction element-wise by the step-averaged Sigmoid Variance
        #     SV_k = mean_i sigma(z_ik + b_k) * (1 - sigma(z_ik + b_k)),
        # which is the derivative of the sigmoid surrogate g_bar_k w.r.t.
        # b_k (see MoE_Logit_Bias_Derivation.md). SV is reduced globally
        # across DP ranks before averaging across micro-batches. The product
        # ``Phi(Q) * SV`` is not mean-zero in general, so the final step is
        # mean-centered to keep the bias mean-free.
        #   "lyapunov_rms_norm_logit"     -> g=error/RMS(error); proactive Q EMA +
        #                                    mean-center; step = alpha * Q * SV;
        #                                    step -= mean(step); bias += step.
        #   "lyapunov_post_rms_norm_logit" -> g=error; proactive Q EMA + mean-center;
        #                                    step = alpha * (Q / RMS(Q)) * SV;
        #                                    step -= mean(step); bias += step.
        #   "smebu_logit"                  -> Same Q as ``smebu`` (uses ``bias_smebu_queue``
        #                                    and `loss_free_smebu_beta` / _gamma);
        #                                    step = alpha * Q * SV; step -= mean(step);
        #                                    bias += step.
        #   "lyapunov_post_tanh_logit"     -> g=(target-f)/target; proactive Q EMA +
        #                                    mean-center; step = alpha * tanh(gamma*Q) * SV;
        #                                    step -= mean(step); bias += step.
        #   "quantile"              -> Quantile Balancing (kexue.fm/archives/11619),
        #                              DeepSeek-V3-flavored: bias is added to
        #                              SOFTMAX PROBABILITIES in the forward, and
        #                              the QB solver consumes those same softmax
        #                              rows ``s = softmax(router_logits)``:
        #                                alpha[i] = Q_{1 - K/E}(s[i,:] + b[:], axis=1)
        #                                b[j]     = -Q_{1 - K/E}(s[:,j] - alpha[:], axis=0)
        #                              At each optimizer step T alternating iters
        #                              are run on rows accumulated over the step
        #                              (current bias used as warm start). The new
        #                              b is averaged across DP ranks, mean-centered
        #                              (no-op for top-k routing, prevents drift),
        #                              then applied. Combine weights for the K
        #                              selected experts: softmax-renormalized to
        #                              sum to 1. Hyperparameter-free:
        #                              `loss_free_alpha` is ignored;
        #                              `loss_free_qb_iters` (default 1) controls T.
        #   "quantile_logit"        -> Same QB algorithm as "quantile", but
        #                              following the blog's original formulation
        #                              and Marin's grug MoE: bias is added on the
        #                              RAW LOGIT scale (``s = router_logits``) in
        #                              both the forward and the solver. Combine
        #                              weights for the K selected experts:
        #                              ``sigmoid(unbiased_logits[selected])`` --
        #                              no softmax over K, no renormalization
        #                              (non-convex mixture per token). The bias
        #                              is mean-centered after each DP sync (same
        #                              as "quantile"; no-op for top-k, prevents drift).
        loss_free_type: str = "rms_norm",
        # Number of alternating quantile iterations per optimizer step for
        # ``loss_free_type`` in {"quantile", "quantile_logit"}. With warm-
        # starting across steps, T=1 (Marin's "stab4_fast") tracks the optimum
        # well. The blog's standalone demo uses T=5 because it re-initializes
        # beta=0 every call.
        loss_free_qb_iters: int = 1,
        # EMA rate beta for the Lyapunov queue Q used by lyapunov_* bias rules
        # (except `lyapunov_rms_norm_wsd`, where beta is derived from the LR schedule).
        # Independent from `lyapunov_beta` (which controls the aux-loss queue).
        loss_free_lyapunov_beta: float = 0.001,
        # Parameters for `loss_free_type="smebu"` only.
        # `loss_free_smebu_beta` is the weight on the new value in the SMEBU EMA
        #   Q <- (1 - beta) Q + beta * g_tilde   (so beta=1.0 disables the buffer).
        # `loss_free_smebu_gamma` is the tanh slope kappa.
        loss_free_smebu_beta: float = 0.5,
        loss_free_smebu_gamma: float = 2.0,
        # Ratios used by `lyapunov_rms_norm_wsd` to derive alpha_max and beta_max from
        # the peak optimizer LR:
        #   alpha_max = loss_free_alpha_lr_ratio * peak_lr
        #   beta_max  = loss_free_beta_lr_ratio  * peak_lr
        # Schedule (matches LR's WSD schedule with one extra wrinkle in warmup):
        #   - First 20% of warmup_steps: alpha = 0.5*alpha_max, beta = 0.5*beta_max (flat).
        #   - Remaining 80% of warmup_steps: linear ramp from 0.5*max -> max.
        #   - Stable phase: alpha = alpha_max, beta = beta_max.
        #   - Decay phase: alpha = alpha_max * m(t), beta = beta_max * m(t), where m(t)
        #     is the LR scheduler's decay multiplier (with min_lr_factor floor).
        loss_free_alpha_lr_ratio: float = 0.85,
        loss_free_beta_lr_ratio: float = 1.4,
        # Parameters for loss_free_exploration
        exploration_lambda: float = 1.0,
        # Parameters for expert_div
        rv_loss_coef: float = 0.01,
        expert_orth_loss_coef: float = 1e-3,
        # Add-on: expert orthogonalization loss as an *additional* auxiliary
        # term that can be enabled alongside any ``aux_loss_type`` other than
        # ``expert_div`` (which already includes it). When True, after the
        # main aux-loss path runs we add
        # ``expert_orth_loss_coef * compute_expert_orth_loss(...)`` to the
        # objective (mean per token over the tokens used; see
        # ``expert_orth_loss_token_sample_size``). Gradients of this term flow only to the MoE
        # expert MLP weights (``c_fc`` / ``c_proj``) -- never to the router
        # (top-k indices are computed under ``no_grad``) or to upstream
        # layers (the hidden state is detached before the expert forward).
        # Intended primary use: stack on top of ``aux_loss_type="loss_free"``.
        enable_expert_orth_loss: bool = False,
        # Per-layer per-step random token subsample size used for the expert
        # orthogonalization add-on. 0 / None / negative / >= N means "use ALL
        # tokens" (mean over the full per-layer token batch). Otherwise we draw
        # a uniform-without-replacement subset of this many tokens; the orth
        # loss is the mean over that subset (unbiased for the full-batch mean).
        # Reduces both activation memory and compute of the second expert
        # forward by a factor of roughly ``N / n``. Sampling is fresh per layer
        # per step.
        expert_orth_loss_token_sample_size: int | None = 4096,
        # If True, wrap the entire orth-loss compute in
        # ``torch.utils.checkpoint`` (recompute the second expert forward in
        # backward to save activation memory). Costs ~1 extra expert forward
        # per slot per layer in backward. With sufficiently small
        # ``expert_orth_loss_token_sample_size`` the savings are unneeded and
        # disabling checkpointing recovers throughput. Default: off.
        expert_orth_loss_use_checkpoint: bool = False,
        # Override aux_loss_type for the last MoE layer only (None = same as aux_loss_type)
        last_layer_aux_loss_type: str | None = None,
        # Parameters for lyapunov_lb / lyapunov_var / lyapunov_ce
        lyapunov_beta: float = 0.001,
        lyapunov_tau: float = 0.1,
        lyapunov_queue_type: str = "cumulative",  # "cumulative" or "ema"
        # lyapunov_ce only: how soft_delta is formed (g_bar_k = mean_i soft_delta_ik)
        #   "weighted"   -> scores * sigmoid((scores - gamma) / tau)
        #   "unweighted" -> sigmoid((scores - gamma) / tau)
        lyapunov_top_k_type: str = "weighted",
        # Isolated auxiliary-loss gradient mode.
        # When True, the differentiable auxiliary loss of each MoE layer is
        # computed from a *detached* copy of the router input, so its gradient
        # is restricted to that layer's own router parameters (``router.weight``
        # and ``router.bias`` if any). No gradient flows to earlier layers,
        # earlier routers, or the layer's pre-norm. The main forward path is
        # unaffected. Applies to all aux types that emit a differentiable
        # aux_loss tensor: switch, lyapunov_lb/var/ce, loss_free_exploration
        # (its switch-style aux), and expert_div (already locally detached;
        # this flag is a no-op for that mode). Orthogonal to
        # ``--optimizer.decouple_aux``: with both on, the aux backward
        # naturally lands grads only on the matching layer's router.
        aux_loss_isolated_router_grad: bool = False,
        # Cosine functional router: the gradient-trained analogue of the
        # geometric power-router. Route the standard (still gradient-trained)
        # softmax/sigmoid router on COSINE logits -- token-normalized input,
        # unit-norm router rows, divided by ``moe_cosine_router_temp`` -- then
        # RE-PROJECT each router row onto the unit sphere AFTER every optimizer
        # step (the manifold retraction; see ``project_cosine_routers``). Unlike
        # the geometric router (whose centroids are no-grad EMA barycenters),
        # the router rows ``r_j`` remain task-gradient-trained; only their
        # magnitude is pinned, so routing is directional and the norm-growth
        # dominance dynamic is removed. Applies to every FUNCTIONAL MoE layer
        # (no-op on layers where the geometric router is active, which bypasses
        # ``moe.router`` entirely). Mutually exclusive with
        # ``moe_geometric_router``.
        moe_cosine_router: bool = False,
        # Gate/selection temperature for the cosine logits. cosines live in
        # [-1, 1] so this division is REQUIRED (an un-tempered softmax/sigmoid
        # over raw cosines is near-flat). Default 0.1 mirrors the AGS sigmoid
        # geometric router (cos in [-1,1] -> logit in [-10,10]).
        moe_cosine_router_temp: float = 0.1,
        # Normalize the token (x -> x/||x||) before the cosine, matching the
        # geometric router's token normalization. When False, route on
        # <x, r_j>/temp directly (unit-norm rows only).
        moe_cosine_router_normalize_token: bool = True,
        # I006 Hybrid V1: run the learned cosine router with a no-grad shadow
        # centroid side state. Forward selection uses the same loss-free expert
        # bias path as the learned cosine baseline; gate weights exclude that
        # bias. Post optimizer-step, after cosine row retraction, router rows
        # are updated by the I006 direct/anchor rule against shadow centroids.
        moe_hybrid_v1_router: bool = False,
        hybrid_v1_lambda: float = 0.05,
        hybrid_v1_update_rule: str = "direct",
        hybrid_v1_centroid_momentum: float = 0.95,
        formal_v1_bias_rule: str = "softmax_bias",
        sign_bias_score_activation: str | None = None,
        sign_bias_gain_normalization: str | None = None,
        # I008: the learned Softmax router owns the only route; centroids affect
        # future router weights only through the post-optimizer update.
        moe_hybrid_v3_router: bool = False,
        hybrid_v3_lambda: float = 0.5,
        hybrid_v3_update_rule: str = "direct",
        hybrid_v3_centroid_momentum: float = 0.99,
        hybrid_v3_score_activation: str = "softmax",
        hybrid_v3_gain_normalization: str = "none",
        # When using Muon, force router params to use AdamW instead of Muon
        router_use_adamw: bool = False,
        # When using Muon, force expert params to use AdamW instead of Muon
        expert_use_adamw: bool = False,
        # Flash Attention 3 (Hopper-optimized)
        use_flash_attn_3: bool = False,
        # Routing-disagreement probe: number of anchor tokens the probe
        # compares across consecutive runs. Stored on the model config so
        # each MoE block can ``register_buffer`` ``_disagreement_prev_topk``
        # with a fixed shape at __init__ time (DCP-checkpointable, FSDP-
        # managed -- matching the style of ``rv_sum_scores`` /
        # ``expert_bias``). Should match the job-config knob
        # ``--metrics.router_health_anchor_tokens``; the trainer overwrites
        # this value before model instantiation when they differ.
        router_health_anchor_tokens: int = 256,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm
        self.window_size = window_size
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.initializer_range = initializer_range
        self.elementwise_affine = elementwise_affine
        self.norm_eps = norm_eps
        self.use_cache = use_cache

        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size

        self.use_output_gate = use_output_gate
        self.gate_fn = gate_fn
        self.gate_logit_normalizer = gate_logit_normalizer

        self.use_l2_softmax = use_l2_softmax

        # MoE specific parameters
        self.num_dense_layers = num_dense_layers
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_hidden_ratio = moe_hidden_ratio
        self.moe_activation = moe_activation
        self.moe_add_bias = moe_add_bias
        self.moe_std = moe_std
        self.moe_geometric_router = moe_geometric_router
        self.i002_disable_geo_router_reinit_after_to_empty = bool(
            i002_disable_geo_router_reinit_after_to_empty
        )
        self.moe_geometric_router_layers = moe_geometric_router_layers
        self.moe_geometric_router_interleave = moe_geometric_router_interleave
        # Derive the alternating allow-list from the interleave convenience flag.
        # Done here so every downstream consumer (block init, validation below,
        # per-layer metrics) sees a concrete ``moe_geometric_router_layers`` list
        # and needs no interleave-specific handling. Geometric on the even-offset
        # MoE layers => the first MoE layer is geometric.
        if moe_geometric_router_interleave:
            if not moe_geometric_router:
                raise ValueError(
                    "`moe_geometric_router_interleave` is only meaningful when "
                    "`moe_geometric_router` is True."
                )
            if moe_geometric_router_layers is not None:
                raise ValueError(
                    "`moe_geometric_router_interleave` and an explicit "
                    "`moe_geometric_router_layers` are mutually exclusive; set one "
                    "or the other (interleave auto-derives the alternating list)."
                )
            self.moe_geometric_router_layers = [
                i
                for i in range(num_dense_layers, num_hidden_layers)
                if (i - num_dense_layers) % 2 == 0
            ]
        self.geo_router_gate_type = geo_router_gate_type
        self.geo_router_gate_temp = geo_router_gate_temp
        self.geo_router_centroid_momentum = geo_router_centroid_momentum
        self.geo_router_centroid_momentum_start = geo_router_centroid_momentum_start
        self.geo_router_centroid_momentum_warmup_steps = geo_router_centroid_momentum_warmup_steps
        self.geo_router_qb_iters = geo_router_qb_iters
        self.geo_router_proj_dim = geo_router_proj_dim
        self.geo_router_use_projection = geo_router_use_projection
        # Resolve the unified routing-input selector. Back-compat: when not
        # explicitly provided, derive it from the legacy use_projection/proj_dim
        # flags so existing configs keep their behavior unchanged.
        if geo_router_route_space is None:
            self.geo_router_route_space = (
                "projection"
                if (geo_router_use_projection and geo_router_proj_dim)
                else "hidden"
            )
        else:
            self.geo_router_route_space = str(geo_router_route_space)
        self.geo_router_route_space_by_layer = None
        if geo_router_route_space_by_layer is not None:
            if not isinstance(geo_router_route_space_by_layer, dict):
                raise ValueError(
                    "`geo_router_route_space_by_layer` must be a dict mapping "
                    f"layer indices to route-space strings, got {geo_router_route_space_by_layer!r}."
                )
            self.geo_router_route_space_by_layer = {}
            for raw_layer_idx, raw_route_space in geo_router_route_space_by_layer.items():
                if isinstance(raw_layer_idx, bool):
                    raise ValueError(
                        "`geo_router_route_space_by_layer` keys must be integer layer "
                        f"indices, got {raw_layer_idx!r}."
                    )
                try:
                    layer_idx = int(raw_layer_idx)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "`geo_router_route_space_by_layer` keys must be integer layer "
                        f"indices, got {raw_layer_idx!r}."
                    ) from exc
                if layer_idx in self.geo_router_route_space_by_layer:
                    raise ValueError(
                        "`geo_router_route_space_by_layer` has duplicate layer index "
                        f"{layer_idx!r} after integer normalization."
                    )
                self.geo_router_route_space_by_layer[layer_idx] = str(raw_route_space)
        # Default the routing dimension r to 16 (= N/2 for N=32, X-MoE) whenever
        # the projection route space is selected but no `geo_router_proj_dim` was
        # given, so `route_space="projection"` is usable on its own.
        _effective_geo_route_spaces = {self.geo_router_route_space}
        if self.geo_router_route_space_by_layer:
            _effective_geo_route_spaces.update(self.geo_router_route_space_by_layer.values())
        if (
            {"projection", "projection_true_mean", "projection_mean"} & _effective_geo_route_spaces
            and not self.geo_router_proj_dim
        ):
            self.geo_router_proj_dim = 16
        self.geo_router_attn_proj_which = str(geo_router_attn_proj_which).upper()
        self.geo_router_attn_proj_input = str(geo_router_attn_proj_input).lower()
        self.geo_router_attn_proj_detach = bool(geo_router_attn_proj_detach)
        self.geo_router_fw_eps = geo_router_fw_eps
        self.geo_router_stats_path = geo_router_stats_path
        self.geo_router_require_layer_mean_stats = bool(geo_router_require_layer_mean_stats)
        self.geo_router_expected_model_state_sha256 = geo_router_expected_model_state_sha256
        self.geo_router_score_mix = (
            None if geo_router_score_mix is None else str(geo_router_score_mix)
        )
        self.geo_router_m1_alpha_logit_init = float(geo_router_m1_alpha_logit_init)
        self.geo_router_resolve_bias_post_centroid = geo_router_resolve_bias_post_centroid
        self.aux_loss_coef = aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef
        self.aux_loss_decay = aux_loss_decay
        self.orth_loss_coef = orth_loss_coef
        self.moe_kernel_backend = moe_kernel_backend
        self.aux_loss_type = aux_loss_type
        self.loss_free_alpha = loss_free_alpha
        self.loss_free_type = loss_free_type
        if str(self.loss_free_type) in ("quantile", "quantile_logit"):
            raise ValueError(
                "formal-v1 excludes quantile loss-free method rules; "
                "use one of the formal-v1 method/bias rows instead."
            )
        self.loss_free_qb_iters = loss_free_qb_iters
        self.loss_free_lyapunov_beta = loss_free_lyapunov_beta
        self.loss_free_alpha_lr_ratio = loss_free_alpha_lr_ratio
        self.loss_free_beta_lr_ratio = loss_free_beta_lr_ratio
        self.loss_free_smebu_beta = loss_free_smebu_beta
        self.loss_free_smebu_gamma = loss_free_smebu_gamma
        self.exploration_lambda = exploration_lambda
        self.rv_loss_coef = rv_loss_coef
        self.expert_orth_loss_coef = expert_orth_loss_coef
        self.enable_expert_orth_loss = enable_expert_orth_loss
        self.expert_orth_loss_token_sample_size = expert_orth_loss_token_sample_size
        self.expert_orth_loss_use_checkpoint = expert_orth_loss_use_checkpoint
        self.last_layer_aux_loss_type = last_layer_aux_loss_type
        self.lyapunov_beta = lyapunov_beta
        self.lyapunov_tau = lyapunov_tau
        self.lyapunov_queue_type = lyapunov_queue_type
        self.lyapunov_top_k_type = lyapunov_top_k_type
        self.aux_loss_isolated_router_grad = aux_loss_isolated_router_grad
        self.moe_cosine_router = moe_cosine_router
        self.moe_cosine_router_temp = moe_cosine_router_temp
        self.moe_cosine_router_normalize_token = moe_cosine_router_normalize_token
        self.moe_hybrid_v1_router = bool(moe_hybrid_v1_router)
        self.hybrid_v1_lambda = float(hybrid_v1_lambda)
        self.hybrid_v1_update_rule = str(hybrid_v1_update_rule)
        self.hybrid_v1_centroid_momentum = float(hybrid_v1_centroid_momentum)
        self.formal_v1_bias_rule = str(formal_v1_bias_rule)
        self.sign_bias_score_activation = sign_bias_score_activation
        self.sign_bias_gain_normalization = sign_bias_gain_normalization
        self.moe_hybrid_v3_router = bool(moe_hybrid_v3_router)
        self.hybrid_v3_lambda = float(hybrid_v3_lambda)
        self.hybrid_v3_update_rule = str(hybrid_v3_update_rule)
        self.hybrid_v3_centroid_momentum = float(hybrid_v3_centroid_momentum)
        self.hybrid_v3_score_activation = str(hybrid_v3_score_activation)
        self.hybrid_v3_gain_normalization = str(hybrid_v3_gain_normalization)
        self.router_use_adamw = router_use_adamw
        self.expert_use_adamw = expert_use_adamw
        self.use_flash_attn_3 = use_flash_attn_3
        self.router_health_anchor_tokens = router_health_anchor_tokens

        paper_aligned_violations = []
        if float(self.aux_loss_coef) != 0.01:
            paper_aligned_violations.append("aux_loss_coef must equal 0.01")
        if float(self.router_z_loss_coef) != 0.001:
            paper_aligned_violations.append("router_z_loss_coef must equal 0.001")
        if self.aux_loss_type != "switch":
            paper_aligned_violations.append("aux_loss_type must be switch")
        if self.aux_loss_decay:
            paper_aligned_violations.append("aux_loss_decay must be false")
        if self.aux_loss_isolated_router_grad:
            paper_aligned_violations.append("aux_loss_isolated_router_grad must be false")
        if (
            moe_geometric_router
            or self.moe_cosine_router
            or self.moe_hybrid_v1_router
            or self.moe_hybrid_v3_router
            or self.sign_bias_score_activation is not None
        ):
            paper_aligned_violations.append("alternate router paths must be disabled")
        if self.last_layer_aux_loss_type is not None:
            paper_aligned_violations.append("last_layer_aux_loss_type must be null")
        if self.enable_expert_orth_loss:
            paper_aligned_violations.append("enable_expert_orth_loss must be false")
        if float(self.orth_loss_coef) != 0.0:
            paper_aligned_violations.append("orth_loss_coef must be zero")
        if paper_aligned_violations:
            raise ValueError(
                "paper-aligned Aux-Loss config violation: "
                + "; ".join(paper_aligned_violations)
            )

        # The cosine functional router is a routing-engine toggle on the SAME
        # gradient-trained softmax/sigmoid router; it cannot coexist with the
        # geometric router (which bypasses moe.router).
        if (moe_cosine_router or self.moe_hybrid_v1_router) and moe_geometric_router:
            raise ValueError(
                "`moe_cosine_router` / `moe_hybrid_v1_router` are mutually exclusive with "
                "`moe_geometric_router`; enable at most one routing toggle."
            )
        if (moe_cosine_router or self.moe_hybrid_v1_router) and not (moe_cosine_router_temp > 0.0):
            raise ValueError(
                f"`moe_cosine_router_temp` must be > 0, got {moe_cosine_router_temp!r}."
            )
        # The cosine transform is applied only on the loss-free forward helpers
        # (forward_moe_with_bias / _logit_bias_sigmoid / exploration), which
        # fully control the expert dispatch. The switch / lyapunov / expert_div
        # bases route inside sonicmoe's MoE.forward, which we do not intercept,
        # so the cosine logits would NOT govern their real routing -- disallow.
        if (moe_cosine_router or self.moe_hybrid_v1_router) and aux_loss_type not in (
            "loss_free", "loss_free_exploration"
        ):
            raise ValueError(
                "`moe_cosine_router` / `moe_hybrid_v1_router` require a loss-free balancing base "
                "(`aux_loss_type` in {'loss_free', 'loss_free_exploration'}); "
                f"got aux_loss_type={aux_loss_type!r}. The cosine transform is "
                "only wired through the loss-free forward helpers."
            )
        if self.moe_hybrid_v1_router:
            if self.hybrid_v1_update_rule not in ("direct", "anchor"):
                raise ValueError(
                    "`hybrid_v1_update_rule` must be 'direct' or 'anchor', got "
                    f"{self.hybrid_v1_update_rule!r}."
                )
            if not (0.0 <= self.hybrid_v1_lambda <= 1.0):
                raise ValueError(
                    f"`hybrid_v1_lambda` must be in [0, 1], got {self.hybrid_v1_lambda!r}."
                )
            if not (0.0 <= self.hybrid_v1_centroid_momentum <= 1.0):
                raise ValueError(
                    "`hybrid_v1_centroid_momentum` must be in [0, 1], got "
                    f"{self.hybrid_v1_centroid_momentum!r}."
                )
            if self.formal_v1_bias_rule not in ("sigmoid_aligned", "softmax_bias"):
                raise ValueError(
                    "`formal_v1_bias_rule` must be 'sigmoid_aligned' or "
                    f"'softmax_bias', got {self.formal_v1_bias_rule!r}."
                )

        if self.moe_hybrid_v3_router:
            if (
                moe_geometric_router
                or moe_cosine_router
                or self.moe_hybrid_v1_router
            ):
                raise ValueError(
                    "`moe_hybrid_v3_router` is mutually exclusive with geometric, "
                    "standalone cosine, and Hybrid V1 routing."
                )

            if aux_loss_type not in ("loss_free", "loss_free_exploration"):
                raise ValueError(
                    "`moe_hybrid_v3_router` requires a loss-free balancing base; "
                    f"got aux_loss_type={aux_loss_type!r}."
                )
            if self.hybrid_v3_update_rule not in ("direct", "anchor"):
                raise ValueError(
                    "`hybrid_v3_update_rule` must be 'direct' or 'anchor', got "
                    f"{self.hybrid_v3_update_rule!r}."
                )
            if self.hybrid_v3_score_activation not in ("sigmoid", "softmax"):
                raise ValueError(
                    "`hybrid_v3_score_activation` must be 'sigmoid' or 'softmax', got "
                    f"{self.hybrid_v3_score_activation!r}."
                )
            if self.hybrid_v3_gain_normalization not in ("none", "selected_sum"):
                raise ValueError(
                    "`hybrid_v3_gain_normalization` must be 'none' or 'selected_sum', got "
                    f"{self.hybrid_v3_gain_normalization!r}."
                )
            if not 0.0 <= self.hybrid_v3_lambda <= 1.0:
                raise ValueError(
                    f"`hybrid_v3_lambda` must be in [0, 1], got {self.hybrid_v3_lambda!r}."
                )
            if not 0.0 <= self.hybrid_v3_centroid_momentum <= 1.0:
                raise ValueError(
                    "`hybrid_v3_centroid_momentum` must be in [0, 1], got "
                    f"{self.hybrid_v3_centroid_momentum!r}."
                )

        if (self.sign_bias_score_activation is None) != (
            self.sign_bias_gain_normalization is None
        ):
            raise ValueError(
                "Sign-Bias score activation and gain normalization must be configured together."
            )
        if self.sign_bias_score_activation is not None:
            if self.sign_bias_score_activation not in ("sigmoid", "softmax"):
                raise ValueError("unsupported Sign-Bias score activation")
            if self.sign_bias_gain_normalization not in ("none", "selected_sum"):
                raise ValueError("unsupported Sign-Bias gain normalization")
            if self.moe_hybrid_v3_router or self.moe_hybrid_v1_router:
                raise ValueError("pure Sign-Bias routing cannot enable a hybrid router")
            if aux_loss_type not in ("loss_free", "loss_free_exploration"):
                raise ValueError("pure Sign-Bias routing requires a loss-free balancing base")

        if geo_router_gate_type not in ("softmax", "sigmoid"):
            raise ValueError(
                f"`geo_router_gate_type` must be 'softmax' or 'sigmoid', got "
                f"{geo_router_gate_type!r}."
            )

        _allowed_geo_route_spaces = (
            "hidden", "projection", "projection_true_mean", "projection_mean", "meancenter",
            "layer_mean", "standardization", "feature_weighted", "attn_proj"
        )
        if self.geo_router_route_space not in _allowed_geo_route_spaces:
            raise ValueError(
                "`geo_router_route_space` must be one of 'hidden', 'projection', "
                "'projection_true_mean', 'projection_mean', 'meancenter', 'layer_mean', "
                "'standardization', 'feature_weighted', 'attn_proj', got "
                f"{self.geo_router_route_space!r}."
            )
        if self.geo_router_route_space_by_layer is not None:
            if not moe_geometric_router:
                raise ValueError(
                    "`geo_router_route_space_by_layer` is only meaningful when "
                    "`moe_geometric_router` is True."
                )
            bad_route_spaces = {
                layer_idx: route_space
                for layer_idx, route_space in self.geo_router_route_space_by_layer.items()
                if route_space not in _allowed_geo_route_spaces
            }
            if bad_route_spaces:
                raise ValueError(
                    "`geo_router_route_space_by_layer` values must be one of "
                    "'hidden', 'projection', 'projection_true_mean', 'projection_mean', "
                    "'meancenter', 'layer_mean', 'standardization', 'feature_weighted', "
                    f"'attn_proj', got {bad_route_spaces!r}."
                )
        if self.geo_router_score_mix not in (
            None,
            "linear_geometry_learned",
            "learned_alpha_geometry",
        ):
            raise ValueError(
                "`geo_router_score_mix` must be None, 'linear_geometry_learned', "
                "or 'learned_alpha_geometry', "
                f"got {self.geo_router_score_mix!r}."
            )
        if moe_geometric_router and "attn_proj" in _effective_geo_route_spaces:
            if self.geo_router_attn_proj_which not in ("Q", "K", "V"):
                raise ValueError(
                    "`geo_router_attn_proj_which` must be 'Q', 'K' or 'V', got "
                    f"{self.geo_router_attn_proj_which!r}."
                )
            if self.geo_router_attn_proj_input not in ("moe", "attn"):
                raise ValueError(
                    "`geo_router_attn_proj_input` must be 'moe' or 'attn', got "
                    f"{self.geo_router_attn_proj_input!r}."
                )
            if geo_router_use_projection and geo_router_proj_dim:
                raise ValueError(
                    "`geo_router_route_space='attn_proj'` reuses a FROZEN attention "
                    "projection (W_Q/W_K/W_V) and creates no learnable W; do not "
                    "also enable the X-MoE projection (set `geo_router_use_projection` "
                    "False or leave `geo_router_proj_dim` unset)."
                )
        if moe_geometric_router and "meancenter" in _effective_geo_route_spaces and (
            geo_router_use_projection and geo_router_proj_dim
        ):
            raise ValueError(
                "`geo_router_route_space='meancenter'` is the zero-parameter "
                "mean-centered MoE-input router and drops the low-rank projection W; do "
                "not also enable the projection (set `geo_router_use_projection` "
                "False or leave `geo_router_proj_dim` unset). Use 'projection' "
                "for the X-MoE projected router instead."
            )
        if moe_geometric_router and "layer_mean" in _effective_geo_route_spaces and (
            geo_router_use_projection and geo_router_proj_dim
        ):
            raise ValueError(
                "`geo_router_route_space='layer_mean'` routes on the hidden "
                "representation after subtracting one shared layer mean vector; do "
                "not also enable the projection (set `geo_router_use_projection` "
                "False or leave `geo_router_proj_dim` unset). Use 'projection' "
                "for the X-MoE projected router instead."
            )
        if moe_geometric_router and "standardization" in _effective_geo_route_spaces and (
            geo_router_use_projection and geo_router_proj_dim
        ):
            raise ValueError(
                "`geo_router_route_space='standardization'` routes on the hidden "
                "representation after subtracting a shared layer mean vector and "
                "dividing by a shared per-feature standard-deviation vector; do "
                "not also enable the projection (set `geo_router_use_projection` "
                "False or leave `geo_router_proj_dim` unset). Use 'projection' "
                "for the X-MoE projected router instead."
            )
        if (
            moe_geometric_router
            and "standardization" in _effective_geo_route_spaces
            and not self.geo_router_stats_path
        ):
            raise ValueError(
                "`geo_router_route_space='standardization'` requires "
                "`geo_router_stats_path` so fixed offline mean_l/std_l vectors are "
                "loaded before training."
            )
        if (
            moe_geometric_router
            and self.geo_router_require_layer_mean_stats
            and ({"layer_mean", "projection_mean"} & _effective_geo_route_spaces)
            and not self.geo_router_stats_path
        ):
            raise ValueError(
                "`geo_router_require_layer_mean_stats=True` requires "
                "`geo_router_stats_path` for route_space 'layer_mean' or "
                "'projection_mean'."
            )
        if moe_geometric_router and "feature_weighted" in _effective_geo_route_spaces and (
            geo_router_use_projection and geo_router_proj_dim
        ):
            raise ValueError(
                "`geo_router_route_space='feature_weighted'` routes on the hidden "
                "representation (z = normalize(x)) with a per-expert diagonal "
                "metric and carries no low-rank projection W; do not also enable "
                "the projection (set `geo_router_use_projection` False or leave "
                "`geo_router_proj_dim` unset). Use 'projection' for the X-MoE "
                "projected router instead."
            )

        if moe_geometric_router_layers is not None:
            if not moe_geometric_router:
                raise ValueError(
                    "`moe_geometric_router_layers` is only meaningful when "
                    "`moe_geometric_router` is True (it restricts the geometric "
                    "router to a subset of MoE layers)."
                )
            if not isinstance(moe_geometric_router_layers, (list, tuple)) or not all(
                isinstance(i, int) for i in moe_geometric_router_layers
            ):
                raise ValueError(
                    "`moe_geometric_router_layers` must be a list of integer "
                    f"layer indices, got {moe_geometric_router_layers!r}."
                )
            bad = [
                i for i in moe_geometric_router_layers
                if i < num_dense_layers or i >= num_hidden_layers
            ]
            if bad:
                raise ValueError(
                    f"`moe_geometric_router_layers` entries {bad} are not valid MoE "
                    f"layer indices: must be in [{num_dense_layers}, "
                    f"{num_hidden_layers - 1}] (dense layers occupy "
                    f"[0, {num_dense_layers - 1}])."
                )
        if self.geo_router_route_space_by_layer is not None:
            bad = [
                i for i in self.geo_router_route_space_by_layer
                if i < num_dense_layers or i >= num_hidden_layers
            ]
            if bad:
                raise ValueError(
                    f"`geo_router_route_space_by_layer` entries {bad} are not valid "
                    f"MoE layer indices: must be in [{num_dense_layers}, "
                    f"{num_hidden_layers - 1}] (dense layers occupy "
                    f"[0, {num_dense_layers - 1}])."
                )
            if self.moe_geometric_router_layers is not None:
                inactive = [
                    i for i in self.geo_router_route_space_by_layer
                    if i not in self.moe_geometric_router_layers
                ]
                if inactive:
                    raise ValueError(
                        "`geo_router_route_space_by_layer` entries must target "
                        "layers selected by `moe_geometric_router_layers`; inactive "
                        f"entries: {inactive}."
                    )

        if fuse_cross_entropy and fuse_linear_cross_entropy:
            raise ValueError(
                "`fuse_cross_entropy` and `fuse_linear_cross_entropy` cannot be True at the same time.",
            )
        if fuse_linear_cross_entropy:
            warnings.warn(
                "`fuse_linear_cross_entropy` is enabled, which can improves memory efficiency "
                "at the potential cost of reduced precision. "
                "If you observe issues like loss divergence, consider disabling this setting.",
            )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            max_position_embeddings=max_position_embeddings,
            **kwargs,
        )

    def geo_router_route_space_for_layer(self, layer_idx: int) -> str:
        route_space_by_layer = getattr(self, "geo_router_route_space_by_layer", None)
        if route_space_by_layer and int(layer_idx) in route_space_by_layer:
            return route_space_by_layer[int(layer_idx)]
        return self.geo_router_route_space
