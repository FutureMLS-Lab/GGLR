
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
        geo_router_centroid_momentum: float = 0.99,
        aux_loss_coef: float = 0.01,
        router_z_loss_coef: float = 0.001,
        moe_kernel_backend: str = "sonicmoe",
        # Unified auxiliary loss type selector:
        #   "switch"              - standard switch aux loss (default)
        #   "loss_free"           - DeepSeek auxiliary-loss-free load balancing
        aux_loss_type: str = "switch",
        # Parameters for loss_free
        loss_free_alpha: float = 0.001,
        loss_free_type: str = "sign",
        formal_v1_bias_rule: str = "softmax_bias",
        sign_bias_score_activation: str | None = None,
        sign_bias_gain_normalization: str | None = None,
        # I008: the learned Softmax router owns the only route; centroids affect
        # future router weights only through the post-optimizer update.
        moe_hybrid_v3_router: bool = False,
        hybrid_v3_lambda: float = 0.5,
        hybrid_v3_centroid_momentum: float = 0.99,
        hybrid_v3_score_activation: str = "softmax",
        hybrid_v3_gain_normalization: str = "none",
        # Flash Attention 3 (Hopper-optimized)
        use_flash_attn_3: bool = False,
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
        self.geo_router_centroid_momentum = float(geo_router_centroid_momentum)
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
        self.aux_loss_coef = aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef
        self.moe_kernel_backend = moe_kernel_backend
        self.aux_loss_type = aux_loss_type
        self.loss_free_alpha = loss_free_alpha
        self.loss_free_type = loss_free_type
        self.formal_v1_bias_rule = str(formal_v1_bias_rule)
        self.sign_bias_score_activation = sign_bias_score_activation
        self.sign_bias_gain_normalization = sign_bias_gain_normalization
        self.moe_hybrid_v3_router = bool(moe_hybrid_v3_router)
        self.hybrid_v3_lambda = float(hybrid_v3_lambda)
        self.hybrid_v3_centroid_momentum = float(hybrid_v3_centroid_momentum)
        self.hybrid_v3_score_activation = str(hybrid_v3_score_activation)
        self.hybrid_v3_gain_normalization = str(hybrid_v3_gain_normalization)
        self.use_flash_attn_3 = use_flash_attn_3

        paper_aligned_violations = []
        if float(self.aux_loss_coef) != 0.01:
            paper_aligned_violations.append("aux_loss_coef must equal 0.01")
        if float(self.router_z_loss_coef) != 0.001:
            paper_aligned_violations.append("router_z_loss_coef must equal 0.001")
        if self.aux_loss_type != "switch":
            paper_aligned_violations.append("aux_loss_type must be switch")
        if (
            moe_geometric_router

            or self.moe_hybrid_v3_router
            or self.sign_bias_score_activation is not None
        ):
            paper_aligned_violations.append("alternate router paths must be disabled")
        if paper_aligned_violations:
            raise ValueError(
                "paper-aligned Aux-Loss config violation: "
                + "; ".join(paper_aligned_violations)
            )

        if self.moe_hybrid_v3_router:
            if (
                moe_geometric_router

            ):
                raise ValueError(
                    "`moe_hybrid_v3_router` is mutually exclusive with geometric routing."
                )

            if aux_loss_type != "loss_free":
                raise ValueError(
                    "`moe_hybrid_v3_router` requires a loss-free balancing base; "
                    f"got aux_loss_type={aux_loss_type!r}."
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
            if self.moe_hybrid_v3_router:
                raise ValueError("pure Sign-Bias routing cannot enable a hybrid router")
            if aux_loss_type != "loss_free":
                raise ValueError("pure Sign-Bias routing requires a loss-free balancing base")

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
