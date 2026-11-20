
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.distributed.tensor import DTensor, Replicate
except ImportError:
    DTensor = None
    Replicate = None
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging
from transformers.utils.deprecation import deprecate_kwarg

from custom_metrics_formal_v1 import (
    _apply_moe_activation,
    formal_v1_maxvio_from_counts,
)
from custom_components.moe_load_balance_formal_v1 import (
    apply_rms_norm_expert_bias_update_,
    maxvio_from_expert_counts,
    quantile_bias_update,
    _router_logits,
)
from custom_components.moe_load_balance_formal_v3_aux_loss_paper_aligned import (
    combine_aux_loss,
    compute_moe_forward_and_aux_loss,
)
from custom_components.moe_load_balance_formal_v3 import (
    compute_moe_forward_and_aux_loss as compute_moe_forward_and_aux_loss_sign_bias,
)
from custom_components.moe_load_balance_formal_v1_softmax import (
    compute_moe_forward_and_aux_loss as compute_moe_forward_and_aux_loss_softmax,
)
from custom_components.hybrid_formal_v1_moe_load_balance import (
    hybrid_v1_apply_router_update,
    hybrid_v1_forward_moe_with_bias,
    hybrid_v1_next_centroids,
    hybrid_v1_shadow_accumulate_,
)
from custom_components.i008_formal_v3_moe_load_balance import (
    accumulate_hybrid_v3_assignments_,
    apply_hybrid_v3_router_update,
    bootstrap_hybrid_v3_router_state,
    centroids_to_router_targets,
    hybrid_v3_forward_moe_with_bias,
    next_hybrid_v3_centroids,
)
from fla.layers.attn import Attention
from custom_models.moe_transformer.configuration_moe_transformer_formal_v3_aux_loss_paper_aligned import MoETransformerConfig
from custom_models.moe_transformer.geometric_power_router_formal_v3 import (
    GeometricPowerRouter,
    geometric_moe_forward,
    load_layer_mean_stats,
    load_standardization_stats,
)
from fla.models.utils import Cache, FLAGenerationMixin
from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss, GatedMLP, RMSNorm
from fla.modules.l2warp import l2_warp

try:
    from sonicmoe import MoE
    from sonicmoe.enums import ActivationType, KernelBackendMoE
    _SONICMOE_AVAILABLE = True
except ImportError:
    _SONICMOE_AVAILABLE = False

    class ActivationType(Enum):
        SWIGLU = "swiglu"
        GEGLU = "geglu"
        REGLU = "reglu"
        RELU = "relu"
        RELU_SQ = "relu_sq"
        GELU = "gelu"
        SILU = "silu"

    class KernelBackendMoE(Enum):
        sonicmoe = "sonicmoe"
        scattermoe = "scattermoe"
        torch = "torch"

    class _TorchExpertLinear(nn.Module):
        def __init__(
            self,
            num_experts: int,
            out_features: int,
            in_features: int,
            add_bias: bool,
            std: float,
        ) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))
            self.bias = nn.Parameter(torch.empty(num_experts, out_features)) if add_bias else None
            nn.init.normal_(self.weight, mean=0.0, std=std)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    class MoE(nn.Module):
        """Torch fallback for the small surface used from SonicMoE's MoE module."""

        def __init__(
            self,
            num_experts: int,
            num_experts_per_tok: int,
            hidden_size: int,
            intermediate_size: int,
            activation_function: Any,
            add_bias: bool,
            std: float,
        ) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.top_k = num_experts_per_tok
            self.hidden_size = hidden_size
            self.intermediate_size = intermediate_size
            self.activation_function = activation_function
            self.use_latent_moe = False
            self.latent_size = None
            self.latent_variant = None
            self.latent_scale = 1
            self.router = nn.Linear(hidden_size, num_experts, bias=add_bias)
            nn.init.normal_(self.router.weight, mean=0.0, std=std)
            if self.router.bias is not None:
                nn.init.zeros_(self.router.bias)
            act_name = getattr(activation_function, "name", str(activation_function)).lower()
            c_fc_out = intermediate_size * 2 if any(x in act_name for x in ("swiglu", "geglu", "reglu")) else intermediate_size
            self.c_fc = _TorchExpertLinear(num_experts, c_fc_out, hidden_size, add_bias, std)
            self.c_proj = _TorchExpertLinear(num_experts, hidden_size, intermediate_size, add_bias, std)
            self.stream_id = torch.cuda.current_stream().cuda_stream if torch.cuda.is_available() else 0

        def forward(
            self,
            hidden_states: torch.Tensor,
            kernel_backend_moe: Any = None,
            is_inference_mode: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            original_shape = hidden_states.shape
            flat = hidden_states.reshape(-1, self.hidden_size)
            router_logits = self.router(flat)
            topk_vals, topk_idx = router_logits.topk(self.top_k, dim=-1)
            gates = F.softmax(topk_vals.float(), dim=-1).to(dtype=flat.dtype)
            out = torch.zeros_like(flat)
            for slot in range(self.top_k):
                idx = topk_idx[:, slot]
                for expert_idx in range(self.num_experts):
                    mask = idx == expert_idx
                    if not mask.any():
                        continue
                    expert_in = flat[mask]
                    h = F.linear(
                        expert_in,
                        self.c_fc.weight[expert_idx],
                        None if self.c_fc.bias is None else self.c_fc.bias[expert_idx],
                    )
                    h = _apply_moe_activation(h, self.activation_function)
                    y = F.linear(
                        h,
                        self.c_proj.weight[expert_idx],
                        None if self.c_proj.bias is None else self.c_proj.bias[expert_idx],
                    )
                    out[mask] = out[mask] + gates[mask, slot:slot + 1] * y
            out = out.view(original_shape)
            aux_loss = None
            if not is_inference_mode:
                with torch.no_grad():
                    expert_frequency = torch.zeros(
                        self.num_experts, device=flat.device, dtype=torch.float32
                    )
                    expert_frequency.scatter_add_(
                        0,
                        topk_idx.reshape(-1),
                        torch.ones(topk_idx.numel(), device=flat.device, dtype=torch.float32),
                    )
                aux_loss = self._compute_switch_loss(
                    router_logits,
                    F.softmax(router_logits, dim=-1, dtype=torch.float32),
                    expert_frequency,
                )
            return out, aux_loss

        def _compute_switch_loss(
            self,
            logits: torch.Tensor,
            probs: torch.Tensor,
            expert_frequency: torch.Tensor,
        ) -> torch.Tensor:
            num_experts = logits.size(-1)
            acc_probs = probs.view(-1, num_experts).sum(0)
            expert_frequency = expert_frequency.float()
            return num_experts * (
                F.normalize(acc_probs, p=1, dim=0)
                * F.normalize(expert_frequency, p=1, dim=0)
            ).sum()


_PAPER_AUX_WANDB_KEYS = {
    "_paper_aux_switch_raw": "aux_loss/switch_raw/layer_XX",
    "_paper_aux_router_z_raw": "aux_loss/router_z_raw/layer_XX",
    "_paper_aux_switch_coef": "aux_loss/switch_coef/layer_XX",
    "_paper_aux_router_z_coef": "aux_loss/router_z_coef/layer_XX",
    "_paper_aux_switch_weighted": "aux_loss/switch_weighted/layer_XX",
    "_paper_aux_router_z_weighted": "aux_loss/router_z_weighted/layer_XX",
    "_paper_aux_combined_weighted": "aux_loss/combined_weighted/layer_XX",
    "_paper_aux_router_logsumexp_rms": "aux_loss/router_logsumexp_rms/layer_XX",
}
_PAPER_AUX_WANDB_MEAN_KEYS = {
    "_paper_aux_switch_raw": "aux_loss/switch_raw/mean",
    "_paper_aux_router_z_raw": "aux_loss/router_z_raw/mean",
    "_paper_aux_switch_coef": "aux_loss/switch_coef/mean",
    "_paper_aux_router_z_coef": "aux_loss/router_z_coef/mean",
    "_paper_aux_switch_weighted": "aux_loss/switch_weighted/mean",
    "_paper_aux_router_z_weighted": "aux_loss/router_z_weighted/mean",
    "_paper_aux_combined_weighted": "aux_loss/combined_weighted/mean",
    "_paper_aux_router_logsumexp_rms": "aux_loss/router_logsumexp_rms/mean",
}

# The inherited trainer's ``loss/aux_loss`` key remains the coefficient-normalized composite.

try:
    from flash_attn_interface import (
        flash_attn_func as _fa3_flash_attn_func,
        flash_attn_varlen_func as _fa3_flash_attn_varlen_func,
    )
    _FA3_AVAILABLE = True
except Exception:
    _FA3_AVAILABLE = False

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack


try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:
    from fla.models.modeling_layers import GradientCheckpointingLayer

logger = logging.get_logger(__name__)


def _topk_indices_in_bounds(indices: torch.Tensor, num_experts: int) -> bool:
    if indices.numel() == 0:
        return True
    return bool(((indices >= 0) & (indices < int(num_experts))).all().item())


# Loss-free bias-update rules whose forward adds the expert bias on the RAW
# LOGIT scale (Marin grug / QB-logit + sigmoid recipe), rather than DeepSeek-V3's
# softmax-additive scale. Used by the centroidal-convergence probe so the
# functional routing pattern P^fun it reconstructs matches what the model
# actually routes on. Mirrors ``_LOGIT_BIAS_FORWARD_TYPES`` in
# ``custom_components.moe_load_balance.compute_moe_forward_and_aux_loss``.
_CENTROIDAL_LOGIT_BIAS_TYPES = frozenset({
    "quantile_logit",
    "lyapunov_rms_norm_logit",
    "lyapunov_post_rms_norm_logit",
    "smebu_logit",
    "lyapunov_post_tanh_logit",
})


def _compute_lyapunov_wsd_alpha_beta(
    step: int,
    peak_lr: float,
    alpha_ratio: float,
    beta_ratio: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    decay_type: str = "linear",
    min_lr_factor: float = 0.0,
) -> tuple[float, float]:
    """Schedule alpha and beta for the ``lyapunov_rms_norm_wsd`` bias rule.

    Let ``alpha_max = alpha_ratio * peak_lr`` and ``beta_max = beta_ratio * peak_lr``.
    Returns ``(alpha_t, beta_t)`` with the following piecewise schedule, where
    ``step`` is 1-indexed (i.e. the first training step is ``step == 1``):

    * Sub-warmup A (first 20% of ``warmup_steps``):
        ``alpha_t = 0.5 * alpha_max``, ``beta_t = 0.5 * beta_max``.
    * Sub-warmup B (remaining 80% of ``warmup_steps``):
        linear ramp from ``0.5 * max`` to ``max``.
    * Stable (next ``stable_steps`` steps):
        ``alpha_t = alpha_max``, ``beta_t = beta_max``.
    * Decay (final ``decay_steps`` steps):
        ``m(t) = min_lr_factor + (1 - min_lr_factor) * decay(progress)`` where
        ``decay`` is one of ``linear``, ``sqrt``, ``cosine`` matching the
        LR scheduler's behavior, and ``alpha_t = alpha_max * m(t)``,
        ``beta_t = beta_max * m(t)``.

    The schedule mirrors torchtitan's WSD LR schedule, plus a flat 0.5x plateau
    over the first 20% of warmup (the user-requested "two-phase warmup").
    """
    alpha_max = alpha_ratio * peak_lr
    beta_max = beta_ratio * peak_lr

    # Convert to 0-indexed offset within the WSD timeline; clamp at zero so we
    # never return a value past the end of decay.
    t = max(int(step) - 1, 0)

    if warmup_steps > 0 and t < warmup_steps:
        flat_end = max(1, int(0.2 * warmup_steps))
        if t < flat_end:
            mult = 0.5
        else:
            ramp_len = warmup_steps - flat_end
            if ramp_len <= 0:
                mult = 1.0
            else:
                progress = (t - flat_end + 1) / ramp_len
                progress = min(max(progress, 0.0), 1.0)
                mult = 0.5 + 0.5 * progress
        return alpha_max * mult, beta_max * mult

    warmup_stable = warmup_steps + stable_steps
    if t < warmup_stable:
        return alpha_max, beta_max

    if decay_steps <= 0:
        # Edge case: no decay phase. Hold at peak.
        return alpha_max, beta_max

    progress = (t - warmup_stable + 1) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    if decay_type == "linear":
        m = 1.0 - progress
    elif decay_type == "sqrt":
        m = 1.0 - math.sqrt(progress)
    elif decay_type == "cosine":
        m = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown decay_type for lyapunov_rms_norm_wsd: {decay_type!r}")
    m = min_lr_factor + (1.0 - min_lr_factor) * m
    return alpha_max * m, beta_max * m


def _compute_lyapunov_post_wsd_alpha(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    decay_type: str = "linear",
    min_lr_factor: float = 0.0,
) -> float:
    """Schedule alpha for the ``lyapunov_post_rms_norm_wsd`` bias rule.

    Unlike ``_compute_lyapunov_wsd_alpha_beta``, alpha here tracks the model's
    LR directly:

    * Warmup phase: ``alpha = peak_lr`` (flat at lr_max, ignoring the LR ramp).
    * Stable phase: ``alpha = peak_lr``.
    * Decay phase: ``alpha = peak_lr * (min_lr_factor + (1 - min_lr_factor) * m(t))``
      where ``m(t)`` is the WSD decay multiplier matching the LR scheduler
      (``linear``, ``sqrt``, or ``cosine``). This makes alpha equal to the
      LR-with-floor throughout decay.

    ``beta`` is intentionally not scheduled here (callers fix it to
    ``loss_free_lyapunov_beta``).
    """
    t = max(int(step) - 1, 0)

    if warmup_steps > 0 and t < warmup_steps:
        return peak_lr

    warmup_stable = warmup_steps + stable_steps
    if t < warmup_stable:
        return peak_lr

    if decay_steps <= 0:
        return peak_lr

    progress = (t - warmup_stable + 1) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    if decay_type == "linear":
        m = 1.0 - progress
    elif decay_type == "sqrt":
        m = 1.0 - math.sqrt(progress)
    elif decay_type == "cosine":
        m = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(
            f"Unknown decay_type for lyapunov_post_rms_norm_wsd: {decay_type!r}"
        )
    m = min_lr_factor + (1.0 - min_lr_factor) * m
    return peak_lr * m


@dataclass
class MoEModelOutputWithPast(BaseModelOutputWithPast):
    """Model output with auxiliary loss for MoE."""
    aux_loss: torch.FloatTensor | None = None


@dataclass
class MoECausalLMOutputWithPast(CausalLMOutputWithPast):
    """CausalLM output with auxiliary loss for MoE."""
    aux_loss: torch.FloatTensor | None = None
    orth_loss: torch.FloatTensor | None = None
    # LM-only objective (CE + orth contribution, but WITHOUT aux_loss_coef * aux_loss).
    # Used by the decoupled-optimizer path to run a separate backward for the LM-side
    # update; equals ``loss`` when no additive aux term is present.
    lm_loss: torch.FloatTensor | None = None


def get_activation_type(activation_str: str) -> ActivationType:
    """Convert string activation to ActivationType enum."""
    activation_map = {
        "swiglu": ActivationType.SWIGLU,
        "geglu": ActivationType.GEGLU,
        "reglu": ActivationType.REGLU,
        "relu": ActivationType.RELU,
        "relu_sq": ActivationType.RELU_SQ,
        "gelu": ActivationType.GELU,
        "silu": ActivationType.SILU,
    }
    return activation_map.get(activation_str.lower(), ActivationType.SWIGLU)


def get_kernel_backend(backend_str: str) -> KernelBackendMoE:
    """Convert string backend to KernelBackendMoE enum."""
    backend_map = {
        "sonicmoe": KernelBackendMoE.sonicmoe,
        "scattermoe": KernelBackendMoE.scattermoe,
        "torch": KernelBackendMoE.torch,
    }
    return backend_map.get(backend_str.lower(), KernelBackendMoE.sonicmoe)


class MoETransformerBlock(GradientCheckpointingLayer):

    def __init__(self, config: MoETransformerConfig, layer_idx: int):
        super().__init__()

        if not _SONICMOE_AVAILABLE and config.moe_kernel_backend != "torch":
            raise ImportError(
                "sonicmoe is not installed; install the SonicMoE dependency before selecting a non-Torch MoE kernel backend"
            )

        self.config = config
        self.layer_idx = layer_idx
        self.is_dense_layer = layer_idx < config.num_dense_layers
        # Set on MoE layers when the Geometric Power-Router replaces the
        # gradient-trained softmax router (see geometric_power_router.py).
        self.use_geometric_router = False
        self.use_linear_geometry_learned_mix = False
        self.moe_layer_index = None
        self.num_moe_layers = max(int(config.num_hidden_layers) - int(config.num_dense_layers), 0)
        # Set on MoE layers when the cosine functional router is active: the
        # standard gradient-trained router routes on cosine logits and its rows
        # are re-projected to the unit sphere post optimizer-step
        # (see project_cosine_routers / moe_load_balance._router_logits).
        self.use_cosine_router = False
        self.use_hybrid_v1_router = False
        self.use_hybrid_v3_router = False

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
        self.attn = Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm,
            window_size=config.window_size,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
            layer_idx=layer_idx,

            use_output_gate=config.use_output_gate,
            gate_fn=config.gate_fn,
            elementwise_affine=config.elementwise_affine,
            gate_logit_normalizer=config.gate_logit_normalizer,

            norm_eps=config.norm_eps,
            fuse_norm=config.fuse_norm,

            use_l2_softmax=config.use_l2_softmax
        )

        # Retained dense and standard MoE layers use the standard affine RMSNorm.
        mlp_norm_affine = True
        self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps, elementwise_affine=mlp_norm_affine,
        )

        # Attention Q/K spectral norm diagnostics (populated when
        # ``collect_pes_metrics`` is set on the forward call). Available on
        # every layer (dense + MoE) since attention is present in both.
        self.latest_q_sn = None
        self.latest_k_sn = None

        if self.is_dense_layer:
            # Use dense GatedMLP for the first num_dense_layers layers
            self.mlp = GatedMLP(
                hidden_size=config.hidden_size,
                hidden_ratio=config.hidden_ratio,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                fuse_swiglu=config.fuse_swiglu,
            )
        else:
            # Use MoE for the remaining layers
            # Calculate MoE intermediate size
            if config.moe_intermediate_size is not None:
                moe_intermediate_size = config.moe_intermediate_size
            elif config.moe_hidden_ratio is not None:
                moe_intermediate_size = int(config.hidden_size * config.moe_hidden_ratio)
            else:
                moe_intermediate_size = int(config.hidden_size * 4)

            moe_kwargs = dict(
                num_experts=config.num_experts,
                num_experts_per_tok=config.num_experts_per_tok,
                hidden_size=config.hidden_size,
                intermediate_size=moe_intermediate_size,
                activation_function=get_activation_type(config.moe_activation),
                add_bias=config.moe_add_bias,
                std=config.moe_std,
            )
            aux_loss_type = getattr(config, "aux_loss_type", "switch")
            # Allow the last MoE layer to use a different aux_loss_type
            last_layer_type = getattr(config, "last_layer_aux_loss_type", None)
            is_last_moe_layer = (layer_idx == config.num_hidden_layers - 1)
            if last_layer_type and is_last_moe_layer:
                self._effective_aux_loss_type = last_layer_type
            else:
                self._effective_aux_loss_type = aux_loss_type

            effective_type = self._effective_aux_loss_type
            self.moe = MoE(**moe_kwargs)

            self.kernel_backend = get_kernel_backend(config.moe_kernel_backend)

            # Geometric Power-Router: replaces the gradient-trained softmax
            # router with a centroidal-power-diagram clustering router. The
            # expert MLPs (self.moe.c_fc / c_proj) are reused; self.moe.router
            # is bypassed and frozen so it is excluded from optimizer groups and
            # carries no gradient.
            # Geometric router applies to THIS layer iff globally enabled AND
            # (no layer allow-list -> every MoE layer, or this layer_idx is in
            # the allow-list). Layers not selected keep the normal
            # gradient-trained softmax router + configured aux loss.
            _geo_layers = getattr(config, "moe_geometric_router_layers", None)
            _geo_here = getattr(config, "moe_geometric_router", False) and (
                _geo_layers is None or layer_idx in _geo_layers
            )
            if _geo_here:
                _route_space_for_layer = getattr(config, "geo_router_route_space_for_layer", None)
                if callable(_route_space_for_layer):
                    _geo_route_space = _route_space_for_layer(layer_idx)
                else:
                    _geo_route_space = getattr(config, "geo_router_route_space", "hidden")
                self.use_geometric_router = True
                self.use_linear_geometry_learned_mix = (
                    getattr(config, "geo_router_score_mix", None)
                    == "linear_geometry_learned"
                )
                self.use_learned_alpha_geometry_mix = (
                    getattr(config, "geo_router_score_mix", None)
                    == "learned_alpha_geometry"
                )
                self.moe_layer_index = int(layer_idx) - int(config.num_dense_layers)
                self.geo_router = GeometricPowerRouter(
                    num_experts=config.num_experts,
                    hidden_size=config.hidden_size,
                    top_k=config.num_experts_per_tok,
                    gate_type=getattr(config, "geo_router_gate_type", "softmax"),
                    gate_temp=getattr(config, "geo_router_gate_temp", None),
                    centroid_momentum=getattr(config, "geo_router_centroid_momentum", 0.99),
                    centroid_momentum_start=getattr(
                        config, "geo_router_centroid_momentum_start", None
                    ),
                    centroid_momentum_warmup_steps=getattr(
                        config, "geo_router_centroid_momentum_warmup_steps", 1000
                    ),
                    qb_iters=getattr(config, "geo_router_qb_iters", 1),
                    proj_dim=getattr(config, "geo_router_proj_dim", None),
                    use_projection=getattr(config, "geo_router_use_projection", True),
                    route_space=_geo_route_space,
                    attn_proj_which=getattr(config, "geo_router_attn_proj_which", "V"),
                    attn_proj_input=getattr(config, "geo_router_attn_proj_input", "moe"),
                    attn_proj_detach=getattr(config, "geo_router_attn_proj_detach", True),
                    fw_eps=getattr(config, "geo_router_fw_eps", 1e-4),
                    resolve_bias_post_centroid=getattr(
                        config, "geo_router_resolve_bias_post_centroid", False
                    ),
                    bias_update_type=getattr(config, "geo_router_bias_update_type", "quantile"),
                    bias_update_alpha=getattr(config, "geo_router_bias_update_alpha", 0.001),
                    online_kmeans_paper=(
                        getattr(config, "formal_v1_method", None) == "online-kmeans"
                    ),
                )
                if getattr(self.geo_router, "standardization", False):
                    load_standardization_stats(
                        self.geo_router,
                        getattr(config, "geo_router_stats_path", None),
                        layer_idx,
                    )
                if (
                    getattr(self.geo_router, "layer_mean_center", False)
                    or getattr(self.geo_router, "projection_mean", False)
                ) and getattr(config, "geo_router_stats_path", None):
                    load_layer_mean_stats(
                        self.geo_router,
                        getattr(config, "geo_router_stats_path", None),
                        layer_idx,
                        "R2" if getattr(self.geo_router, "projection_mean", False) else "R1",
                        expected_model_state_sha256=getattr(
                            config, "geo_router_expected_model_state_sha256", None
                        ),
                    )
                if self.use_learned_alpha_geometry_mix:
                    init_logit = float(getattr(config, "geo_router_m1_alpha_logit_init", 0.0))
                    alpha_dtype = getattr(config, "torch_dtype", None)
                    if isinstance(alpha_dtype, str):
                        alpha_dtype = getattr(torch, alpha_dtype)
                    if alpha_dtype is None:
                        alpha_dtype = torch.get_default_dtype()
                    self.geo_router_alpha_logit = nn.Parameter(
                        torch.tensor([init_logit], dtype=alpha_dtype)
                    )
                _router = getattr(self.moe, "router", None)
                if (
                    _router is not None
                    and getattr(_router, "weight", None) is not None
                    and not self.use_linear_geometry_learned_mix
                    and not self.use_learned_alpha_geometry_mix
                ):
                    _router.weight.requires_grad_(False)

            # Cosine functional router: gradient-trained analogue of the
            # geometric power-router. Route the standard (still trained) router
            # on cosine logits (token-normalized input, unit-norm rows, /temp)
            # and re-project the rows to the unit sphere post optimizer-step
            # (project_cosine_routers). The router.weight stays a TRAINED
            # parameter -- only its magnitude is pinned. Applies to functional
            # layers only (skipped where the geometric router is active on this
            # layer, since that bypasses moe.router entirely). The forward reads
            # the per-layer attributes set on ``self.moe`` below via
            # ``moe_load_balance._router_logits``.
            if (
                getattr(config, "moe_cosine_router", False)
                or getattr(config, "moe_hybrid_v1_router", False)
            ) and not self.use_geometric_router:
                _cr = getattr(self.moe, "router", None)
                if _cr is not None and getattr(_cr, "weight", None) is not None:
                    self.use_cosine_router = True
                    self.moe._cosine_router = True
                    self.moe._cosine_router_temp = float(
                        getattr(config, "moe_cosine_router_temp", 0.1)
                    )
                    self.moe._cosine_router_normalize_token = bool(
                        getattr(config, "moe_cosine_router_normalize_token", True)
                    )
                    if getattr(config, "moe_hybrid_v1_router", False):
                        self.use_hybrid_v1_router = True
                        with torch.no_grad():
                            init_rows = F.normalize(
                                _cr.weight.detach().float(), dim=-1, eps=1e-8
                            )
                            _cr.weight.copy_(init_rows.to(_cr.weight.dtype))
                        self.register_buffer(
                            "hybrid_v1_shadow_centroids",
                            init_rows.clone(),
                            persistent=True,
                        )
                        self.register_buffer(
                            "_hybrid_v1_step_centroid_sum",
                            torch.zeros_like(init_rows),
                            persistent=False,
                        )
                        self.register_buffer(
                            "_hybrid_v1_step_centroid_count",
                            torch.zeros(config.num_experts, dtype=torch.float32),
                            persistent=False,
                        )
                        self._hybrid_v1_lambda = float(
                            getattr(config, "hybrid_v1_lambda", 0.05)
                        )
                        self._hybrid_v1_update_rule = str(
                            getattr(config, "hybrid_v1_update_rule", "direct")
                        )
                        self._hybrid_v1_centroid_momentum = float(
                            getattr(config, "hybrid_v1_centroid_momentum", 0.95)
                        )
                        self._formal_v1_bias_rule = str(
                            getattr(config, "formal_v1_bias_rule", "softmax_bias")
                        )

            if getattr(config, "moe_hybrid_v3_router", False) and not self.use_geometric_router:
                router = getattr(self.moe, "router", None)
                if router is not None and getattr(router, "weight", None) is not None:
                    self.use_hybrid_v3_router = True
                    initial_centroids = router.weight.detach().float().clone()
                    self.register_buffer(
                        "hybrid_v3_centroids", initial_centroids, persistent=True
                    )
                    self.register_buffer(
                        "hybrid_v3_bootstrap_complete",
                        torch.zeros((), dtype=torch.bool),
                        persistent=True,
                    )
                    self.register_buffer(
                        "_hybrid_v3_microbatch_centroid_sum",
                        torch.zeros_like(initial_centroids),
                        persistent=False,
                    )
                    self.register_buffer(
                        "_hybrid_v3_microbatch_centroid_count",
                        torch.zeros(config.num_experts, dtype=torch.float32),
                        persistent=False,
                    )
                    self._hybrid_v3_lambda = float(config.hybrid_v3_lambda)
                    self._hybrid_v3_update_rule = str(config.hybrid_v3_update_rule)
                    self._hybrid_v3_centroid_momentum = float(
                        config.hybrid_v3_centroid_momentum
                    )
                    self._hybrid_v3_score_activation = str(
                        config.hybrid_v3_score_activation
                    )
                    self._hybrid_v3_gain_normalization = str(
                        config.hybrid_v3_gain_normalization
                    )

            # Geometric layers carry NO aux-loss state: balance comes from the
            # geometric router's own QB bias buffer (updated post optimizer-step),
            # and the forward bypasses the functional aux-loss path. So when this
            # layer uses the geometric router we skip registering the loss-free /
            # lyapunov side buffers even if a non-trivial ``aux_loss_type`` is set
            # for the OTHER (functional) MoE layers. ``ema_load`` /
            # ``cumulative_expert_counts`` below are still registered on every MoE
            # layer (the geometric forward feeds them ``_f_k`` for maxvio diags).
            _register_aux_buffers = not self.use_geometric_router

            # Loss-free bias: rule-specific base scores plus persistent bias
            # determine Top-K. E017 sigmoid_aligned uses sigmoid probabilities;
            # softmax_bias uses softmax probabilities. The bias is updated
            # AFTER optimizer.step() using per-step token counts averaged over
            # micro-batches.
            if _register_aux_buffers and effective_type in ("loss_free", "loss_free_exploration"):
                self.register_buffer(
                    "expert_bias",
                    torch.zeros(config.num_experts),
                    persistent=True,
                )
                # Per-optimizer-step accumulator for global f_k across micro-batches.
                # Reset to zero in update_expert_biases() after the bias step.
                self.register_buffer(
                    "_step_f_k_sum",
                    torch.zeros(config.num_experts),
                    persistent=False,
                )
                # Number of micro-batches accumulated since last bias update.
                # Stored as a 0-dim tensor so it lives on the right device under FSDP.
                self.register_buffer(
                    "_step_micro_batch_count",
                    torch.zeros((), dtype=torch.long),
                    persistent=False,
                )
                self._bias_update_alpha = getattr(config, "loss_free_alpha", 0.001)
                self._bias_update_type = getattr(config, "loss_free_type", "rms_norm")
                # Quantile Balancing: per-optimizer-step accumulator of the QB
                # solver's input rows -- one [N_micro, E] fp32 tensor per
                # micro-batch, rank-local. Concatenated and consumed in
                # update_expert_biases under the "quantile" / "quantile_logit"
                # branches; cleared at the end of every optimizer step. Plain
                # Python list (NOT a buffer) because the per-step row count
                # varies. Allocated only for QB rules so other rules pay zero
                # memory overhead.
                #   * "quantile":       stashes SOFTMAX rows (DeepSeek-V3 style,
                #                       bias is added to softmax probs)
                #   * "quantile_logit": stashes LOGIT rows (kexue.fm/11619 +
                #                       Marin grug style, bias is added to logits)
                if self._bias_update_type in ("quantile", "quantile_logit"):
                    self._step_scores_list: list[torch.Tensor] = []
                    self._bias_qb_iters = int(getattr(config, "loss_free_qb_iters", 1))
                # Lyapunov bias-update queue (only used when loss_free_type
                # starts with "lyapunov_"). Persistent so it survives ckpt
                # resume, mirroring expert_bias.
                if self._bias_update_type.startswith("lyapunov_"):
                    self.register_buffer(
                        "bias_lyapunov_queue",
                        torch.zeros(config.num_experts),
                        persistent=True,
                    )
                    self._bias_lyapunov_beta = getattr(
                        config, "loss_free_lyapunov_beta", 0.001
                    )
                    # Ratios for the WSD-scheduled variant ("lyapunov_rms_norm_wsd").
                    # Unused by the other lyapunov_* rules but cheap to store.
                    self._bias_lyapunov_alpha_lr_ratio = float(getattr(
                        config, "loss_free_alpha_lr_ratio", 0.85
                    ))
                    self._bias_lyapunov_beta_lr_ratio = float(getattr(
                        config, "loss_free_beta_lr_ratio", 1.4
                    ))
                    # Tanh slope used by `lyapunov_post_tanh` (and shared with
                    # smebu's gamma knob). Unused by the other lyapunov_* rules
                    # but cheap to store.
                    self._bias_lyapunov_gamma = float(getattr(
                        config, "loss_free_smebu_gamma", 2.0
                    ))
                # SMEBU (Trinity Large) maintains its own momentum buffer Q
                # over the soft-clamped, mean-centered normalized error.
                # ``smebu_logit`` reuses the same buffer and EMA hyperparams;
                # it only differs from ``smebu`` in (a) the forward path
                # (logit-bias + sigmoid combine) and (b) the SV factor on
                # the bias step.
                if self._bias_update_type in ("smebu", "smebu_logit"):
                    self.register_buffer(
                        "bias_smebu_queue",
                        torch.zeros(config.num_experts),
                        persistent=True,
                    )
                    self._bias_smebu_beta = float(getattr(
                        config, "loss_free_smebu_beta", 0.5
                    ))
                    self._bias_smebu_gamma = float(getattr(
                        config, "loss_free_smebu_gamma", 2.0
                    ))
                # Logit-bias Lyapunov variants accumulate a global per-expert
                # Sigmoid Variance vector across the micro-batches of one
                # optimizer step. This buffer is per-step (reset after each
                # bias update), so it does not need to be persistent.
                #   * ``_step_sv_sum``: running sum of per-micro-batch global
                #     SV vectors; divided by ``_step_micro_batch_count`` at
                #     update time to get the step-averaged SV (same averaging
                #     convention as ``_step_f_k_sum``).
                if self._bias_update_type in (
                    "lyapunov_rms_norm_logit",
                    "lyapunov_post_rms_norm_logit",
                    "smebu_logit",
                    "lyapunov_post_tanh_logit",
                ):
                    self.register_buffer(
                        "_step_sv_sum",
                        torch.zeros(config.num_experts),
                        persistent=False,
                    )

            if _register_aux_buffers and effective_type in ("lyapunov_lb", "lyapunov_var", "lyapunov_ce"):
                self.register_buffer(
                    "lyapunov_queue",
                    torch.zeros(config.num_experts),
                    persistent=True,
                )

            # EMA load tracker: tracks smoothed per-expert token fractions
            target_load = config.num_experts_per_tok / config.num_experts
            # ``persistent=True`` so FSDP2 ``reshard_after_forward`` does not drop
            # in-place buffer updates (non-persistent buffers on ``fully_shard``
            # blocks were observed to freeze ``maxvio_global`` / load_balance EMA).
            self.register_buffer(
                "ema_load",
                torch.full((config.num_experts,), target_load),
                persistent=True,
            )
            self._ema_load_alpha = getattr(config, "lyapunov_beta", 0.001)

            # Cumulative expert token counter for MaxVio_global
            self.register_buffer(
                "cumulative_expert_counts",
                torch.zeros(config.num_experts),
                persistent=True,
            )
            self._target_load_fraction = target_load

            self.latest_pes = None
            self.latest_pes_token_count = 0
            self.latest_router_sn = None
            self.latest_router_cond = None
            self.latest_router_top2_gap = None
            self.latest_router_spec = None
            self.latest_router_internal_rot = None
            self.latest_router_external_rot = None
            self.latest_router_decomp_E = None
            self.latest_functional_router_weight_similarity = None
            self.latest_geometric_router_direction_similarity = None
            # Centroidal Convergence Hypothesis diagnostics (geometric_routing_blog.md),
            # measured on the functional router during the PES probe:
            #   latest_centroid_alignment      mean_j cos(w_j, mu_j) over populated
            #                                  experts (should grow toward 1).
            #   latest_centroid_alignment_min  weakest-aligned populated expert.
            #   latest_centroid_override_rate  fraction of P^fun's top-k slots the
            #                                  geometric re-route T(P^fun) flips
            #                                  (should decay to ~0).
            self.latest_centroid_alignment = None
            self.latest_centroid_alignment_min = None
            self.latest_centroid_override_rate = None
            # Previous router weight (fp32), snapshotted just before
            # ``optimizers.step()`` each training step by
            # ``MoETransformerForCausalLM.snapshot_router_weights``. At the next
            # SVD probe (post-step), delta_W = W_now - _prev_router_weight is
            # the single optimizer step's update. Non-persistent: resume
            # re-seeds the baseline on the first post-resume step.
            self._prev_router_weight: torch.Tensor | None = None
            self.latest_router_bias_stats = None
            self._last_pes_forward_id = None
            self.latest_routing_var_batch = None
            self.latest_routing_var_global = None
            self.latest_rv_token_count = 0
            self._last_rv_forward_id = None
            self.latest_rv_loss = None
            self.latest_expert_orth_loss = None
            # Per-layer expert-orth add-on term (already multiplied by
            # ``expert_orth_loss_coef``). Set by ``compute_moe_forward_and_aux_loss``
            # when ``enable_expert_orth_loss=True`` and ``aux_loss_type != "expert_div"``.
            # Aggregated into the training objective by ``combine_aux_loss``.
            self.latest_expert_orth_addon_term = None
            self.latest_maxvio_batch = None
            self.latest_maxvio_global = None
            self.latest_maxvio_micro_batch_mean = None
            self.latest_maxvio_optimizer_batch_merged = None
            self.latest_maxvio_train_history_cumulative = None
            self.latest_expert_token_counts = None
            self.register_buffer(
                "_formal_v1_optimizer_expert_count_sum",
                torch.zeros(config.num_experts),
                persistent=False,
            )
            self.register_buffer(
                "_formal_v1_optimizer_micro_batch_count",
                torch.zeros((), dtype=torch.long),
                persistent=False,
            )
            # Router-health diagnostics (filled by the training loop / forward).
            #   latest_bsr: scalar Bias-to-Score Ratio for this micro-batch
            #     (set only when the loss-free bias path runs).
            #   latest_override_rate: scalar fraction of top-k slots the
            #     loss-free bias flipped versus the un-biased choice (set by
            #     the active sigmoid-aligned or softmax-additive bias path).
            #   latest_disagreement: scalar Temporal Disagreement vs the
            #     previous probe on the fixed anchor batch -- the mean fraction
            #     of each token's top-k routed experts that CHANGED between the
            #     two probes (set-difference / 1 - intersection; 0.0 = identical
            #     routing, 1.0 = fully disjoint expert sets). At top_k == 1 this
            #     reduces to 1 - (top-1 overlap), i.e. the complement of the
            #     old top-1 routing-persistence metric.
            #   _disagreement_prev_topk: int64 [num_anchor_tokens, top_k] buffer
            #     with the previous probe's top-k expert SET per anchor token.
            #   _disagreement_has_prev: bool flag, set after the first probe.
            #
            # Router-health probe buffers stay ``persistent=False`` so they are
            # not written into DCP checkpoints (resume re-seeds the probe).
            self.latest_bsr = None
            self.latest_override_rate = None
            # Bias-flip override_rate measured on the fixed validation-anchor
            # probe batch (held-out tokens), as opposed to ``latest_override_rate``
            # which is read off the live training micro-batch. Set only on the
            # diagnostic probe forward (``is_metrics_probe``); emitted as
            # ``router_health/val_override_rate``. Populated for both the
            # functional loss-free path and the geometric router.
            self.latest_val_override_rate = None
            self.latest_disagreement = None
            # Top-k Decision Margin: mean over the live batch's tokens of
            # (p_(k) - p_(k+1)), the gap between the k-th selected and the
            # (k+1)-th rejected expert in the bias-adjusted routing probability
            # the model actually selects on (softmax+bias / sigmoid(logits+bias)
            # per recipe). Small margin => routing is near a flip boundary
            # (unstable); large => well-separated clusters. Snapshot metric (no
            # temporal state); computed live per micro-batch like BSR.
            self.latest_topk_margin = None
            self._last_disagreement_forward_id = None
            # Number of experts routed per token (top_k). The disagreement probe
            # compares the top_k expert SET per anchor token across probes; at
            # top_k == 1 it degenerates to top-1 routing (dis)agreement.
            self._disagreement_top_k = max(1, int(getattr(config, "num_experts_per_tok", 1)))
            _anchor_tokens = int(getattr(config, "router_health_anchor_tokens", 256))
            if _anchor_tokens <= 0:
                _anchor_tokens = 1  # buffers must be non-empty; probe skips on shape mismatch
            self.register_buffer(
                "_disagreement_prev_topk",
                torch.zeros(_anchor_tokens, self._disagreement_top_k, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "_disagreement_has_prev",
                torch.zeros((), dtype=torch.bool),
                persistent=False,
            )

            # Running accumulators for global routing variance over all tokens
            # observed so far. Population variance per expert is recovered as
            #   Var(s_j) = E[s_j^2] - E[s_j]^2
            # using the running sums divided by the running token count.
            self.register_buffer(
                "rv_sum_scores",
                torch.zeros(config.num_experts, dtype=torch.float64),
                persistent=True,
            )
            self.register_buffer(
                "rv_sum_sq_scores",
                torch.zeros(config.num_experts, dtype=torch.float64),
                persistent=True,
            )
            self.register_buffer(
                "rv_total_token_count",
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )

    @torch.no_grad()
    def reset_load_balance_state(self) -> None:
        if hasattr(self, "expert_bias"):
            self.expert_bias.zero_()
        if hasattr(self, "bias_lyapunov_queue"):
            self.bias_lyapunov_queue.zero_()
        if hasattr(self, "bias_smebu_queue"):
            self.bias_smebu_queue.zero_()
        if hasattr(self, "_step_f_k_sum"):
            self._step_f_k_sum.zero_()
        if hasattr(self, "_step_micro_batch_count"):
            self._step_micro_batch_count.zero_()
        if hasattr(self, "_step_sv_sum"):
            self._step_sv_sum.zero_()
        if hasattr(self, "ema_load"):
            self.ema_load.fill_(self._target_load_fraction)
        if hasattr(self, "cumulative_expert_counts"):
            self.cumulative_expert_counts.zero_()
        if hasattr(self, "_formal_v1_optimizer_expert_count_sum"):
            self._formal_v1_optimizer_expert_count_sum.zero_()
        if hasattr(self, "_formal_v1_optimizer_micro_batch_count"):
            self._formal_v1_optimizer_micro_batch_count.zero_()
        if hasattr(self, "hybrid_v3_centroids"):
            initial_centroids = self.moe.router.weight.detach().float()
            if DTensor is not None and isinstance(initial_centroids, DTensor):
                initial_centroids = initial_centroids.full_tensor()
            centroids_to_router_targets(initial_centroids)
            self.hybrid_v3_centroids.copy_(initial_centroids)
            self._hybrid_v3_microbatch_centroid_sum.zero_()
            self._hybrid_v3_microbatch_centroid_count.zero_()
            self.hybrid_v3_bootstrap_complete.fill_(False)
            for transient_name in (
                "_hybrid_v3_interval_start_centroids",
                "_hybrid_v3_prev_router_weight",
            ):
                if hasattr(self, transient_name):
                    delattr(self, transient_name)
        if hasattr(self, "_disagreement_prev_topk"):
            self._disagreement_prev_topk.zero_()
        if hasattr(self, "_disagreement_has_prev"):
            self._disagreement_has_prev.zero_()
        if hasattr(self, "rv_sum_scores"):
            self.rv_sum_scores.zero_()
        if hasattr(self, "rv_sum_sq_scores"):
            self.rv_sum_sq_scores.zero_()
        if hasattr(self, "rv_total_token_count"):
            self.rv_total_token_count.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        **kwargs: Unpack[Any],
    ) -> tuple[torch.FloatTensor, ...]:
        collect_pes_metrics = bool(kwargs.pop("collect_pes_metrics", False))
        pes_token_sample_size = kwargs.pop("pes_token_sample_size", None)
        pes_forward_id = kwargs.pop("pes_forward_id", None)
        collect_rv_metrics = bool(kwargs.pop("collect_rv_metrics", False))
        kwargs.pop("collect_load_balance_metrics", False)
        rv_forward_id = kwargs.pop("rv_forward_id", None)
        exploration_lambda_t = kwargs.pop("exploration_lambda_t", None)
        # Router-health diagnostics gating. ``collect_router_health`` enables
        # the cheap per-micro-batch BSR computation on loss-free paths.
        # ``collect_disagreement_metrics`` runs the routing-disagreement probe
        # (side-effect-free routing decision comparison vs. the previous
        # probe's top-k expert sets on the anchor batch).
        collect_router_health = bool(kwargs.pop("collect_router_health", False))
        is_disagreement_probe = bool(kwargs.pop("collect_disagreement_metrics", False))
        disagreement_forward_id = kwargs.pop("disagreement_forward_id", None)
        # ``is_metrics_probe``: this is the side-effect-free diagnostic forward
        # over the fixed validation-anchor batch (PES / centroidal / val
        # override_rate). Like the disagreement probe it must NOT mutate any
        # training side-state (ema_load / f_k accumulators / RV running sums /
        # geometric-router Lloyd-QB accumulators). ``_is_probe`` is the union of
        # the two diagnostic-forward markers used to gate those mutations.
        is_metrics_probe = bool(kwargs.pop("is_metrics_probe", False))
        hybrid_v3_bootstrap = bool(kwargs.pop("hybrid_v3_bootstrap", False))
        freeze_routing_state = bool(kwargs.pop("freeze_routing_state", False))
        validation_assignment_counts = kwargs.pop("validation_assignment_counts", None)
        _is_probe = is_disagreement_probe or is_metrics_probe or hybrid_v3_bootstrap
        self.latest_pes = None
        self.latest_pes_token_count = 0
        self.latest_router_sn = None
        self.latest_router_cond = None
        self.latest_router_top2_gap = None
        self.latest_router_spec = None
        self.latest_router_internal_rot = None
        self.latest_router_external_rot = None
        self.latest_router_decomp_E = None
        self.latest_functional_router_weight_similarity = None
        self.latest_geometric_router_direction_similarity = None
        self.latest_centroid_alignment = None
        self.latest_centroid_alignment_min = None
        self.latest_centroid_override_rate = None
        self.latest_router_bias_stats = None
        self.latest_q_sn = None
        self.latest_k_sn = None
        self.latest_routing_var_batch = None
        self.latest_routing_var_global = None
        self.latest_validation_routing_moments = None
        self.latest_rv_token_count = 0
        self.latest_rv_loss = None
        self.latest_expert_orth_loss = None
        self.latest_expert_orth_addon_term = None
        # Reset router-health diagnostics at the top of every forward; they
        # are repopulated only on the appropriate code paths below.
        # Resetting ``latest_disagreement`` here means train-step forwards will
        # NOT emit a router_health/disagreement/* key into custom_metrics --
        # only the probe forward does, which is exactly what we want
        # (otherwise stale disagreement values from the previous probe would
        # be averaged into the train-step accumulator).
        self.latest_bsr = None
        self.latest_override_rate = None
        self.latest_val_override_rate = None
        self.latest_disagreement = None
        self.latest_topk_margin = None
        self.latest_maxvio_batch = None
        self.latest_maxvio_global = None
        self.latest_maxvio_micro_batch_mean = None
        self.latest_maxvio_optimizer_batch_merged = None
        self.latest_maxvio_train_history_cumulative = None
        self.latest_expert_token_counts = None
        self.latest_i002_m1_alpha = None

        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        # Stash the post-attn_norm attention input for the geometric router's
        # "attn_proj" route space with attn_proj_input="attn" (routes selection on
        # the tensor W_V was trained on; experts still consume the MoE input).
        # Only a reference — captured before ``self.attn`` overwrites hidden_states.
        attn_route_input = (
            hidden_states
            if (
                getattr(self, "use_geometric_router", False)
                and getattr(getattr(self, "geo_router", None), "attn_proj", False)
                and self.geo_router.attn_proj_input == "attn"
            )
            else None
        )
        hidden_states, attentions, past_key_values = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        if self.config.fuse_norm:
            hidden_states, residual = self.mlp_norm(hidden_states, residual, True)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp_norm(hidden_states)

        # query_sn / key_sn diagnostics intentionally disabled (computation
        # removed): the attention Q/K spectral-norm probe ran a full 1024x1024
        # SVD per layer per probe and is no longer logged.

        if self.is_dense_layer:
            # Dense MLP forward - no aux_loss
            hidden_states = self.mlp(hidden_states)
            aux_loss = None
        else:

            if self.use_geometric_router:
                # Geometric power-router: own routing decision + gate, standard
                # fused expert dispatch. No auxiliary loss (balance is enforced
                # by the QB bias buffer, updated post optimizer-step).
                #
                # route_input: attn_proj/attn -> post-attn_norm attention input
                # (``attn_route_input``); otherwise None (meancenter routes on
                # ``hidden_states`` / the MoE input directly inside
                # ``geometric_moe_forward``).
                # proj_weight: attn_proj -> this block's FROZEN attention W_{Q,K,V}
                # (the router detaches it); None otherwise.
                if (
                    self.geo_router.attn_proj
                    and self.geo_router.attn_proj_input == "attn"
                ):
                    geo_route_input = attn_route_input
                else:
                    geo_route_input = None
                geo_proj_weight = None
                if self.geo_router.attn_proj:
                    _which = self.geo_router.attn_proj_which
                    _proj = {
                        "Q": self.attn.q_proj,
                        "K": self.attn.k_proj,
                        "V": self.attn.v_proj,
                    }[_which]
                    geo_proj_weight = _proj.weight
                learned_scores = None
                mix_geometry_weight = None
                mix_learned_weight = None
                if self.use_linear_geometry_learned_mix:
                    flat_for_learned = hidden_states.reshape(-1, self.moe.hidden_size)
                    learned_scores = _router_logits(self.moe, flat_for_learned).to(torch.float32)
                    num_moe_layers = int(self.num_moe_layers or 0)
                    if num_moe_layers <= 1:
                        learned_weight = 1.0
                    else:
                        learned_weight = float(self.moe_layer_index) / float(num_moe_layers - 1)
                    mix_learned_weight = learned_weight
                    mix_geometry_weight = 1.0 - learned_weight
                elif self.use_learned_alpha_geometry_mix:
                    flat_for_learned = hidden_states.reshape(-1, self.moe.hidden_size)
                    learned_scores = _router_logits(self.moe, flat_for_learned).to(torch.float32)
                    alpha = torch.sigmoid(self.geo_router_alpha_logit).to(torch.float32)
                    self.latest_i002_m1_alpha = float(alpha.detach().cpu().item())
                    mix_learned_weight = alpha
                    mix_geometry_weight = 1.0 - alpha
                hidden_states, lb_metrics = geometric_moe_forward(
                    geo_router=self.geo_router,
                    moe=self.moe,
                    hidden_states=hidden_states,
                    kernel_backend=self.kernel_backend,
                    training=self.training,
                    # Diagnostic probe forwards must not fold their held-out
                    # tokens into the live Lloyd/QB side-state accumulators.
                    update_side_state=not _is_probe and not freeze_routing_state,
                    route_input=geo_route_input,
                    proj_weight=geo_proj_weight,
                    learned_scores=learned_scores,
                    mix_geometry_weight=mix_geometry_weight,
                    mix_learned_weight=mix_learned_weight,
                )
                aux_loss = None
            else:
                # Attach expert_bias to moe for loss-free forward
                self.moe._block_expert_bias = getattr(self, "expert_bias", None)

                if getattr(self, "use_hybrid_v3_router", False):
                    expert_bias = getattr(self, "expert_bias", None)
                    if expert_bias is None:
                        expert_bias = torch.zeros(
                            self.moe.num_experts,
                            device=hidden_states.device,
                            dtype=torch.float32,
                        )
                    (
                        hidden_states,
                        f_k,
                        scores,
                        raw_hidden,
                        topk_indices,
                        bsr,
                        override_rate,
                    ) = hybrid_v3_forward_moe_with_bias(
                        self.moe,
                        hidden_states,
                        expert_bias,
                        self.kernel_backend,
                        self.training,
                        score_activation=self._hybrid_v3_score_activation,
                        gain_normalization=self._hybrid_v3_gain_normalization,
                    )
                    aux_loss = None
                    lb_metrics = {
                        "_f_k": f_k,
                        "_scores": scores,
                        "_expert_counts": torch.bincount(
                            topk_indices.reshape(-1).long(),
                            minlength=self.moe.num_experts,
                        ).detach(),
                        "_bsr": bsr,
                        "_override_rate": override_rate,
                    }
                    if self.training and (not _is_probe or hybrid_v3_bootstrap):
                        with torch.no_grad():
                            accumulate_hybrid_v3_assignments_(
                                self._hybrid_v3_microbatch_centroid_sum,
                                self._hybrid_v3_microbatch_centroid_count,
                                raw_hidden,
                                topk_indices,
                            )
                elif getattr(self, "use_hybrid_v1_router", False):
                    expert_bias = getattr(self, "expert_bias", None)
                    if expert_bias is None:
                        expert_bias = torch.zeros(
                            self.moe.num_experts,
                            device=hidden_states.device,
                            dtype=torch.float32,
                        )
                    (
                        hidden_states,
                        f_k,
                        scores,
                        unit_tokens,
                        topk_indices,
                        bsr,
                        override_rate,
                    ) = hybrid_v1_forward_moe_with_bias(
                        self.moe,
                        hidden_states,
                        expert_bias,
                        self.kernel_backend,
                        self.training,
                        bias_rule=getattr(self, "_formal_v1_bias_rule", "softmax_bias"),
                    )
                    aux_loss = None
                    lb_metrics = {
                        "_f_k": f_k,
                        "_scores": scores,
                        "_expert_counts": torch.bincount(
                            topk_indices.reshape(-1).long(),
                            minlength=self.moe.num_experts,
                        ).detach(),
                        "_bsr": bsr,
                        "_override_rate": override_rate,
                    }
                    if self.training and not _is_probe:
                        with torch.no_grad():
                            hybrid_v1_shadow_accumulate_(
                                self._hybrid_v1_step_centroid_sum,
                                self._hybrid_v1_step_centroid_count,
                                unit_tokens,
                                topk_indices,
                            )
                else:
                    forward_helper = compute_moe_forward_and_aux_loss
                    if getattr(self.config, "sign_bias_score_activation", None) is not None:
                        forward_helper = compute_moe_forward_and_aux_loss_sign_bias
                    elif (
                        self._effective_aux_loss_type in ("loss_free", "loss_free_exploration")
                        and getattr(self.config, "formal_v1_bias_rule", "softmax_bias")
                        != "sigmoid_aligned"
                    ):
                        forward_helper = compute_moe_forward_and_aux_loss_softmax
                    forward_kwargs = dict(
                        config=self.config,
                        moe=self.moe,
                        hidden_states=hidden_states,
                        kernel_backend=self.kernel_backend,
                        training=self.training,
                        exploration_lambda_t=exploration_lambda_t,
                        lyapunov_queue=getattr(self, "lyapunov_queue", None),
                        aux_loss_type_override=self._effective_aux_loss_type,
                    )
                    if forward_helper in (
                        compute_moe_forward_and_aux_loss,
                        compute_moe_forward_and_aux_loss_sign_bias,
                    ):
                        forward_kwargs["collect_expert_counts"] = bool(
                            freeze_routing_state
                            and validation_assignment_counts is not None
                        )
                    hidden_states, aux_loss, lb_metrics = forward_helper(**forward_kwargs)
            self.latest_paper_aux_metrics = {
                key: float(value)
                for key, value in lb_metrics.items()
                if key in _PAPER_AUX_WANDB_KEYS
            }
            if "rv_loss" in lb_metrics:
                self.latest_rv_loss = lb_metrics["rv_loss"]
            if "expert_orth_loss" in lb_metrics:
                self.latest_expert_orth_loss = lb_metrics["expert_orth_loss"]
            # Pick up the per-layer add-on tensor (already coef'd). Stored
            # under a private key by ``_maybe_compute_expert_orth_addon`` only
            # when ``enable_expert_orth_loss=True`` and the active aux_loss_type
            # is not ``expert_div``.
            if "_expert_orth_addon" in lb_metrics:
                self.latest_expert_orth_addon_term = lb_metrics["_expert_orth_addon"]
            if "lyapunov_aux_loss" in lb_metrics:
                self.latest_lyapunov_aux_loss = lb_metrics["lyapunov_aux_loss"]
            # Bias-to-Score Ratio (loss-free types only). The dispatcher
            # populates ``_bsr`` for the active rule-specific loss-free score
            # path when expert_bias is registered and sonicmoe.functional is
            # available. Gated on the
            # router_health flag so non-router-health runs pay zero
            # plumbing cost (the dispatcher's compute is ~2 reductions over
            # an [N, E] tensor, negligible either way).
            if collect_router_health and "_bsr" in lb_metrics:
                _bsr_val = lb_metrics["_bsr"]
                self.latest_bsr = (
                    float(_bsr_val.item())
                    if isinstance(_bsr_val, torch.Tensor)
                    else float(_bsr_val)
                )
            # Top-k Decision Margin (router_health/topk_margin): mean over the
            # current micro-batch's tokens of (p_(k) - p_(k+1)), the gap between
            # the k-th SELECTED and the (k+1)-th REJECTED expert in the
            # probability the model ACTUALLY ROUTES ON -- i.e. how close routing
            # is to flipping a top-k slot (small => unstable boundary, large =>
            # well-separated clusters). Measured live on the training batch from
            # the routing scores this forward already produced (cheap, same
            # family as BSR / override_rate); no fixed anchor needed since it is
            # a single-snapshot distributional statistic averaged over all batch
            # tokens (low variance). Skipped on diagnostic probe forwards
            # (``_is_probe``) so it only ever reflects live training tokens.
            #
            # ``p`` includes the load-balancing bias and uses the SAME gate
            # nonlinearity the model selects with, so the margin reflects the
            # real decision boundary (the bias shifts which expert is k-th vs
            # (k+1)-th, so excluding it would mis-measure flip proximity):
            #   * logit-bias + sigmoid recipe (``_CENTROIDAL_LOGIT_BIAS_TYPES``,
            #     Marin/QB-logit): p = sigmoid(logits + expert_bias).
            #   * E017 sigmoid-aligned loss-free: p = sigmoid(logits) +
            #     expert_bias = ``_scores + expert_bias`` for selection; the
            #     combine weights remain the selected un-biased sigmoid scores.
            #   * DeepSeek-V3 softmax-additive loss-free: p = softmax(logits) +
            #     expert_bias = ``_scores + expert_bias`` (bias is added AFTER
            #     the softmax, exactly as the softmax-additive path selects).
            #   * plain softmax (switch / lyapunov, no bias): p = softmax(logits).
            #   * geometric router: ``_logits`` carries the tempered selection
            #     logit ``(affinity + bias) / gate_temp``; softmax of it gives
            #     softmax((affinity+bias)/gate_temp) -- the same scale the gate
            #     uses, so the margin is comparable to the dense routers' temp-1
            #     scores rather than a near-flat softmax over cosines in [-1,1].
            #     Ranking still matches the cosine power-argmax (positive /gate_temp
            #     scaling is monotone, so the selected top-k is unchanged).
            if collect_router_health and not _is_probe:
                with torch.no_grad():
                    _eb = getattr(self, "expert_bias", None)
                    _bt = getattr(self, "_bias_update_type", None)
                    _logits = lb_metrics.get("_logits", None)
                    _scores = lb_metrics.get("_scores", None)
                    _margin_p = None
                    if (
                        _eb is not None
                        and _bt in _CENTROIDAL_LOGIT_BIAS_TYPES
                        and _logits is not None
                    ):
                        # Logit-scale bias + sigmoid combine (Marin/QB-logit).
                        _margin_p = torch.sigmoid(_logits.float() + _eb.unsqueeze(0))
                    elif _eb is not None:
                        # DeepSeek-V3 softmax-additive: bias is added on the
                        # probability scale, AFTER the softmax.
                        if _scores is not None:
                            _margin_p = _scores.float() + _eb.unsqueeze(0)
                        elif _logits is not None:
                            _margin_p = torch.softmax(_logits.float(), dim=-1) + _eb.unsqueeze(0)
                    else:
                        # No selection bias (switch / lyapunov / geometric):
                        # plain softmax gate. _logits already carries affinity +
                        # bias for the geometric router.
                        if _logits is not None:
                            _margin_p = torch.softmax(_logits.float(), dim=-1)
                        elif _scores is not None:
                            _margin_p = _scores.float()
                    if _margin_p is not None and _margin_p.dim() == 2:
                        _E_m = _margin_p.shape[-1]
                        _k_m = int(getattr(self, "_disagreement_top_k", 1))
                        # Need a (k+1)-th expert to form the boundary gap.
                        if _E_m >= _k_m + 1:
                            _top = _margin_p.topk(_k_m + 1, dim=-1).values  # [m, k+1] desc
                            self.latest_topk_margin = float(
                                (_top[..., _k_m - 1] - _top[..., _k_m]).mean().item()
                            )
            # Override-rate read-out. ``_override_rate`` is left in lb_metrics by
            # the geometric router (always) and by the functional sigmoid-
            # aligned or DeepSeek-V3 softmax-additive loss-free path. Route it
            # to the right ``latest_*`` field:
            #   * diagnostic probe -> latest_val_override_rate (held-out anchor
            #     tokens), for BOTH router types.
            #   * live training    -> latest_override_rate, but only for the
            #     FUNCTIONAL path; the geometric router's live value is surfaced
            #     from its own ``override_rate`` buffer in the model loop (so we
            #     do not double-write the same key).
            if "_override_rate" in lb_metrics:
                _or_val = lb_metrics["_override_rate"]
                _or_f = (
                    float(_or_val.item())
                    if isinstance(_or_val, torch.Tensor)
                    else float(_or_val)
                )
                if is_metrics_probe:
                    self.latest_val_override_rate = _or_f
                elif collect_router_health and not self.use_geometric_router:
                    self.latest_override_rate = _or_f

            # Routing disagreement probe (Temporal Disagreement): the top_k
            # routed-expert SET per anchor token, compared with the previous
            # probe's sets. We report the mean fraction of each token's k
            # experts that CHANGED between probes, equivalently
            #   1 - (1/(m*k)) * sum_i |S_i^(t) ∩ S_i^(t+N)|
            # (set-difference logic; 0.0 = identical routing, 1.0 = disjoint).
            # At top_k == 1 this is exactly 1 - (top-1 overlap), the complement
            # of the old routing-persistence metric.
            #
            # We pull the routing decision from whichever score-ish tensor the
            # dispatcher left us, preferring ``_logits`` when present:
            #   - E017 sigmoid-aligned loss-free: ``_scores`` are sigmoid base
            #     probabilities; bias is added only for the Top-K decision.
            #   - DeepSeek-V3 loss-free (softmax + bias on softmax): only
            #     ``_scores`` is left; bias is added to ``_scores`` before the
            #     top-k to mirror the softmax-additive path.
            #   - quantile_logit loss-free (Marin grug recipe): both
            #     ``_logits`` and ``_scores`` are left. We pick ``_logits``
            #     and add the bias on the logit scale -- which matches what
            #     forward_moe_with_logit_bias_sigmoid actually routes on.
            #   - switch / lyapunov paths leave ``_logits`` only; no bias
            #     to add. ``topk(logits) == topk(softmax(logits))``.
            if (
                is_disagreement_probe
                and disagreement_forward_id is not None
                and self._last_disagreement_forward_id != disagreement_forward_id
            ):
                self._last_disagreement_forward_id = disagreement_forward_id
                with torch.no_grad():
                    if "_logits" in lb_metrics:
                        decision_scores = lb_metrics["_logits"]
                    elif "_scores" in lb_metrics:
                        decision_scores = lb_metrics["_scores"]
                    else:
                        decision_scores = None

                    if decision_scores is not None:
                        # For loss-free paths, mirror forward_moe_with_bias and
                        # add the expert bias before the top-k so the probe
                        # reflects the actual routing decision the model would
                        # make at inference-with-bias.
                        eb = getattr(self, "expert_bias", None)
                        if eb is not None and "_scores" in lb_metrics:
                            decision_scores = decision_scores + eb.unsqueeze(0)
                        # Top-k expert SET per token: [num_tokens, k]. k is
                        # clamped to the available expert count (defensive; in
                        # practice num_experts >> num_experts_per_tok). The set
                        # is order-independent for the intersection below, so we
                        # do not sort the indices.
                        num_experts = decision_scores.shape[-1]
                        k = min(self._disagreement_top_k, num_experts)
                        cur_topk = decision_scores.topk(k, dim=-1).indices.to(
                            self._disagreement_prev_topk.dtype
                        )
                        # Compare against the previous probe's stored top-k set.
                        # Shape mismatch can only happen if the caller passes an
                        # anchor batch whose token count differs from
                        # ``config.router_health_anchor_tokens`` (k is fixed); in
                        # that case we skip this probe and re-init the flag on the
                        # next matching call.
                        prev_shape_matches = self._disagreement_prev_topk.shape == cur_topk.shape
                        prev_indices_valid = prev_shape_matches and _topk_indices_in_bounds(
                            self._disagreement_prev_topk, num_experts
                        )
                        if (
                            bool(self._disagreement_has_prev.item())
                            and prev_shape_matches
                            and prev_indices_valid
                        ):
                            # Per-token intersection size via one-hot membership
                            # over the expert axis (set-based, order-independent):
                            #   |S_cur ∩ S_prev| = sum_e (cur_oh & prev_oh).
                            m = cur_topk.shape[0]
                            cur_oh = torch.zeros(
                                m, num_experts, dtype=torch.bool, device=cur_topk.device
                            )
                            cur_oh.scatter_(1, cur_topk, True)
                            prev_oh = torch.zeros(
                                m, num_experts, dtype=torch.bool, device=cur_topk.device
                            )
                            prev_oh.scatter_(1, self._disagreement_prev_topk, True)
                            inter = (cur_oh & prev_oh).sum(dim=1).float()  # [m], in [0, k]
                            # Temporal Disagreement = 1 - mean(|intersection|/k).
                            self.latest_disagreement = float(
                                1.0 - (inter.mean().item() / float(k))
                            )
                        else:
                            self.latest_disagreement = None
                            if prev_shape_matches and not prev_indices_valid:
                                self._disagreement_has_prev.fill_(False)
                        # In-place buffer update so FSDP / DCP keep tracking
                        # the same storage (mirrors how ``rv_sum_scores`` and
                        # ``ema_load`` are updated elsewhere in this file).
                        if prev_shape_matches:
                            self._disagreement_prev_topk.copy_(cur_topk)
                            self._disagreement_has_prev.fill_(True)
                        else:
                            # Anchor size mismatch: clear the flag so we wait
                            # for the next call with the registered shape
                            # rather than silently emitting a stale compare.
                            self._disagreement_has_prev.fill_(False)

            if (
                freeze_routing_state
                and validation_assignment_counts is not None
                and "_expert_counts" in lb_metrics
            ):
                assignment_row = validation_assignment_counts[int(self.layer_idx)]
                local_counts = lb_metrics["_expert_counts"].detach().to(
                    device=assignment_row.device,
                    dtype=torch.int64,
                )
                if assignment_row.shape != local_counts.shape:
                    raise RuntimeError(
                        "validation assignment-count shape mismatch for layer "
                        f"{self.layer_idx}: expected {tuple(assignment_row.shape)}, "
                        f"got {tuple(local_counts.shape)}"
                    )
                assignment_row.zero_().add_(local_counts)

            if (
                freeze_routing_state
                and ("_scores" in lb_metrics or "_logits" in lb_metrics)
            ):
                scores = lb_metrics.get("_scores")
                if scores is None:
                    scores = torch.softmax(
                        lb_metrics["_logits"], dim=-1, dtype=torch.float32
                    )
                scores_f64 = scores.detach().to(torch.float64)
                self.latest_validation_routing_moments = (
                    scores_f64.sum(dim=0),
                    (scores_f64 * scores_f64).sum(dim=0),
                    int(scores_f64.shape[0]),
                )

            # Update load trackers using f_k from the MoE forward (no recomputation).
            # f_k is GLOBAL (already all-reduced across DP ranks for loss-free
            # paths; rank-local for the switch path -- only used for metrics).
            # Skip during ANY diagnostic probe (disagreement or metrics) so the
            # probe does not pollute training accumulators / bias-update state.
            if self.training and "_f_k" in lb_metrics and not _is_probe:
                with torch.no_grad():
                    f_k = lb_metrics["_f_k"]
                    # EMA load and cumulative counts are kept for metrics only
                    # (load_balance/{max,min,std}, maxvio_global). Bias update
                    # uses per-step accumulated counts (see _step_f_k_sum below).
                    if hasattr(self, "ema_load"):
                        self.ema_load.mul_(1.0 - self._ema_load_alpha).add_(self._ema_load_alpha * f_k)
                    if hasattr(self, "cumulative_expert_counts"):
                        # Per-rank accumulator. ``f_k`` is the GLOBAL
                        # token-fraction-per-expert (all-reduced across DP
                        # ranks for loss-free paths) and ``N`` is the LOCAL
                        # token count for this rank's micro-batch. Summed
                        # across ranks this gives the true global cumulative
                        # counts:
                        #   sum_r f_k_global(t) * N_local(t, r)
                        #     = f_k_global(t) * N_global(t)
                        #     = global_counts(t).
                        # The buffer is therefore NOT a globally-consistent
                        # count by itself; ``maxvio_global`` in
                        # ``get_custom_metrics`` all-reduces the buffer
                        # before computing the violation so the metric is
                        # correct regardless of per-rank N variation.
                        N = residual.view(-1, residual.shape[-1]).shape[0]
                        self.cumulative_expert_counts.add_(f_k * N)
                        global_n = torch.tensor(
                            float(N),
                            device=f_k.device,
                            dtype=torch.float32,
                        )
                        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                            dist.all_reduce(global_n, op=dist.ReduceOp.SUM)
                        micro_expert_counts = (f_k * global_n).detach()
                        self.latest_expert_token_counts = micro_expert_counts
                        # Compute inside the block forward (before FSDP
                        # ``reshard_after_forward``) so we read the buffer
                        # immediately after ``add_``. The parent model loop
                        # used to read ``cumulative_expert_counts`` after the
                        # wrapped block returned, by which time non-persistent
                        # buffers could appear frozen while ``latest_maxvio_batch``
                        # (a Python float) kept updating.
                        self.latest_maxvio_train_history_cumulative = maxvio_from_expert_counts(
                            self.cumulative_expert_counts
                        )
                        self.latest_maxvio_global = self.latest_maxvio_train_history_cumulative
                        self.latest_maxvio_micro_batch_mean = formal_v1_maxvio_from_counts(
                            micro_expert_counts
                        )
                        if hasattr(self, "_formal_v1_optimizer_expert_count_sum"):
                            self._formal_v1_optimizer_expert_count_sum.add_(micro_expert_counts)
                            self._formal_v1_optimizer_micro_batch_count.add_(1)
                            self.latest_maxvio_optimizer_batch_merged = (
                                formal_v1_maxvio_from_counts(
                                    self._formal_v1_optimizer_expert_count_sum
                                )
                            )
                    # Accumulate global f_k across micro-batches for the next
                    # optimizer-step bias update (DeepSeek-V3 style).
                    if hasattr(self, "_step_f_k_sum"):
                        self._step_f_k_sum.add_(f_k)
                        self._step_micro_batch_count.add_(1)
                    # Lyapunov logit-bias variants: accumulate the per-expert
                    # global Sigmoid Variance from this micro-batch. The
                    # forward populates ``_sv_global`` only when the active
                    # ``loss_free_type`` is one of the four ``*_logit``
                    # Lyapunov rules; for any other rule the key is absent
                    # and the buffer (if registered) stays zero.
                    if hasattr(self, "_step_sv_sum") and "_sv_global" in lb_metrics:
                        self._step_sv_sum.add_(lb_metrics["_sv_global"])
                    # Quantile Balancing: stash the per-token QB-input rows
                    # for this micro-batch (rank-local). update_expert_biases
                    # will concatenate the list across micro-batches and run
                    # the alternating quantile solve. The input quantity
                    # MUST match where the forward applied the bias:
                    #   * "quantile"       -> softmax probs ("_scores")
                    #   * "quantile_logit" -> raw logits   ("_logits")
                    _qb_rule = getattr(self, "_bias_update_type", None)
                    if _qb_rule in ("quantile", "quantile_logit"):
                        _qb_key = "_logits" if _qb_rule == "quantile_logit" else "_scores"
                        if _qb_key in lb_metrics:
                            qb_input_micro = lb_metrics[_qb_key]
                            if not isinstance(qb_input_micro, torch.Tensor):
                                qb_input_micro = torch.as_tensor(qb_input_micro)
                            # Reshape to [N_micro, E] in case the dispatcher
                            # left it with leading batch/seq dims, detach
                            # (it already is in the loss-free path but be
                            # defensive), and store in fp32 to keep the
                            # quantile solve numerically well-conditioned
                            # across long accumulation lists.
                            self._step_scores_list.append(
                                qb_input_micro.detach()
                                .reshape(-1, qb_input_micro.shape[-1])
                                .to(torch.float32)
                            )
                    # MaxVio_batch: (max(f_k) - K/n) / (K/n)
                    target = self._target_load_fraction
                    self.latest_maxvio_batch = float((f_k.max() - target) / target)

            # Routing variance: compute the per-batch metric and update the
            # running accumulators that back the global (all-tokens-so-far)
            # metric. Both batch and global metrics are exposed. Skipped
            # during ANY diagnostic probe to keep the probe side-effect-free.
            if (
                collect_rv_metrics
                and rv_forward_id is not None
                and self._last_rv_forward_id != rv_forward_id
                and ("_scores" in lb_metrics or "_logits" in lb_metrics)
                and not _is_probe
                and not freeze_routing_state
            ):
                self._last_rv_forward_id = rv_forward_id
                with torch.no_grad():
                    if "_scores" in lb_metrics:
                        scores = lb_metrics["_scores"]
                    else:
                        scores = torch.softmax(lb_metrics["_logits"], dim=-1, dtype=torch.float32)
                    scores_f64 = scores.to(torch.float64)
                    n_tokens = int(scores.shape[0])

                    # Update running sums on the buffer device.
                    self.rv_sum_scores.add_(scores_f64.sum(dim=0).to(self.rv_sum_scores))
                    self.rv_sum_sq_scores.add_(
                        (scores_f64 * scores_f64).sum(dim=0).to(self.rv_sum_sq_scores)
                    )
                    self.rv_total_token_count.add_(n_tokens)

                    per_expert_var_batch = scores.var(dim=0, correction=0)
                    self.latest_routing_var_batch = float(per_expert_var_batch.mean().item())
                    self.latest_rv_token_count = n_tokens

                    total_n = int(self.rv_total_token_count.item())
                    if total_n > 0:
                        mean_g = self.rv_sum_scores / total_n
                        mean_sq_g = self.rv_sum_sq_scores / total_n
                        per_expert_var_global = (mean_sq_g - mean_g * mean_g).clamp_min(0.0)
                        self.latest_routing_var_global = float(per_expert_var_global.mean().item())
        hidden_states = residual + hidden_states

        outputs = (hidden_states, aux_loss)

        if output_attentions:
            outputs += (attentions,)

        if use_cache:
            outputs += (past_key_values,)

        return outputs


class MoETransformerPreTrainedModel(PreTrainedModel):

    config_class = MoETransformerConfig
    base_model_prefix = 'model'
    supports_gradient_checkpointing = True
    _no_split_modules = ['MoETransformerBlock']
    _supports_cache_class = True

    def __init__(self, *inputs, **kwargs):
        super().__init__(*inputs, **kwargs)

    def _init_weights(
        self,
        module: nn.Module,
        rescale_prenorm_residual: bool = False,
        num_residuals_per_layer: int = 2,
    ):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, 'reset_parameters'):
            if (
                isinstance(module, GeometricPowerRouter)
                and getattr(self.config, "i002_disable_geo_router_reinit_after_to_empty", False)
            ):
                module.reset_runtime_state()
                return
            module.reset_parameters()

        if rescale_prenorm_residual:
            p = None
            if hasattr(module, 'o_proj'):
                p = module.o_proj.weight
            elif hasattr(module, 'down_proj'):
                p = module.down_proj.weight
            if p is not None:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(num_residuals_per_layer * self.config.num_hidden_layers)

    def post_init(self):
        super().post_init()
        for module in self.modules():
            if isinstance(module, MoETransformerBlock):
                module.reset_load_balance_state()


class MoETransformerModel(MoETransformerPreTrainedModel):

    def __init__(
        self,
        config: MoETransformerConfig,
    ) -> MoETransformerModel:
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        # Patch fla.layers.attn to use Flash Attention 3 (Hopper) if requested
        if getattr(config, 'use_flash_attn_3', False):
            if not _FA3_AVAILABLE:
                raise ImportError(
                    "Flash Attention 3 is not available. "
                    "Please install it: cd flash-attention/hopper && python setup.py install"
                )
            import fla.layers.attn as _attn_module
            _attn_module.flash_attn_func = _fa3_flash_attn_func
            _attn_module.flash_attn_varlen_func = _fa3_flash_attn_varlen_func
            logger.warning_once("Flash Attention 3 (Hopper) enabled — patched fla.layers.attn")

        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([MoETransformerBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)

        self.gradient_checkpointing = False
        self.custom_metrics: dict[str, float] = {}
        self._pes_forward_id = 0
        self._rv_forward_id = 0
        self._disagreement_forward_id = 0

        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Unpack[Any],
    ) -> tuple | MoEModelOutputWithPast:
        if output_attentions:
            warnings.warn(
                "`MoETransformerModel` does not support output attention weights now, so `output_attentions` is set to `False`.",
            )
            output_attentions = False
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        collect_pes_metrics = bool(kwargs.get("collect_pes_metrics", False))
        collect_rv_metrics = bool(kwargs.get("collect_rv_metrics", False))
        collect_load_balance_metrics = bool(kwargs.get("collect_load_balance_metrics", False))
        collect_disagreement_metrics = bool(kwargs.get("collect_disagreement_metrics", False))
        freeze_routing_state = bool(kwargs.get("freeze_routing_state", False))
        self.custom_metrics = {}
        self.latest_validation_routing_moments: dict[
            int, tuple[torch.Tensor, torch.Tensor, int]
        ] = {}
        if collect_pes_metrics and not freeze_routing_state:
            self._pes_forward_id += 1
            kwargs["pes_forward_id"] = self._pes_forward_id
        if collect_rv_metrics and not freeze_routing_state:
            self._rv_forward_id += 1
            kwargs["rv_forward_id"] = self._rv_forward_id
        if collect_disagreement_metrics and not freeze_routing_state:
            self._disagreement_forward_id += 1
            kwargs["disagreement_forward_id"] = self._disagreement_forward_id

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is None and inputs_embeds is None:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if use_cache and not isinstance(past_key_values, Cache):
            past_key_values = Cache.from_legacy_cache(past_key_values)

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        # embed positions
        hidden_states = inputs_embeds

        all_hidden_states = () if output_hidden_states else None
        all_attns = () if output_attentions else None
        next_cache = None

        # Accumulate auxiliary loss across layers
        total_aux_loss = 0.0
        num_aux_contributing_layers = 0

        # Centroidal-convergence per-layer values, averaged into model-level means
        # after the layer loop (geometric_routing_blog.md headline series).
        _centroid_align_vals: list[float] = []
        _centroid_align_min_vals: list[float] = []
        _centroid_override_vals: list[float] = []
        _paper_aux_values: dict[str, list[float]] = {
            internal_key: [] for internal_key in _PAPER_AUX_WANDB_KEYS
        }

        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                **kwargs,
            )

            hidden_states = layer_outputs[0]
            aux_loss = layer_outputs[1]

            routing_moments = getattr(
                layer, "latest_validation_routing_moments", None
            )
            if routing_moments is not None:
                self.latest_validation_routing_moments[int(layer.layer_idx)] = (
                    routing_moments
                )

            # Accumulate aux loss
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss
                num_aux_contributing_layers += 1
            for internal_key, metric_template in _PAPER_AUX_WANDB_KEYS.items():
                layer_metrics = getattr(layer, "latest_paper_aux_metrics", {})
                if internal_key not in layer_metrics:
                    continue
                value = float(layer_metrics[internal_key])
                self.custom_metrics[metric_template.replace("XX", f"{layer.layer_idx:02d}")] = value
                _paper_aux_values[internal_key].append(value)
            if collect_pes_metrics and hasattr(layer, "latest_pes") and layer.latest_pes is not None:
                self.custom_metrics[f"pes/layer_{layer.layer_idx:02d}"] = float(layer.latest_pes)
                if "pes/token_sample_size" not in self.custom_metrics:
                    self.custom_metrics["pes/token_sample_size"] = float(layer.latest_pes_token_count)
            if collect_pes_metrics and hasattr(layer, "latest_router_sn") and layer.latest_router_sn is not None:
                self.custom_metrics[f"router_sn/layer_{layer.layer_idx:02d}"] = layer.latest_router_sn
            # router_cond / router_decomp/* / router_top2_gap / query_sn /
            # key_sn intentionally disabled (not logged for any run).
            # ``latest_router_top2_gap`` is no longer populated (see the SVD
            # block above); the emission is dropped so router_top2_gap and its
            # router_top2_gap_per_layer / mean / min / max derivatives are gone.
            if (
                collect_pes_metrics
                and getattr(layer, "latest_functional_router_weight_similarity", None)
                is not None
            ):
                self.custom_metrics[f"functional_router_weight_similarity/layer_{layer.layer_idx:02d}"] = (
                    layer.latest_functional_router_weight_similarity
                )
            if (
                collect_pes_metrics
                and getattr(layer, "latest_geometric_router_direction_similarity", None)
                is not None
            ):
                self.custom_metrics[f"geometric_router_direction_similarity/layer_{layer.layer_idx:02d}"] = (
                    layer.latest_geometric_router_direction_similarity
                )
            if collect_pes_metrics and getattr(layer, "latest_centroid_alignment", None) is not None:
                self.custom_metrics[f"centroidal/alignment/layer_{layer.layer_idx:02d}"] = float(layer.latest_centroid_alignment)
                self.custom_metrics[f"centroidal/alignment_min/layer_{layer.layer_idx:02d}"] = float(layer.latest_centroid_alignment_min)
                _centroid_align_vals.append(float(layer.latest_centroid_alignment))
                _centroid_align_min_vals.append(float(layer.latest_centroid_alignment_min))
            if collect_pes_metrics and getattr(layer, "latest_centroid_override_rate", None) is not None:
                self.custom_metrics[f"centroidal/override_rate/layer_{layer.layer_idx:02d}"] = float(layer.latest_centroid_override_rate)
                _centroid_override_vals.append(float(layer.latest_centroid_override_rate))
            if collect_pes_metrics and hasattr(layer, "latest_router_bias_stats") and layer.latest_router_bias_stats is not None:
                for stat_name, stat_val in layer.latest_router_bias_stats.items():
                    self.custom_metrics[f"router_bias/{stat_name}/layer_{layer.layer_idx:02d}"] = stat_val
            if getattr(layer, "latest_routing_var_batch", None) is not None:
                self.custom_metrics[f"routing_var_batch/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_routing_var_batch)
                )
            if getattr(layer, "latest_routing_var_global", None) is not None:
                self.custom_metrics[f"routing_var_global/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_routing_var_global)
                )
            if hasattr(layer, "latest_rv_loss") and layer.latest_rv_loss is not None:
                self.custom_metrics[f"expert_div/rv_loss/layer_{layer.layer_idx:02d}"] = layer.latest_rv_loss
            if hasattr(layer, "latest_expert_orth_loss") and layer.latest_expert_orth_loss is not None:
                self.custom_metrics[f"expert_div/orth_loss/layer_{layer.layer_idx:02d}"] = layer.latest_expert_orth_loss
            if hasattr(layer, "latest_lyapunov_aux_loss") and layer.latest_lyapunov_aux_loss is not None:
                self.custom_metrics[f"lyapunov/aux_loss/layer_{layer.layer_idx:02d}"] = layer.latest_lyapunov_aux_loss
            if collect_load_balance_metrics and hasattr(layer, "ema_load"):
                ema = layer.ema_load
                self.custom_metrics[f"load_balance/max/layer_{layer.layer_idx:02d}"] = float(ema.max())
                self.custom_metrics[f"load_balance/min/layer_{layer.layer_idx:02d}"] = float(ema.min())
                self.custom_metrics[f"load_balance/std/layer_{layer.layer_idx:02d}"] = float(ema.std())
            if (
                hasattr(layer, "latest_maxvio_train_history_cumulative")
                and layer.latest_maxvio_train_history_cumulative is not None
            ):
                self.custom_metrics[f"maxvio_train_history_cumulative/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_maxvio_train_history_cumulative)
                )
            if (
                hasattr(layer, "latest_maxvio_micro_batch_mean")
                and layer.latest_maxvio_micro_batch_mean is not None
            ):
                self.custom_metrics[f"maxvio_micro_batch_mean/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_maxvio_micro_batch_mean)
                )
            if (
                hasattr(layer, "latest_maxvio_optimizer_batch_merged")
                and layer.latest_maxvio_optimizer_batch_merged is not None
            ):
                self.custom_metrics[f"maxvio_optimizer_batch_merged/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_maxvio_optimizer_batch_merged)
                )
            # Geometric power-router diagnostics (handout §6): override_rate is
            # the fraction of each token's k slots the QB bias flipped vs the
            # raw-cosine choice (-> 0 means the geometry is naturally balanced);
            # load_cv is the coefficient of variation of the DP-global expert
            # load (0 == balanced).
            #
            # ``override_rate`` shares the SAME bias-flip semantics as the
            # functional loss-free path's ``router_health/override_rate`` (both
            # measure the fraction of top-k slots the load-balancing bias flips
            # vs the un-biased choice, per micro-batch), so it is emitted under
            # the SAME ``router_health/override_rate/layer_NN`` key -- this lets a
            # geometric run and a functional run overlay their override_rate on a
            # single W&B panel (they are mutually exclusive per layer:
            # ``latest_override_rate`` is only set on the functional loss-free
            # path, ``geo_router`` only exists on geometric layers). The
            # downstream ``_aggregate_custom_metrics`` then derives the
            # ``router_health/override_rate`` mean and ``*_per_layer/*`` keys.
            if getattr(layer, "use_geometric_router", False) and getattr(layer, "geo_router", None) is not None:
                self.custom_metrics[f"router_health/override_rate/layer_{layer.layer_idx:02d}"] = (
                    float(layer.geo_router.override_rate.item())
                )
                if getattr(layer, "latest_i002_m1_alpha", None) is not None:
                    self.custom_metrics[f"i002_m1/alpha/layer_{layer.layer_idx:02d}"] = (
                        float(layer.latest_i002_m1_alpha)
                    )
                if hasattr(layer.geo_router, "layer_mean"):
                    self.custom_metrics[f"i002_mean/norm/layer_{layer.layer_idx:02d}"] = (
                        float(layer.geo_router.layer_mean.float().norm().item())
                    )
                    if hasattr(layer.geo_router, "layer_mean_token_count"):
                        self.custom_metrics[f"i002_mean/token_count/layer_{layer.layer_idx:02d}"] = (
                            float(layer.geo_router.layer_mean_token_count.item())
                        )
                    if hasattr(layer.geo_router, "layer_mean_load_time_sec"):
                        self.custom_metrics[f"i002_mean/load_time_sec/layer_{layer.layer_idx:02d}"] = (
                            float(layer.geo_router.layer_mean_load_time_sec.item())
                        )
                    if hasattr(layer.geo_router, "layer_mean_source_code"):
                        self.custom_metrics[f"i002_mean/source_code/layer_{layer.layer_idx:02d}"] = (
                            float(layer.geo_router.layer_mean_source_code.item())
                        )
                if hasattr(layer.geo_router, "load_cv"):
                    self.custom_metrics[f"geo_router/load_cv/layer_{layer.layer_idx:02d}"] = (
                        float(layer.geo_router.load_cv.item())
                    )
                if hasattr(layer.geo_router, "centroid_momentum"):
                    self.custom_metrics[f"geo_router/centroid_momentum/layer_{layer.layer_idx:02d}"] = (
                        float(layer.geo_router.centroid_momentum.item())
                    )

            # Router-health diagnostics. BSR is computed in every training
            # micro-batch on loss-free paths (cheap), so we report it whenever
            # the layer has a fresh value. Disagreement is only set on a probe
            # forward (gated by collect_disagreement_metrics).
            if getattr(layer, "latest_bsr", None) is not None:
                self.custom_metrics[f"router_health/bsr/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_bsr)
                )
            # Override-rate: behavioural complement to BSR on the loss-free bias
            # path -- how often the bias actually flips the top-k decision (vs
            # BSR's magnitude ratio). The geometric power-router emits its own
            # bias-flip override_rate under this SAME key above (mutually
            # exclusive per layer), so functional and geometric runs share the
            # one ``router_health/override_rate`` series.
            if getattr(layer, "latest_override_rate", None) is not None:
                self.custom_metrics[f"router_health/override_rate/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_override_rate)
                )
            # Held-out override_rate measured on the fixed validation-anchor probe
            # batch (set only on the metrics probe forward). Separate key from the
            # live training override above so both can be plotted together; covers
            # both the functional loss-free path and the geometric router.
            if getattr(layer, "latest_val_override_rate", None) is not None:
                self.custom_metrics[f"router_health/val_override_rate/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_val_override_rate)
                )
            if getattr(layer, "latest_disagreement", None) is not None:
                self.custom_metrics[f"router_health/disagreement/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_disagreement)
                )
            if getattr(layer, "latest_topk_margin", None) is not None:
                self.custom_metrics[f"router_health/topk_margin/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_topk_margin)
                )
            # Quantile loss-free bias stability diagnostics. Latched on each
            # optimizer step's QB bias update (see ``update_expert_biases``);
            # held between W&B log steps so the value visible at log time is
            # the most recent step's transition.
            if getattr(layer, "latest_bias_cosine_sim", None) is not None:
                self.custom_metrics[f"router_health/bias_cosine_sim/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_bias_cosine_sim)
                )
            if getattr(layer, "latest_bias_relative_mae", None) is not None:
                self.custom_metrics[f"router_health/bias_relative_mae/layer_{layer.layer_idx:02d}"] = (
                    float(layer.latest_bias_relative_mae)
                )

            if use_cache:
                next_cache = layer_outputs[3 if output_attentions else 2]

            if output_attentions:
                all_attns += (layer_outputs[2],)

        # Model-level centroidal-convergence means (across MoE layers that
        # produced a value this probe) -- the headline series for the
        # Centroidal Convergence Hypothesis: ``alignment`` should rise toward 1,
        # ``override_rate`` should fall toward 0.
        if _centroid_align_vals:
            self.custom_metrics["centroidal/alignment/mean"] = (
                sum(_centroid_align_vals) / len(_centroid_align_vals)
            )
            self.custom_metrics["centroidal/alignment_min/mean"] = (
                sum(_centroid_align_min_vals) / len(_centroid_align_min_vals)
            )
        if _centroid_override_vals:
            self.custom_metrics["centroidal/override_rate/mean"] = (
                sum(_centroid_override_vals) / len(_centroid_override_vals)
            )
        for internal_key, metric_template in _PAPER_AUX_WANDB_KEYS.items():
            values = _paper_aux_values[internal_key]
            if values:
                self.custom_metrics[_PAPER_AUX_WANDB_MEAN_KEYS[internal_key]] = (
                    sum(values) / len(values)
                )

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        # Average aux loss across layers that contributed
        if isinstance(total_aux_loss, torch.Tensor) and num_aux_contributing_layers > 0:
            total_aux_loss = total_aux_loss / num_aux_contributing_layers

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_attns, total_aux_loss] if v is not None)

        return MoEModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_attns,
            aux_loss=total_aux_loss if isinstance(total_aux_loss, torch.Tensor) else None,
        )


class MoETransformerForCausalLM(MoETransformerPreTrainedModel, FLAGenerationMixin):

    # transformers >= 5.5 expects a dict mapping {tied_key: source_key}.
    # Older versions accepted a plain list; the dict form works in both.
    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = MoETransformerModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None
        self.aux_loss_coef = config.aux_loss_coef
        self.orth_loss_coef = getattr(config, "orth_loss_coef", 0.0)
        self.aux_loss_type = getattr(config, "aux_loss_type", "switch")

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def get_custom_metrics(self):
        return getattr(self.model, "custom_metrics", {})

    def get_validation_routing_moments(
        self,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, int]]:
        return getattr(self.model, "latest_validation_routing_moments", {})

    @torch.no_grad()
    def snapshot_router_weights(self) -> None:
        """Snapshot each MoE layer's current router weight into ``_prev_router_weight``.

        Call this BEFORE ``optimizers.step()`` every training step. The snapshot
        captures W_{t-1} so the next router-SVD probe (post-step) can compute
        the single-step update ``delta_W = W_t - W_{t-1}`` for the spectral
        decomposition. Cost is one fp32 clone of (num_experts, hidden) per MoE
        layer per step, which is negligible at 1024x32 scale.
        """
        for layer in self.model.layers:
            moe = getattr(layer, "moe", None)
            if moe is None:
                continue
            router = getattr(moe, "router", None)
            if router is None or not hasattr(router, "weight"):
                continue
            W = router.weight
            # For DTensor / sharded params, ``.detach()`` keeps the same layout;
            # the router is small enough that we expect it to be replicated, but
            # ``full_tensor()`` is a safe fallback if available.
            if hasattr(W, "full_tensor"):
                try:
                    W = W.full_tensor()
                except Exception:
                    W = router.weight
            layer._prev_router_weight = W.detach().float().clone()

    @torch.no_grad()
    def update_geometric_routers(self, step: int | None = None) -> None:
        """Solve each geometric power-router's side-state (bias + centroids).

        Call this AFTER ``optimizers.step()`` in the training loop (alongside
        ``update_expert_biases``). Each geometric MoE layer runs one Lloyd sweep
        ``bias -> barycenter -> bias``:
          * solves its load-balancing bias exactly by Quantile Balancing on the
            cosine scores accumulated over this optimizer step (warm-started,
            DP-all-reduced),
          * steps its centroids toward the balanced-cell barycenter (Lloyd) by
            EMA at the schedule's momentum for ``step``, then re-normalizes, and
          * re-solves the bias against the UPDATED centroids so the
            (centroids, bias) pair is mutually consistent for the next forward
            (gated by ``geo_router_resolve_bias_post_centroid``, default on).
        ``step`` (1-based) drives the centroid-momentum warm-up schedule; pass
        ``train_state.step``. No-op unless ``config.moe_geometric_router`` is
        set. See ``geometric_power_router.GeometricPowerRouter.update_state``.
        """
        if not getattr(self.config, "moe_geometric_router", False):
            return
        for layer in self.model.layers:
            geo = getattr(layer, "geo_router", None)
            if geo is not None:
                geo.update_state(step)

    @torch.no_grad()
    def hybrid_v3_bootstrap_required(self) -> bool:
        """Return whether a fresh I008 run still needs its one real-batch bootstrap."""
        if not getattr(self.config, "moe_hybrid_v3_router", False):
            return False
        required = False
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v3_router", False):
                continue
            if bool(layer.hybrid_v3_bootstrap_complete.item()):
                continue
            router = layer.moe.router
            rows = router.weight.full_tensor() if DTensor is not None and isinstance(router.weight, DTensor) else router.weight
            centroids_to_router_targets(rows.detach().float())
            bias = getattr(layer, "expert_bias", None)
            if bias is not None and torch.count_nonzero(bias).item() != 0:
                raise RuntimeError("I008 bootstrap requires zero learned Sign-Bias")
            required = True
        return required

    @torch.no_grad()
    def bootstrap_hybrid_v3_routers(self) -> None:
        """Commit first-real-batch I008 centroids and learned linear-router rows."""
        if not getattr(self.config, "moe_hybrid_v3_router", False):
            return
        for layer in self.model.layers:
            if (
                not getattr(layer, "use_hybrid_v3_router", False)
                or bool(layer.hybrid_v3_bootstrap_complete.item())
            ):
                continue
            sums = layer._hybrid_v3_microbatch_centroid_sum.detach().clone()
            counts = layer._hybrid_v3_microbatch_centroid_count.detach().clone()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)

            weight = layer.moe.router.weight
            is_dtensor = DTensor is not None and isinstance(weight, DTensor)
            original_rows = weight.full_tensor() if is_dtensor else weight
            centroids, router_rows = bootstrap_hybrid_v3_router_state(
                original_rows.detach().float(), sums, counts
            )
            if is_dtensor:
                replicated = DTensor.from_local(
                    router_rows.to(weight.to_local().device),
                    device_mesh=weight.device_mesh,
                    placements=[Replicate() for _ in weight.placements],
                    run_check=False,
                )
                sharded = replicated.redistribute(
                    device_mesh=weight.device_mesh,
                    placements=weight.placements,
                )
                weight.to_local().copy_(sharded.to_local().to(weight.to_local().dtype))
            else:
                weight.copy_(router_rows.to(weight.dtype))
            layer.hybrid_v3_centroids.copy_(
                centroids.to(layer.hybrid_v3_centroids.dtype)
            )
            layer._hybrid_v3_microbatch_centroid_sum.zero_()
            layer._hybrid_v3_microbatch_centroid_count.zero_()
            layer.hybrid_v3_bootstrap_complete.fill_(True)

    @torch.no_grad()
    def update_hybrid_v3_centroids_after_microbatch(self) -> None:
        """Apply one I008 raw-hidden centroid EMA after the current microbatch."""
        if not getattr(self.config, "moe_hybrid_v3_router", False):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v3_router", False):
                continue
            if not hasattr(layer, "_hybrid_v3_interval_start_centroids"):
                layer._hybrid_v3_interval_start_centroids = (
                    layer.hybrid_v3_centroids.detach().float().clone()
                )
            sums = layer._hybrid_v3_microbatch_centroid_sum.detach().clone()
            counts = layer._hybrid_v3_microbatch_centroid_count.detach().clone()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            next_centroids = next_hybrid_v3_centroids(
                layer.hybrid_v3_centroids,
                sums,
                counts,
                momentum=layer._hybrid_v3_centroid_momentum,
            )
            layer.hybrid_v3_centroids.copy_(next_centroids)
            layer._hybrid_v3_microbatch_centroid_sum.zero_()
            layer._hybrid_v3_microbatch_centroid_count.zero_()

    @torch.no_grad()
    def snapshot_hybrid_v3_router_state(self) -> None:
        """Snapshot I008 learned router weights before the ordinary optimizer."""
        if not getattr(self.config, "moe_hybrid_v3_router", False):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v3_router", False):
                continue
            router = getattr(getattr(layer, "moe", None), "router", None)
            if router is None or getattr(router, "weight", None) is None:
                continue
            weight = router.weight
            snapshot_weight = (
                weight.full_tensor()
                if DTensor is not None and isinstance(weight, DTensor)
                else weight
            )
            layer._hybrid_v3_prev_router_weight = (
                snapshot_weight.detach().float().clone()
            )
            if not hasattr(layer, "_hybrid_v3_interval_start_centroids"):
                layer._hybrid_v3_interval_start_centroids = (
                    layer.hybrid_v3_centroids.detach().float().clone()
                )

    @torch.no_grad()
    def snapshot_hybrid_v1_router_state(self) -> None:
        """Snapshot Hybrid V1 rows/centroids before ``optimizers.step()``."""
        if not getattr(self.config, "moe_hybrid_v1_router", False):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v1_router", False):
                continue
            moe = getattr(layer, "moe", None)
            router = getattr(moe, "router", None)
            if router is None or getattr(router, "weight", None) is None:
                continue
            W = router.weight
            if DTensor is not None and isinstance(W, DTensor):
                snapshot_w = W.full_tensor()
            else:
                snapshot_w = W
            layer._hybrid_v1_prev_router_weight = snapshot_w.detach().float().clone()
            layer._hybrid_v1_prev_centroids = (
                layer.hybrid_v1_shadow_centroids.detach().float().clone()
            )

    @torch.no_grad()
    def project_cosine_routers(self) -> None:
        """Retract each cosine-router weight onto the unit sphere (row-wise).

        Call this AFTER ``optimizers.step()`` (alongside ``update_expert_biases``
        / ``update_geometric_routers``). For every functional MoE layer running
        the cosine router, renormalize each router row ``r_j`` to unit L2 norm
        over the hidden dim. This is the manifold retraction that makes the
        gradient-trained router geometric-like: the forward already measures a
        cosine (rows are normalized in ``_router_logits``), so this step does
        not change the routing VALUE, but it pins the stored parameter to the
        sphere so the optimizer cannot let row norms drift -- removing the
        effective-LR decay / norm-growth dynamic that an unconstrained
        normalized weight suffers. No-op unless ``config.moe_cosine_router`` or
        ``config.moe_hybrid_v1_router``.

        FSDP2 shards parameters on dim 0 (experts), so each row (over the hidden
        dim) is intact on its owning rank and the per-row renormalize is a purely
        LOCAL op -- we operate on ``to_local()`` for sharded DTensor params (and
        on the tensor directly when replicated / non-distributed).
        """
        if not (
            getattr(self.config, "moe_cosine_router", False)
            or getattr(self.config, "moe_hybrid_v1_router", False)
        ):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_cosine_router", False):
                continue
            moe = getattr(layer, "moe", None)
            router = getattr(moe, "router", None)
            if router is None or getattr(router, "weight", None) is None:
                continue
            W = router.weight
            local = W.to_local() if hasattr(W, "to_local") else W
            # Renormalize in fp32 for a stable norm, write back in the param dtype.
            local.copy_(
                nn.functional.normalize(local.float(), dim=-1, eps=1e-8).to(local.dtype)
            )

    @torch.no_grad()
    def update_hybrid_v1_routers(self, step: int | None = None) -> None:
        """Apply the I006 shadow-centroid/direct-or-anchor post-step update."""
        if not getattr(self.config, "moe_hybrid_v1_router", False):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v1_router", False):
                continue
            moe = getattr(layer, "moe", None)
            router = getattr(moe, "router", None)
            if router is None or getattr(router, "weight", None) is None:
                continue
            if not hasattr(layer, "_hybrid_v1_prev_router_weight"):
                continue

            sums = layer._hybrid_v1_step_centroid_sum.detach().clone()
            counts = layer._hybrid_v1_step_centroid_count.detach().clone()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)

            old_centroids = layer._hybrid_v1_prev_centroids.to(
                layer.hybrid_v1_shadow_centroids.device
            )
            next_centroids = hybrid_v1_next_centroids(
                old_centroids,
                sums.to(old_centroids.device),
                counts.to(old_centroids.device),
                momentum=getattr(layer, "_hybrid_v1_centroid_momentum", 0.95),
            )

            W = router.weight
            is_dtensor = DTensor is not None and isinstance(W, DTensor)
            opt_w = W.full_tensor() if is_dtensor else W
            updated = hybrid_v1_apply_router_update(
                layer._hybrid_v1_prev_router_weight.to(opt_w.device),
                opt_w.detach(),
                old_centroids.to(opt_w.device),
                next_centroids.to(opt_w.device),
                lambda_=getattr(layer, "_hybrid_v1_lambda", 0.05),
                rule=getattr(layer, "_hybrid_v1_update_rule", "direct"),
            )
            if is_dtensor:
                replicate_placements = [Replicate() for _ in W.placements]
                updated_replicated = DTensor.from_local(
                    updated.to(W.to_local().device),
                    device_mesh=W.device_mesh,
                    placements=replicate_placements,
                    run_check=False,
                )
                updated_sharded = updated_replicated.redistribute(
                    device_mesh=W.device_mesh,
                    placements=W.placements,
                )
                W.to_local().copy_(updated_sharded.to_local().to(W.to_local().dtype))
            else:
                W.copy_(updated.to(W.dtype))
            layer.hybrid_v1_shadow_centroids.copy_(
                next_centroids.to(layer.hybrid_v1_shadow_centroids.dtype)
            )
            layer._hybrid_v1_step_centroid_sum.zero_()
            layer._hybrid_v1_step_centroid_count.zero_()
            delattr(layer, "_hybrid_v1_prev_router_weight")
            delattr(layer, "_hybrid_v1_prev_centroids")

    @torch.no_grad()
    def finish_hybrid_v3_optimizer_interval(
        self, optimizer_step_applied: bool
    ) -> None:
        """Apply I008 Direct/Anchor after Sign-Bias, or clear a skipped interval."""
        if not getattr(self.config, "moe_hybrid_v3_router", False):
            return
        for layer in self.model.layers:
            if not getattr(layer, "use_hybrid_v3_router", False):
                continue
            start_name = "_hybrid_v3_interval_start_centroids"
            weight_name = "_hybrid_v3_prev_router_weight"
            if optimizer_step_applied and hasattr(layer, weight_name):
                router = getattr(getattr(layer, "moe", None), "router", None)
                if router is None or getattr(router, "weight", None) is None:
                    raise RuntimeError("I008 router weight is unavailable after optimizer step")
                old_centroids = getattr(layer, start_name)
                old_target = centroids_to_router_targets(old_centroids)
                next_target = centroids_to_router_targets(layer.hybrid_v3_centroids)
                weight = router.weight
                is_dtensor = DTensor is not None and isinstance(weight, DTensor)
                optimized_weight = weight.full_tensor() if is_dtensor else weight
                updated = apply_hybrid_v3_router_update(
                    getattr(layer, weight_name).to(optimized_weight.device),
                    optimized_weight.detach(),
                    old_target.to(optimized_weight.device),
                    next_target.to(optimized_weight.device),
                    lambda_=layer._hybrid_v3_lambda,
                    rule=layer._hybrid_v3_update_rule,
                )
                if is_dtensor:
                    replicated = DTensor.from_local(
                        updated.to(weight.to_local().device),
                        device_mesh=weight.device_mesh,
                        placements=[Replicate() for _ in weight.placements],
                        run_check=False,
                    )
                    sharded = replicated.redistribute(
                        device_mesh=weight.device_mesh,
                        placements=weight.placements,
                    )
                    weight.to_local().copy_(sharded.to_local().to(weight.to_local().dtype))
                else:
                    weight.copy_(updated.to(weight.dtype))
            if hasattr(layer, start_name):
                delattr(layer, start_name)
            if hasattr(layer, weight_name):
                delattr(layer, weight_name)

    @torch.no_grad()
    def update_expert_biases(
        self,
        step: int | None = None,
        peak_lr: float | None = None,
        warmup_steps: int | None = None,
        stable_steps: int | None = None,
        decay_steps: int | None = None,
        decay_type: str = "linear",
        min_lr_factor: float = 0.0,
    ):
        """
        Update expert biases for Loss-Free load balancing (DeepSeek-V3 §2.1.2).
        Call this AFTER optimizer.step() in the training loop.

        For each loss-free layer, adjusts the router bias based on the
        difference between actual per-step expert load (averaged over the
        micro-batches that fed into this optimizer step) and the uniform
        target K/E. Counts are aggregated globally across DP ranks at the
        forward time so all ranks apply identical bias updates.

        The WSD-scheduled variants ``loss_free_type="lyapunov_rms_norm_wsd"``
        and ``loss_free_type="lyapunov_post_rms_norm_wsd"`` require the
        schedule parameters (``step``, ``peak_lr``, ``warmup_steps``,
        ``stable_steps``, ``decay_steps``, ``decay_type``, ``min_lr_factor``)
        to be passed in from the training loop. All other rules ignore these
        arguments.
        """
        if self.aux_loss_type not in ("loss_free", "loss_free_exploration"):
            return
        for layer in self.model.layers:
            if not hasattr(layer, '_effective_aux_loss_type'):
                continue
            if layer._effective_aux_loss_type not in ("loss_free", "loss_free_exploration"):
                continue
            if not hasattr(layer, '_bias_update_alpha'):
                continue
            if not hasattr(layer, 'expert_bias'):
                continue
            if not hasattr(layer, '_step_f_k_sum'):
                continue
            n_micro = int(layer._step_micro_batch_count.item())
            if n_micro <= 0:
                continue
            # Average global f_k across micro-batches in this optimizer step
            avg_f_k = layer._step_f_k_sum / float(n_micro)
            target = layer._target_load_fraction
            error = target - avg_f_k  # positive = underloaded, needs more tokens
            alpha = layer._bias_update_alpha
            bias = layer.expert_bias
            rule = layer._bias_update_type
            if rule == "rms_norm":
                apply_rms_norm_expert_bias_update_(
                    bias,
                    layer._step_f_k_sum,
                    layer._step_micro_batch_count,
                    target_load_fraction=target,
                    alpha=alpha,
                )
                continue
            elif rule == "sign":
                bias.add_(alpha * torch.sign(error))
            elif rule in ("quantile", "quantile_logit"):
                # Quantile Balancing (kexue.fm/archives/11619). Run T
                # alternating quantile iterations on the per-token QB-input
                # matrix accumulated over this optimizer step, warm-starting
                # from the current bias. The new bias OVERWRITES the current
                # one (not an additive step), then we all-reduce-mean it
                # across DP ranks so every rank ends the step with an
                # identical bias.
                #
                # The two variants differ ONLY in what the accumulated
                # tensor represents (and therefore where the forward
                # applied the bias):
                #   * "quantile":        s = softmax(router_logits)
                #                        (bias added to softmax probs;
                #                         DeepSeek-V3 §2.1.2 path)
                #   * "quantile_logit":  s = router_logits
                #                        (bias added to logits + sigmoid
                #                         combine; Marin grug / blog path)
                # ``quantile_bias_update`` itself is agnostic.
                if not getattr(layer, "_step_scores_list", None):
                    # No QB inputs were accumulated (e.g. first step before
                    # any forward, or inference-only). Skip update; reset
                    # accumulators below.
                    pass
                else:
                    qb_input = torch.cat(layer._step_scores_list, dim=0)  # [N_step, E]
                    new_bias = quantile_bias_update(
                        scores=qb_input,
                        expert_bias=bias,
                        top_k=layer.moe.top_k,
                        num_iters=getattr(layer, "_bias_qb_iters", 1),
                    )
                    # All-reduce-mean across DP ranks so each rank's locally-
                    # solved bias is averaged into a single global bias. This
                    # preserves the invariant (shared by every other bias rule
                    # in this method) that all ranks apply identical biases at
                    # the next step's forward.
                    if (
                        dist.is_available()
                        and dist.is_initialized()
                        and dist.get_world_size() > 1
                    ):
                        dist.all_reduce(new_bias, op=dist.ReduceOp.SUM)
                        new_bias.div_(float(dist.get_world_size()))
                    # Mean-center: adding the same constant to every expert
                    # bias is a no-op for top-k routing in both QB recipes
                    # (logit argmax and softmax+bias argmax both depend only
                    # on pairwise differences). Pins the bias mean at 0 for
                    # stability/logging instead of letting it drift over long
                    # runs.
                    new_bias.sub_(new_bias.mean())
                    # Router-health: track structural stability of the
                    # loss-free expert bias beta across consecutive
                    # optimizer steps. ``bias`` here still holds beta_t
                    # (the bias the model just used at step t); ``new_bias``
                    # is beta_{t+1}, the bias the next step will use. Both
                    # have any mean-centering already applied, so we are
                    # comparing the actual values the forward will see.
                    #
                    #   * cosine sim : are the same experts being penalized
                    #     / favored from one step to the next? Should rise
                    #     toward ~1.0 and stay there.
                    #   * relative MAE: scale-invariant per-step travel
                    #     distance. After warmup should decay to a small
                    #     stable baseline (typically <5%).
                    #
                    # Compute in fp32 for numerical stability; first step
                    # (beta_t == 0) is skipped to avoid division by zero.
                    _b_old = bias.detach().to(torch.float32)
                    _b_new = new_bias.detach().to(torch.float32)
                    _old_norm = _b_old.norm()
                    _new_norm = _b_new.norm()
                    if _old_norm > 0 and _new_norm > 0:
                        layer.latest_bias_cosine_sim = float(
                            (_b_old @ _b_new / (_old_norm * _new_norm)).item()
                        )
                    else:
                        layer.latest_bias_cosine_sim = None
                    _denom = _b_old.abs().sum() + 1e-8
                    if _b_old.abs().sum() > 0:
                        layer.latest_bias_relative_mae = float(
                            ((_b_new - _b_old).abs().sum() / _denom).item()
                        )
                    else:
                        layer.latest_bias_relative_mae = None
                    bias.copy_(new_bias)
                # Free the accumulator regardless of whether we updated, so
                # we don't leak memory across steps.
                layer._step_scores_list = []
            elif rule in ("smebu", "smebu_logit"):
                # Soft-clamped Momentum Expert Bias Updates (Trinity Large),
                # proactive Lyapunov form (uses Q_{t+1}, i.e. the queue AFTER
                # the current step's imbalance has been folded in). This is
                # the exact-drift recursion for the Lyapunov energy
                # L = 1/2 sum_k Q_k^2 (the lagged Q_t form is the linearized
                # upper-bound version that drops the g^2 cross-term).
                #
                # Per optimizer step t (in order, no information leakage --
                # g_t comes from this step's forward, which used b_t):
                #   g_k(t)       = (target - f_k(t)) / target
                #   g_tilde_k(t) = tanh(gamma * g_k(t)) - mean_j tanh(gamma * g_j(t))
                #   Q_{t+1}      = (1 - beta) * Q_t + beta * g_tilde(t)
                #   bias        += alpha * Q_{t+1}                    (smebu)
                #   bias        += mc(alpha * Q_{t+1} * SV)            (smebu_logit)
                # `target = K/E`, so g_k = error / target where
                # error = target - avg_f_k (computed above).
                # Mean-centering of Q_{t+1} is implicit: g_tilde is already
                # mean-zero by construction, so the EMA of mean-zero inputs
                # starting from Q_0 = 0 stays mean-zero.
                #
                # ``smebu_logit`` differs from ``smebu`` ONLY in the bias step:
                # the forward uses logit-bias + sigmoid combine (Marin grug
                # recipe), and the bias step is scaled per-expert by the
                # Sigmoid Variance SV_k = mean_i sigma(z+b)(1-sigma(z+b))
                # (derivative of the sigmoid surrogate). The product
                # ``Q * SV`` is not mean-zero in general, so we mean-center
                # the FINAL step to keep the bias mean-free.
                gamma = layer._bias_smebu_gamma
                beta = layer._bias_smebu_beta
                Q = layer.bias_smebu_queue
                g = error / float(target)
                g_tilde = torch.tanh(gamma * g)
                g_tilde = g_tilde - g_tilde.mean()
                Q.mul_(1.0 - beta).add_(beta * g_tilde)
                if rule == "smebu_logit":
                    avg_sv = layer._step_sv_sum / float(n_micro)
                    bias_step = alpha * Q * avg_sv
                    bias_step = bias_step - bias_step.mean()
                    bias.add_(bias_step)
                    layer._step_sv_sum.zero_()
                else:
                    bias.add_(alpha * Q)
            elif rule in (
                "lyapunov_sign",
                "lyapunov_rms_norm",
                "lyapunov_rms_norm_wsd",
                "lyapunov_lf_raw",
                "lyapunov_post_rms_norm",
                "lyapunov_post_rms_norm_wsd",
                "lyapunov_post_tanh",
                "lyapunov_rms_norm_logit",
                "lyapunov_post_rms_norm_logit",
                "lyapunov_post_tanh_logit",
            ):
                # Proactive Lyapunov-style bias update. Q is an EMA of the
                # (transformed) imbalance signal, advanced BEFORE the bias
                # step so the bias step uses Q_{t+1}:
                #   g_t        = transform(error_t)        (rule-specific)
                #   Q_{t+1}    = (1 - beta) * Q_t + beta * g_t
                #   Q_{t+1}   <- mean-center(Q_{t+1})       (spec rules only)
                #   bias      += alpha * Phi(Q_{t+1})       (rule-specific)
                # This is the exact-drift gradient of the Lyapunov energy
                # L = 1/2 sum_k Q_k^2 with respect to b_{k,t}; the lagged
                # variant (bias step on Q_t) corresponds to minimizing the
                # linearized drift upper bound, which drops the g^2 cross
                # term in (L_{t+1} - L_t).
                #
                # Causality: g_t was produced by this step's forward, which
                # used bias b_t (set at end of the previous step). The new
                # bias b_{t+1} is applied at step t+1's forward, so no future
                # information is consumed.
                if rule == "lyapunov_sign":
                    g = torch.sign(error)
                elif rule in (
                    "lyapunov_lf_raw",
                    "lyapunov_post_rms_norm",
                    "lyapunov_post_rms_norm_wsd",
                    "lyapunov_post_rms_norm_logit",
                ):
                    g = error
                elif rule in ("lyapunov_post_tanh", "lyapunov_post_tanh_logit"):
                    # Normalized per-expert violation (target = K/E):
                    #   g_k = (target - f_k) / target
                    g = error / float(target)
                else:
                    # ``lyapunov_rms_norm`` and ``lyapunov_rms_norm_logit``
                    # (and the WSD wrapper) pre-normalize g by RMS(error).
                    rms = (error ** 2).mean().sqrt().clamp(min=1e-8)
                    g = error / rms

                if rule == "lyapunov_rms_norm_wsd":
                    if step is None or peak_lr is None or warmup_steps is None \
                            or stable_steps is None or decay_steps is None:
                        raise ValueError(
                            "loss_free_type='lyapunov_rms_norm_wsd' requires the WSD "
                            "schedule kwargs (step, peak_lr, warmup_steps, stable_steps, "
                            "decay_steps[, decay_type, min_lr_factor]) to be passed to "
                            "update_expert_biases()."
                        )
                    alpha_t, beta_t = _compute_lyapunov_wsd_alpha_beta(
                        step=step,
                        peak_lr=float(peak_lr),
                        alpha_ratio=layer._bias_lyapunov_alpha_lr_ratio,
                        beta_ratio=layer._bias_lyapunov_beta_lr_ratio,
                        warmup_steps=int(warmup_steps),
                        stable_steps=int(stable_steps),
                        decay_steps=int(decay_steps),
                        decay_type=decay_type,
                        min_lr_factor=float(min_lr_factor),
                    )
                    alpha = alpha_t
                    beta = beta_t
                elif rule == "lyapunov_post_rms_norm_wsd":
                    if step is None or peak_lr is None or warmup_steps is None \
                            or stable_steps is None or decay_steps is None:
                        raise ValueError(
                            "loss_free_type='lyapunov_post_rms_norm_wsd' requires "
                            "the WSD schedule kwargs (step, peak_lr, warmup_steps, "
                            "stable_steps, decay_steps[, decay_type, min_lr_factor]) "
                            "to be passed to update_expert_biases()."
                        )
                    alpha = _compute_lyapunov_post_wsd_alpha(
                        step=step,
                        peak_lr=float(peak_lr),
                        warmup_steps=int(warmup_steps),
                        stable_steps=int(stable_steps),
                        decay_steps=int(decay_steps),
                        decay_type=decay_type,
                        min_lr_factor=float(min_lr_factor),
                    )
                    beta = layer._bias_lyapunov_beta
                else:
                    beta = layer._bias_lyapunov_beta
                Q = layer.bias_lyapunov_queue

                # Step 1: advance the queue to Q_{t+1} using this step's g.
                Q.mul_(1.0 - beta).add_(beta * g)

                # Step 2: mean-center Q_{t+1} for the spec-literal variants.
                # For rules whose g is mean-zero (error has sum_k error_k = 0
                # because sum_k f_k = K and target = K/E), this is a no-op in
                # exact arithmetic and acts as numerical hygiene only. Skipped
                # for lyapunov_sign / lyapunov_lf_raw whose g is NOT mean-zero
                # by construction -- mean-centering those would change their
                # semantics.
                if rule in (
                    "lyapunov_rms_norm",
                    "lyapunov_rms_norm_wsd",
                    "lyapunov_post_rms_norm",
                    "lyapunov_post_rms_norm_wsd",
                    "lyapunov_post_tanh",
                    "lyapunov_rms_norm_logit",
                    "lyapunov_post_rms_norm_logit",
                    "lyapunov_post_tanh_logit",
                ):
                    Q.sub_(Q.mean())

                # Step 3: bias step using Q_{t+1}. Compute the per-expert
                # "direction" Phi(Q_{t+1}) first; for the ``*_logit`` rules
                # we then multiply element-wise by the step-averaged Sigmoid
                # Variance SV_k (derivative of the sigmoid surrogate at the
                # bias the forward actually used). The product Phi(Q) * SV
                # is not mean-zero in general, so we mean-center the final
                # step to keep the bias mean-free across optimizer steps.
                is_logit_variant = rule in (
                    "lyapunov_rms_norm_logit",
                    "lyapunov_post_rms_norm_logit",
                    "lyapunov_post_tanh_logit",
                )
                if rule in (
                    "lyapunov_post_rms_norm",
                    "lyapunov_post_rms_norm_wsd",
                    "lyapunov_post_rms_norm_logit",
                ):
                    rms_q = (Q**2).mean().sqrt().clamp(min=1e-8)
                    phi_Q = Q / rms_q
                elif rule in ("lyapunov_post_tanh", "lyapunov_post_tanh_logit"):
                    # Q has just been mean-centered above, so applying the
                    # tanh squash directly is equivalent to tanh(gamma * (Q -
                    # mean(Q))).
                    gamma = layer._bias_lyapunov_gamma
                    phi_Q = torch.tanh(gamma * Q)
                else:
                    phi_Q = Q

                if is_logit_variant:
                    avg_sv = layer._step_sv_sum / float(n_micro)
                    bias_step = alpha * phi_Q * avg_sv
                    bias_step = bias_step - bias_step.mean()
                    bias.add_(bias_step)
                    layer._step_sv_sum.zero_()
                else:
                    bias.add_(alpha * phi_Q)
            else:
                raise ValueError(
                    f"Unknown loss_free_type / bias update rule: {rule!r}"
                )
            # Reset per-step accumulator
            layer._step_f_k_sum.zero_()
            layer._step_micro_batch_count.zero_()

    @deprecate_kwarg("num_logits_to_keep", version="4.50", new_name="logits_to_keep")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | None = 0,
        training_iteration: int | None = None,
        **kwargs: Unpack[Any],
    ) -> tuple | MoECausalLMOutputWithPast:
        validation_fused_linear_ce = bool(kwargs.pop("validation_fused_linear_ce", False))
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        exploration_lambda_t = None
        if (
            self.aux_loss_type == "loss_free_exploration"
            and training_iteration is not None
            and self.training
        ):
            lam = getattr(self.config, "exploration_lambda", 1.0)
            exploration_lambda_t = min(
                lam / math.sqrt(max(training_iteration, 1)), 1.0
            )
            kwargs["exploration_lambda_t"] = exploration_lambda_t

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0] if not return_dict else outputs.last_hidden_state
        aux_loss = outputs.aux_loss if return_dict else outputs[-1] if len(outputs) > 4 else None

        if exploration_lambda_t is not None:
            self.model.custom_metrics["exploration/lambda_t"] = exploration_lambda_t

        use_fused_linear_ce = bool(self.config.fuse_linear_cross_entropy or validation_fused_linear_ce)
        chunked_ce = bool(getattr(self.config, "chunked_torch_cross_entropy", False)) and not use_fused_linear_ce
        logits = None if (use_fused_linear_ce or chunked_ce) else self.lm_head(hidden_states[:, -logits_to_keep:])

        loss = None
        orth_loss = None
        lm_loss = None
        if labels is not None:
            if getattr(self, 'criterion', None) is None:
                if use_fused_linear_ce:
                    criterion = FusedLinearCrossEntropyLoss(use_l2warp=self.config.use_l2warp)
                elif self.config.fuse_cross_entropy:
                    criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    criterion = nn.CrossEntropyLoss()
            else:
                criterion = self.criterion
            labels = labels.to(hidden_states.device)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), 1)
            if use_fused_linear_ce:
                loss = criterion(hidden_states, labels, self.lm_head.weight, self.lm_head.bias)
            elif chunked_ce:
                if self.config.use_l2warp:
                    raise NotImplementedError(
                        "chunked_torch_cross_entropy does not support use_l2warp"
                    )
                flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
                flat_labels = labels.reshape(-1)
                total_loss = flat_hidden.new_zeros(())
                total_count = flat_hidden.new_zeros(())
                chunk_size = int(getattr(self.config, "chunked_torch_cross_entropy_size", 1024))
                for start in range(0, flat_hidden.size(0), chunk_size):
                    end = min(start + chunk_size, flat_hidden.size(0))
                    chunk_labels = flat_labels[start:end]
                    valid = chunk_labels != criterion.ignore_index
                    if not valid.any():
                        continue
                    chunk_logits = F.linear(flat_hidden[start:end], self.lm_head.weight, self.lm_head.bias)
                    total_loss = total_loss + F.cross_entropy(
                        chunk_logits,
                        chunk_labels,
                        ignore_index=criterion.ignore_index,
                        reduction="sum",
                    )
                    total_count = total_count + valid.sum().to(dtype=total_count.dtype)
                loss = total_loss / total_count.clamp_min(1)
            else:
                loss = criterion(logits.view(labels.numel(), -1), labels.view(-1))
                loss = l2_warp(loss, logits) if self.config.use_l2warp else loss

            loss, orth_loss, lm_loss = combine_aux_loss(
                loss=loss,
                aux_loss=aux_loss,
                config=self.config,
                model_layers=self.model.layers,
                training=self.training,
                training_iteration=training_iteration,
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return MoECausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else None,
            hidden_states=outputs.hidden_states if return_dict else None,
            attentions=outputs.attentions if return_dict else None,
            aux_loss=aux_loss,
            orth_loss=orth_loss,
            lm_loss=lm_loss,
        )
