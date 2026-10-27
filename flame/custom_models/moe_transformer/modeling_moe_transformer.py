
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
)
from custom_components.moe_load_balance import (
    compute_moe_forward_and_aux_loss,
    combine_aux_loss,
)
from fla.layers.attn import Attention
from custom_models.moe_transformer.configuration_moe_transformer import MoETransformerConfig
from custom_models.moe_transformer.geometric_power_router_formal_v3 import (
    GeometricPowerRouter,
    geometric_moe_forward,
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






@dataclass
class MoEModelOutputWithPast(BaseModelOutputWithPast):
    """Model output with auxiliary loss for MoE."""
    aux_loss: torch.FloatTensor | None = None


@dataclass
class MoECausalLMOutputWithPast(CausalLMOutputWithPast):
    """CausalLM output with auxiliary loss for MoE."""
    aux_loss: torch.FloatTensor | None = None
    # LM-only objective (CE, but WITHOUT aux_loss_coef * aux_loss).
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
        self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps, elementwise_affine=True,
        )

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
                self.use_geometric_router = True
                self.geo_router = GeometricPowerRouter(
                    num_experts=config.num_experts,
                    hidden_size=config.hidden_size,
                    top_k=config.num_experts_per_tok,
                    centroid_momentum=config.geo_router_centroid_momentum,
                    bias_update_alpha=getattr(config, "geo_router_bias_update_alpha", 0.001),
                )
                _router = getattr(self.moe, "router", None)
                if (
                    _router is not None
                    and getattr(_router, "weight", None) is not None
                ):
                    _router.weight.requires_grad_(False)

            # Geometric layers carry NO aux-loss state: balance comes from the
            # geometric router's own QB bias buffer (updated post optimizer-step),
            # and the forward bypasses the functional aux-loss path. So when this
            # layer uses the geometric router we skip registering loss-free
            # side buffers even if a non-trivial ``aux_loss_type`` is set
            # for the OTHER (functional) MoE layers.
            _register_aux_buffers = not self.use_geometric_router

            # Loss-free bias: heuristic bias added to softmax scores before topK
            # (DeepSeek-V3 §2.1.2). The bias is updated AFTER optimizer.step()
            # using per-step token counts averaged over micro-batches.
            if _register_aux_buffers and effective_type == "loss_free":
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

            # EMA load tracker: tracks smoothed per-expert token fractions
            target_load = config.num_experts_per_tok / config.num_experts
            self._target_load_fraction = target_load

    @torch.no_grad()
    def reset_load_balance_state(self) -> None:
        if hasattr(self, "expert_bias"):
            self.expert_bias.zero_()
        if hasattr(self, "_step_f_k_sum"):
            self._step_f_k_sum.zero_()
        if hasattr(self, "_step_micro_batch_count"):
            self._step_micro_batch_count.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: tuple[torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        **kwargs: Unpack[Any],
    ) -> tuple[torch.FloatTensor, ...]:
        freeze_routing_state = bool(kwargs.pop("freeze_routing_state", False))
        routing_state_frozen = freeze_routing_state

        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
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
                hidden_states, lb_metrics = geometric_moe_forward(
                    geo_router=self.geo_router,
                    moe=self.moe,
                    hidden_states=hidden_states,
                    kernel_backend=self.kernel_backend,
                    training=self.training,
                    # Evaluation leaves the Lloyd/QB side-state unchanged.
                    update_side_state=not routing_state_frozen,
                )
                aux_loss = None
            else:
                # Attach expert_bias to moe for loss-free forward
                self.moe._block_expert_bias = getattr(self, "expert_bias", None)

                hidden_states, aux_loss, lb_metrics = compute_moe_forward_and_aux_loss(
                    config=self.config,
                    moe=self.moe,
                    hidden_states=hidden_states,
                    kernel_backend=self.kernel_backend,
                    training=self.training,
                )

            # Update load trackers using f_k from the MoE forward (no recomputation).
            # f_k is GLOBAL (already all-reduced across DP ranks for loss-free
            # paths; rank-local for the switch path -- only used for metrics).
            # Evaluation and bootstrap forwards do not update training trackers.
            if self.training and "_f_k" in lb_metrics and not routing_state_frozen:
                with torch.no_grad():
                    f_k = lb_metrics["_f_k"]
                    # Accumulate global f_k across micro-batches for the next
                    # optimizer-step bias update (DeepSeek-V3 style).
                    if hasattr(self, "_step_f_k_sum"):
                        self._step_f_k_sum.add_(f_k)
                        self._step_micro_batch_count.add_(1)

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

            # Accumulate aux loss
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss
                num_aux_contributing_layers += 1


            if use_cache:
                next_cache = layer_outputs[3 if output_attentions else 2]

            if output_attentions:
                all_attns += (layer_outputs[2],)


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

    @torch.no_grad()
    def update_geometric_routers(self) -> None:
        """Apply the Online K-means sign-bias update after the optimizer step."""
        if not getattr(self.config, "moe_geometric_router", False):
            return
        for layer in self.model.layers:
            geo = getattr(layer, "geo_router", None)
            if geo is not None:
                geo.update_state()


    @torch.no_grad()
    def update_expert_biases(self):
        """
        Update expert biases for Loss-Free load balancing (DeepSeek-V3 §2.1.2).
        Call this AFTER optimizer.step() in the training loop.

        For each loss-free layer, adjusts the router bias based on the
        difference between actual per-step expert load (averaged over the
        micro-batches that fed into this optimizer step) and the uniform
        target K/E. Counts are aggregated globally across DP ranks at the
        forward time so all ranks apply identical bias updates.

        """
        if self.aux_loss_type != "loss_free":
            return
        for layer in self.model.layers:
            if not hasattr(layer, '_effective_aux_loss_type'):
                continue
            if layer._effective_aux_loss_type != "loss_free":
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
            bias.add_(alpha * torch.sign(error))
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
        **kwargs: Unpack[Any],
    ) -> tuple | MoECausalLMOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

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

        chunked_ce = bool(getattr(self.config, "chunked_torch_cross_entropy", False))
        logits = None if (self.config.fuse_linear_cross_entropy or chunked_ce) else self.lm_head(hidden_states[:, -logits_to_keep:])

        loss = None
        lm_loss = None
        if labels is not None:
            if getattr(self, 'criterion', None) is None:
                if self.config.fuse_linear_cross_entropy:
                    criterion = FusedLinearCrossEntropyLoss(use_l2warp=self.config.use_l2warp)
                elif self.config.fuse_cross_entropy:
                    criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    criterion = nn.CrossEntropyLoss()
            else:
                criterion = self.criterion
            labels = labels.to(hidden_states.device)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), 1)
            if self.config.fuse_linear_cross_entropy:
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

            loss, lm_loss = combine_aux_loss(
                loss=loss,
                aux_loss=aux_loss,
                config=self.config,
                training=self.training,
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
            lm_loss=lm_loss,
        )
