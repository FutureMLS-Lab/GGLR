import warnings as _warnings
import os as _os

from transformers.configuration_utils import PretrainedConfig as _PretrainedConfig
if not hasattr(_PretrainedConfig, '_orig_standardize_rope_params'):
    _orig_srp = getattr(_PretrainedConfig, 'standardize_rope_params', None)
    if _orig_srp is not None:
        def _safe_standardize_rope_params(self):
            if not hasattr(self, 'max_position_embeddings'):
                return
            _orig_srp(self)
        _PretrainedConfig._orig_standardize_rope_params = _orig_srp
        _PretrainedConfig.standardize_rope_params = _safe_standardize_rope_params


# Tolerate API drift in fla.layers.attn.Attention across fla versions.
# Older flame bundled fla 0.4.0 accepts kwargs like use_output_gate, gate_fn,
# elementwise_affine, gate_logit_normalizer that newer fla 0.5.0 removed. We
# silently drop unsupported kwargs at construction time so model code stays
# version-agnostic. A warning is emitted only when a dropped kwarg has a
# behavior-changing value (e.g. use_output_gate=True), so default-valued
# drops are silent.
try:
    import inspect as _inspect

    import fla.layers.attn as _fla_attn
    if _os.environ.get("FLAME_ALIGN_VERSION_ROPE", "") == "1":
        import fla.modules.rotary as _fla_rotary
        if not getattr(_fla_rotary, '_torch_rotary_fallback_installed', False):
            _orig_rotary_embedding = _fla_rotary.rotary_embedding

            def _torch_rotary_embedding(
                x,
                cos,
                sin,
                interleaved=False,
                inplace=False,
                seqlen_offsets=0,
                cu_seqlens=None,
            ):
                if cu_seqlens is not None:
                    raise NotImplementedError(
                        "Torch rotary fallback does not support variable-length rotary embedding"
                    )
                if not isinstance(seqlen_offsets, int) or seqlen_offsets != 0:
                    raise NotImplementedError(
                        "Torch rotary fallback does not support nonzero sequence offsets"
                    )
                y = _fla_rotary.rotary_embedding_ref(
                    x, cos[: x.shape[1]], sin[: x.shape[1]], interleaved
                )
                if inplace:
                    x.copy_(y)
                    return x
                return y

            _torch_rotary_embedding._orig = _orig_rotary_embedding
            _fla_rotary.rotary_embedding = _torch_rotary_embedding
            _fla_rotary._torch_rotary_fallback_installed = True

    _orig_attn_init = _fla_attn.Attention.__init__
    if not getattr(_orig_attn_init, '_kwargs_filter_installed', False):
        _attn_allowed = set(
            _inspect.signature(_orig_attn_init).parameters.keys()
        ) - {'self'}
        # kwargs whose non-default value materially changes behavior
        _attn_warn_when_dropped_truthy = {'use_output_gate'}

        def _safe_attn_init(self, *args, **kwargs):
            dropped = {
                k: kwargs.pop(k)
                for k in list(kwargs.keys())
                if k not in _attn_allowed
            }
            if dropped:
                meaningful = [
                    k for k in dropped
                    if k in _attn_warn_when_dropped_truthy and dropped[k]
                ]
                if meaningful:
                    _warnings.warn(
                        f"fla.layers.attn.Attention does not accept "
                        f"{meaningful} (your fla version dropped these kwargs). "
                        f"Falling back to default behavior; the corresponding "
                        f"feature will be DISABLED. All dropped kwargs: "
                        f"{list(dropped.keys())}",
                        stacklevel=2,
                    )
            return _orig_attn_init(self, *args, **kwargs)

        _safe_attn_init._kwargs_filter_installed = True
        _safe_attn_init._orig = _orig_attn_init
        _fla_attn.Attention.__init__ = _safe_attn_init
except ImportError:
    pass

_modules = [
    'custom_models.sba',
    'custom_models.universal_transformer',
    'custom_models.loop_transformer',
    'custom_models.kimi_linear',
    'custom_models.moe_transformer',
    'custom_models.moe_loop_transformer',
    'custom_models.mole',
    'custom_models.mole_loop',
    'custom_models.mole_parscale',
    'custom_models.parscale',
]

import importlib as _importlib
for _mod in _modules:
    try:
        _importlib.import_module(_mod)
    except (ImportError, ModuleNotFoundError) as _e:
        _warnings.warn(f"Skipping {_mod}: {_e}")
