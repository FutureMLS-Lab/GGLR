"""Pre-phase-2 singular-value normalization.

One-shot transform applied to a model immediately after loading a phase-1
checkpoint and before phase-2 training begins. Currently supports:

  - ``none``      : no-op (default).
  - ``spectral``  : rescale every constrained weight matrix W so its spectral
                    norm equals R = R(d_out, d_in, mode, scaler), reusing the
                    radius helper from MuonSpectralSphere
                    (``custom_components.muon_spectral_sphere._compute_R``).
  - ``random``    : run SVD on W, replace every singular value with an iid
                    sample from U(0, 2R) (so the mean matches spectral's R),
                    then reconstruct W = U diag(s_new) V^T. Preserves the
                    left/right singular vector subspaces of the phase-1
                    checkpoint while randomizing the spectrum.
  - ``constant_one`` : run SVD, set every singular value to 1.0 (literal),
                    reconstruct W = U V^T. R / radius_mode / radius_scaler are
                    ignored. Result is the nearest semi-orthogonal matrix to
                    the phase-1 weight; spectral norm = 1.

The matrix scope matches Muon / SSO's ``default_is_muon`` predicate: 2-D
attention / FFN / router weights and 3-D MoE expert tensors. For 3-D expert
tensors of shape ``[E, d_out, d_in]`` we normalize each expert's slice
independently (each expert gets the same R, since d_out/d_in are shared).

Distributed handling: parameters arrive as DTensors under FSDP. We gather to
the full tensor on every rank (replicated compute — matches the
``distributed_muon`` pattern), run the transform, then write the result back
into the local shard. The op runs under ``torch.no_grad`` and only touches
the parameter ``.data`` storage, so optimizer state / autograd are unaffected.
"""

from __future__ import annotations

import logging
from typing import Iterable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, distribute_tensor

from .muon_spectral_sphere import _VALID_RADIUS_MODES, _compute_R

logger = logging.getLogger(__name__)

VALID_METHODS = ("none", "spectral", "random", "constant_one")

_SKIP_KEYS = ("embeddings", "lm_head", "model.norm")
_EPS = 1e-12


def _is_target(name: str, p: torch.Tensor) -> bool:
    if p.ndim < 2:
        return False
    return not any(k in name for k in _SKIP_KEYS)


def _full(p: torch.Tensor) -> torch.Tensor:
    if isinstance(p, DTensor):
        return p.full_tensor()
    return p.data


def _write_back(p: torch.Tensor, new_full: torch.Tensor) -> None:
    if isinstance(p, DTensor):
        new_dt = distribute_tensor(new_full, p.device_mesh, p.placements)
        p.to_local().copy_(new_dt.to_local())
    else:
        p.data.copy_(new_full)


@torch.no_grad()
def _spectral_rescale_2d(W: torch.Tensor, R: float) -> torch.Tensor:
    sigma = torch.linalg.matrix_norm(W.float(), ord=2)
    return (W.float() * (R / sigma.clamp_min(_EPS))).to(W.dtype)


@torch.no_grad()
def _spectral_rescale_3d(W: torch.Tensor, R: float) -> torch.Tensor:
    # W: [E, d_out, d_in]. Per-expert spectral norm.
    Wf = W.float().clone()
    for e in range(Wf.shape[0]):
        sigma = torch.linalg.matrix_norm(Wf[e], ord=2)
        Wf[e].mul_(R / sigma.clamp_min(_EPS))
    return Wf.to(W.dtype)


@torch.no_grad()
def _constant_one_sv_2d(W: torch.Tensor) -> torch.Tensor:
    # W <- U V^T (every singular value set to 1.0). R is ignored.
    Wf = W.float()
    U, _, Vh = torch.linalg.svd(Wf, full_matrices=False)
    return (U @ Vh).to(W.dtype)


@torch.no_grad()
def _constant_one_sv_3d(W: torch.Tensor) -> torch.Tensor:
    Wf = W.float().clone()
    for e in range(Wf.shape[0]):
        U, _, Vh = torch.linalg.svd(Wf[e], full_matrices=False)
        Wf[e] = U @ Vh
    return Wf.to(W.dtype)


@torch.no_grad()
def _random_sv_2d(W: torch.Tensor, R: float, generator: torch.Generator | None) -> torch.Tensor:
    Wf = W.float()
    U, _, Vh = torch.linalg.svd(Wf, full_matrices=False)
    k = min(Wf.shape)
    s_new = torch.rand(k, device=Wf.device, dtype=Wf.dtype, generator=generator) * (2.0 * R)
    return ((U * s_new) @ Vh).to(W.dtype)


@torch.no_grad()
def _random_sv_3d(W: torch.Tensor, R: float, generator: torch.Generator | None) -> torch.Tensor:
    # W: [E, d_out, d_in]. Per-expert SVD with independently sampled spectra.
    Wf = W.float().clone()
    for e in range(Wf.shape[0]):
        U, _, Vh = torch.linalg.svd(Wf[e], full_matrices=False)
        k = min(Wf.shape[1], Wf.shape[2])
        s_new = torch.rand(k, device=Wf.device, dtype=Wf.dtype, generator=generator) * (2.0 * R)
        Wf[e] = (U * s_new) @ Vh
    return Wf.to(W.dtype)


@torch.no_grad()
def apply_pre_phase2_sv_normalize(
    model_parts: Iterable[nn.Module],
    *,
    method: str,
    radius_mode: str,
    radius_scaler: float,
    random_seed: int = 0,
) -> int:
    """Apply pre-phase-2 singular-value normalization in place.

    Args:
        model_parts: iterable of model shards (flame's ``model_parts`` list).
        method: one of ``VALID_METHODS``.
        radius_mode: one of ``_VALID_RADIUS_MODES`` (spectral_mup / spectral_kaiming / align_adam_rms).
        radius_scaler: multiplicative scaler ``c`` for R.

    Returns:
        Number of parameter tensors that were normalized.
    """
    if method == "none":
        return 0
    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown phase-2 SV normalize method {method!r}; "
            f"must be one of {VALID_METHODS}"
        )
    if radius_mode not in _VALID_RADIUS_MODES:
        raise ValueError(
            f"Unknown radius_mode {radius_mode!r}; must be one of {_VALID_RADIUS_MODES}"
        )

    n = 0
    rank0 = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
    # Seed a CPU generator so every rank samples the same spectrum (the full
    # tensor is replicated across ranks before write-back, so spectra must
    # match to keep shards consistent).
    gen = torch.Generator(device="cpu")
    gen.manual_seed(random_seed)
    for model in model_parts:
        for name, p in model.named_parameters():
            if not _is_target(name, p):
                continue
            full = _full(p)
            if full.ndim == 2:
                d_out, d_in = full.shape
                R = _compute_R(d_out, d_in, radius_scaler, radius_mode)
                if method == "spectral":
                    new_full = _spectral_rescale_2d(full, R)
                elif method == "constant_one":
                    new_full = _constant_one_sv_2d(full.cpu()).to(full.device)
                else:  # random
                    new_full = _random_sv_2d(full.cpu(), R, gen).to(full.device)
            elif full.ndim == 3:
                _, d_out, d_in = full.shape
                R = _compute_R(d_out, d_in, radius_scaler, radius_mode)
                if method == "spectral":
                    new_full = _spectral_rescale_3d(full, R)
                elif method == "constant_one":
                    new_full = _constant_one_sv_3d(full.cpu()).to(full.device)
                else:  # random
                    new_full = _random_sv_3d(full.cpu(), R, gen).to(full.device)
            else:
                continue
            _write_back(p, new_full)
            n += 1
            if rank0:
                logger.info(
                    "[phase2-sv-norm] %s shape=%s R=%.4g (mode=%s, scaler=%g)",
                    name, tuple(full.shape), R, radius_mode, radius_scaler,
                )
    if rank0:
        logger.info(
            "[phase2-sv-norm] method=%s normalized %d tensors "
            "(radius_mode=%s, radius_scaler=%g)",
            method, n, radius_mode, radius_scaler,
        )
    return n
