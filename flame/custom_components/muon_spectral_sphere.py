"""Muon + Spectral Sphere optimizer.

Implements steepest descent on the **spectral sphere** for 2-D weight matrices
and 3-D MoE expert tensors, following the Spectral Sphere Optimizer (SSO):

    Tian Xie et al., "Controlled LLM Training on Spectral Sphere",
    arXiv:2601.08393, https://github.com/Unakar/Spectral-Sphere-Optimizer

For each constrained weight matrix ``W in R^{d_out x d_in}`` we maintain
``||W||_2 = R = sqrt(d_out / d_in) * radius_scaler`` (per-matrix; per-expert
for 3-D MoE tensors). The per-step update is:

    M     <- beta * M + (1 - beta) * G                            # EMA momentum
    M_hat <- ((1-beta)*G + beta*M) / ||.||_F                      # Nesterov + Frobenius normalize
    sigma, u, v <- power_iter(W, v_cache)                          # leading singular triple
    W     <- (R / sigma) * W                                       # pre-update retraction
    Theta <- u v^T                                                 # tangent projector
    lambda* <- bracket+bisect on
                  h(l) = <Theta, msign(M_hat + l Theta)> ~ 0
              warm-started by prev_lambda
    Phi   <- msign(M_hat + lambda* Theta)
    W     <- W - lr * R * Phi                                       # mu-P scaled update

This module also handles the AdamW branch internally (embeddings, lm_head,
norms, 1-D params), mirroring the structure of ``muon_v2.Muon``.

Distributed handling: 2-D DTensors are gathered to full tensor on every rank
(``distributed_muon``-style replicated compute), the SSO step runs locally,
then the local shard is taken back and packed into the DTensor. 3-D MoE expert
tensors that are sharded along the expert dim require no gather: each rank
runs SSO on its local experts in batched form.

The Newton-Schulz ``msign`` routines are reused from ``muon_v2`` so we share
the existing 5-step quintic implementation (bf16) and the per-expert batched
variant.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor.placement_types import Placement, Shard
from torch.optim import Optimizer

from .distributed.utils import construct_shard_mesh, get_slices_of_dtensor
from .muon_v2 import (
    COMM_DTYPE,
    _zeropower_via_newtonschulz5,
    _zeropower_via_newtonschulz5_batched,
)


def _placements_are_dim0_shard_or_replicate(placements: tuple[Placement, ...]) -> bool:
    """Predicate: every placement is ``Shard(0)`` or ``Replicate()``.

    When this holds for a DTensor, ``p.to_local()`` returns a contiguous
    block along dim 0 (the expert dim for 3-D MoE expert tensors), and
    operating on that local shard is identical to operating on the
    corresponding slice of the full tensor — i.e. per-expert SSO is
    naturally embarrassingly parallel across ranks. No collective is needed
    in either gather or scatter direction.
    """
    for p in placements:
        if isinstance(p, Replicate):
            continue
        if isinstance(p, Shard) and p.dim == 0:
            continue
        return False
    return True


def _can_process_locally(p: torch.Tensor) -> bool:
    """Plain tensors: trivially yes. DTensors: yes iff Shard(0)/Replicate only."""
    if not isinstance(p, DTensor):
        return True
    return _placements_are_dim0_shard_or_replicate(p.placements)


# ---------------------------------------------------------------------------
# Spectral radius scalers (paper §4.2 + Eq. 16). Per-layer R determines both
# the on-sphere weight scale and the per-step update magnitude (||DeltaW||_2
# = lr * R). Selectable via job_config.optimizer.mss_radius_mode.
#
# Reasoning for our default (spectral_mup):
#   - paper §4.2 Fig.6 ablation shows spectral_mup beats align_adam_rms;
#   - cleanest theoretical interpretation (mu-P-aligned RMS->RMS operator
#     norm invariance);
#   - downside: very small R for routers (R = sqrt(num_experts/hidden) ~ 0.18
#     for num_experts=32, hidden=1024) -> small router updates. Use
#     mss_router_lr_mult to compensate, or switch to spectral_kaiming which
#     enforces R >= 1 for d_out << d_in cases.
# ---------------------------------------------------------------------------


_VALID_RADIUS_MODES = ("spectral_mup", "spectral_kaiming", "align_adam_rms")


def _compute_R(d_out: int, d_in: int, scaler: float, mode: str) -> float:
    """Return the spectral-sphere target radius R for a (d_out, d_in) matrix.

    Paper Eq. 16:
      - spectral_mup     : R = c * sqrt(d_out / d_in)              (default)
      - align_adam_rms   : R = c * sqrt(max(d_out, d_in)) * 0.2
      - spectral_kaiming : R = c * sqrt(max(1, d_out / d_in))
                           Specifically targets bottleneck layers where
                           d_out << d_in (e.g. MoE routers): R >= 1 instead
                           of shrinking with the aspect ratio.
    """
    if mode == "spectral_mup":
        return scaler * math.sqrt(d_out / d_in)
    elif mode == "align_adam_rms":
        return scaler * math.sqrt(max(d_out, d_in)) * 0.2
    elif mode == "spectral_kaiming":
        return scaler * math.sqrt(max(1.0, d_out / d_in))
    else:
        raise ValueError(
            f"Unknown radius mode {mode!r}; must be one of {_VALID_RADIUS_MODES}"
        )

logger = logging.getLogger(__name__)


# Skip-set is intentionally identical to ``custom_components.muon_v2.default_is_muon``
# so that the spectral-sphere optimizer constrains the same set of params Muon
# does (attention + FFN + router 2-D + MoE 3-D experts), and the AdamW branch
# owns embeddings / lm_head / model norms / 1-D params.
# "scaling_": factored rotation×scaling MoE scaling vectors → AdamW, never the
# spectral-sphere optimizer (see rotational_scaling_moe.SCALING_PARAM_PREFIX).
_SKIP_KEYS = ("embeddings", "lm_head", "model.norm", "scaling_")


def default_is_msphere(name: str, x: torch.Tensor) -> bool:
    """Predicate: should this param be optimized on the spectral sphere?"""
    return x.ndim >= 2 and not any(key in name for key in _SKIP_KEYS)


def get_default_msphere_param_groups(
    model: nn.Module,
    is_msphere_func=default_is_msphere,
) -> list[dict[str, Any]]:
    """Return param groups partitioned into the spectral-sphere branch and the
    internal-AdamW branch, mirroring ``get_default_muon_param_groups``.

    Layout::

        [
            {"params": [...], "names": [...], "use_msphere": True},
            {"params": [...],                 "use_msphere": False},
        ]

    The names list is parallel to params on the spectral-sphere group; we use
    it to compute ``R = sqrt(d_out/d_in)`` per-matrix and (for 3-D MoE expert
    tensors) per-expert via the last two dims of ``param.shape``.
    """
    msphere_params: list[nn.Parameter] = []
    msphere_names: list[str] = []
    other_params: list[nn.Parameter] = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_msphere_func(n, p):
            msphere_params.append(p)
            msphere_names.append(n)
        else:
            other_params.append(p)
    return [
        {
            "params": msphere_params,
            "names": msphere_names,
            "use_msphere": True,
        },
        {
            "params": other_params,
            "use_msphere": False,
        },
    ]


# ---------------------------------------------------------------------------
# Numerical helpers — power iteration, retraction, bisection solver
# ---------------------------------------------------------------------------


@torch.no_grad()
def _power_iteration(
    W: torch.Tensor,
    v0: torch.Tensor | None,
    *,
    max_steps: int,
    rel_tol: float = 1e-3,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bilateral power iteration on a 2-D matrix.

    Per paper §5.2 ("Mixed-Precision"): the inner matvecs run in bf16 for
    HBM-bandwidth efficiency; only the final ``(sigma, u, v)`` is returned in
    fp32 so that downstream consumers (Theta = u v^T, retraction, etc.) keep
    fp32 precision where it matters.

    Args:
        W: 2-D ``[d_out, d_in]`` matrix.
        v0: optional warm-start right singular vector ``[d_in]``.
        max_steps: hard cap on iterations.
        rel_tol: early-exit when ``|sigma_t - sigma_{t-1}| / sigma_t < rel_tol``.
        eps: numerical epsilon for normalisation.

    Returns: ``(sigma, u, v)`` with shapes ``[]``, ``[d_out]``, ``[d_in]`` in fp32.
    """
    Wb = W.to(COMM_DTYPE)
    d_out, d_in = Wb.shape
    if v0 is None or v0.numel() != d_in:
        v = torch.randn(d_in, device=W.device, dtype=COMM_DTYPE)
    else:
        v = v0.to(COMM_DTYPE)
    v = v / v.norm().clamp_min(eps)
    sigma_prev = torch.zeros((), device=W.device, dtype=COMM_DTYPE)
    u = torch.zeros(d_out, device=W.device, dtype=COMM_DTYPE)
    for _ in range(max_steps):
        u = Wb @ v
        u = u / u.norm().clamp_min(eps)
        v = Wb.T @ u
        sigma = v.norm().clamp_min(eps)
        v = v / sigma
        if torch.abs(sigma - sigma_prev) <= rel_tol * sigma:
            sigma_prev = sigma
            break
        sigma_prev = sigma
    # Promote to fp32 for downstream use.
    return sigma_prev.float(), u.float(), v.float()


@torch.no_grad()
def _power_iteration_batched(
    W: torch.Tensor,
    v0: torch.Tensor | None,
    *,
    max_steps: int,
    rel_tol: float = 1e-3,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-expert bilateral power iteration on a 3-D ``[E, M, N]`` tensor (bf16
    inner loop, fp32 outputs)."""
    Wb = W.to(COMM_DTYPE)
    E, M, N = Wb.shape
    if v0 is None or v0.shape != (E, N):
        v = torch.randn(E, N, device=W.device, dtype=COMM_DTYPE)
    else:
        v = v0.to(COMM_DTYPE)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(eps)
    sigma_prev = torch.zeros(E, device=W.device, dtype=COMM_DTYPE)
    u = torch.zeros(E, M, device=W.device, dtype=COMM_DTYPE)
    for _ in range(max_steps):
        u = torch.bmm(Wb, v.unsqueeze(-1)).squeeze(-1)  # [E, M]
        u = u / u.norm(dim=1, keepdim=True).clamp_min(eps)
        v = torch.bmm(Wb.transpose(-1, -2), u.unsqueeze(-1)).squeeze(-1)  # [E, N]
        sigma = v.norm(dim=1).clamp_min(eps)
        v = v / sigma.unsqueeze(-1)
        # Global early-exit: all experts converged.
        if bool((torch.abs(sigma - sigma_prev) <= rel_tol * sigma).all()):
            sigma_prev = sigma
            break
        sigma_prev = sigma
    return sigma_prev.float(), u.float(), v.float()


def _msign_2d(M: torch.Tensor, steps: int) -> torch.Tensor:
    """msign for a 2-D matrix using the existing muon_v2 quintic NS in bf16,
    cast back to ``M.dtype``."""
    out = _zeropower_via_newtonschulz5(M.to(COMM_DTYPE), steps=steps)
    return out.to(M.dtype)


def _msign_3d(M: torch.Tensor, steps: int) -> torch.Tensor:
    """Per-expert msign for a 3-D ``[E, M, N]`` tensor (batched NS in bf16)."""
    out = _zeropower_via_newtonschulz5_batched(M.to(COMM_DTYPE), steps=steps)
    return out.to(M.dtype)


@torch.no_grad()
def _h_lambda_2d_with_phi(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    lam: float,
    msign_steps: int,
) -> tuple[float, torch.Tensor]:
    """Compute h(lam) and the underlying ``Phi = msign(M_hat + lam*Theta)``.

    Returning both lets the caller cache the last ``Phi`` so the post-bisection
    final ``msign`` evaluation can be skipped (saves ~1 msign per param/step).
    """
    Phi = _msign_2d(M_hat + lam * Theta, msign_steps)
    return float((Theta * Phi).sum()), Phi


@torch.no_grad()
def _h_lambda_2d(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    lam: float,
    msign_steps: int,
) -> float:
    """Convenience wrapper that drops the cached Phi (used by the bracket
    search where we don't need the matrix)."""
    h, _ = _h_lambda_2d_with_phi(M_hat, Theta, lam, msign_steps)
    return h


@torch.no_grad()
def _h_lambda_3d_with_phi(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    lam: torch.Tensor,
    msign_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert (h_e(lam_e), Phi_e). ``lam`` is shape ``[E]``."""
    arg = M_hat + lam.view(-1, 1, 1) * Theta
    Phi = _msign_3d(arg, msign_steps)
    return (Theta * Phi).sum(dim=(-1, -2)), Phi


@torch.no_grad()
def _h_lambda_3d(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    lam: torch.Tensor,
    msign_steps: int,
) -> torch.Tensor:
    h, _ = _h_lambda_3d_with_phi(M_hat, Theta, lam, msign_steps)
    return h


@torch.no_grad()
def _solve_lambda_2d(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    *,
    init: float,
    bracket_hi: float,
    tol: float,
    max_iter: int,
    max_expand: int,
    msign_steps: int,
) -> tuple[float, torch.Tensor]:
    """Bracket-and-bisect root finder for ``h(lam) = 0`` (single matrix).

    ``h`` is monotonically non-decreasing in ``lam`` (paper Theorem A.2) and
    transitions from -1 to +1, so we always have a unique root in
    ``[-bracket_hi, +bracket_hi]``.

    Returns ``(lam_star, Phi_star)`` where ``Phi_star`` is the cached
    ``msign(M_hat + lam_star * Theta)`` at the chosen ``lam_star``. Letting
    the caller reuse this avoids one redundant msign call per step (~10%).
    """
    f0, Phi0 = _h_lambda_2d_with_phi(M_hat, Theta, init, msign_steps)
    if abs(f0) < tol:
        return init, Phi0

    # Bracket search: walk in the direction implied by the sign of f0.
    # h is non-decreasing, so f(lam_a) <= 0 <= f(lam_b) with lam_a <= lam_b.
    step = 0.0625 * max(1.0, abs(init))
    if f0 < 0:
        lam_a, f_a, Phi_a = init, f0, Phi0
        lam_b, f_b, Phi_b = init + step, *_h_lambda_2d_with_phi(M_hat, Theta, init + step, msign_steps)
        while f_b < 0 and abs(lam_b) < bracket_hi and (lam_b - lam_a) > 0:
            lam_a, f_a, Phi_a = lam_b, f_b, Phi_b
            step *= 2.0
            lam_b = lam_a + step
            f_b, Phi_b = _h_lambda_2d_with_phi(M_hat, Theta, lam_b, msign_steps)
            if max_expand <= 0:
                break
            max_expand -= 1
    else:
        lam_b, f_b, Phi_b = init, f0, Phi0
        lam_a, f_a, Phi_a = init - step, *_h_lambda_2d_with_phi(M_hat, Theta, init - step, msign_steps)
        while f_a > 0 and abs(lam_a) < bracket_hi and (lam_b - lam_a) > 0:
            lam_b, f_b, Phi_b = lam_a, f_a, Phi_a
            step *= 2.0
            lam_a = lam_b - step
            f_a, Phi_a = _h_lambda_2d_with_phi(M_hat, Theta, lam_a, msign_steps)
            if max_expand <= 0:
                break
            max_expand -= 1

    if (f_a > 0) == (f_b > 0):
        if abs(f_a) <= abs(f_b):
            return lam_a, Phi_a
        return lam_b, Phi_b

    if abs(f_a) <= abs(f_b):
        best_lam, best_f, best_Phi = lam_a, abs(f_a), Phi_a
    else:
        best_lam, best_f, best_Phi = lam_b, abs(f_b), Phi_b

    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_a + lam_b)
        f_mid, Phi_mid = _h_lambda_2d_with_phi(M_hat, Theta, lam_mid, msign_steps)
        if abs(f_mid) < best_f:
            best_lam, best_f, best_Phi = lam_mid, abs(f_mid), Phi_mid
        if abs(f_mid) <= tol:
            return lam_mid, Phi_mid
        if f_mid < 0:
            lam_a, f_a, Phi_a = lam_mid, f_mid, Phi_mid
        else:
            lam_b, f_b, Phi_b = lam_mid, f_mid, Phi_mid
    return best_lam, best_Phi


@torch.no_grad()
def _solve_lambda_3d(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    *,
    init: torch.Tensor,
    bracket_hi: torch.Tensor,
    tol: float,
    max_iter: int,
    max_expand: int,
    msign_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched per-expert bracket+bisect on h_e(lam_e) = 0.

    Each expert has an independent bracket and an independent root. We perform
    one batched ``msign`` evaluation per outer iteration; experts that have
    converged keep their final value (their lam is no longer updated) at the
    cost of one wasted msign output channel — this keeps the GPU path
    branch-free.

    Args:
        M_hat: ``[E, M, N]`` Frobenius-normalised post-Nesterov momentum.
        Theta: ``[E, M, N]`` tangent projector ``u_e v_e^T``.
        init:  ``[E]`` warm-start (typically the previous step's lam*).
        bracket_hi: ``[E]`` per-expert bracket bound (``2*sqrt(min(M, N))``).
        tol: scalar convergence threshold on |h_e(lam)|.
        max_iter / max_expand: bisection / bracket-search caps.
        msign_steps: NS steps inside msign.

    Returns ``(lam_star, Phi_star)`` with shapes ``[E]`` and ``[E, M, N]``;
    ``Phi_star`` corresponds to the per-expert chosen ``lam_star`` and lets the
    caller skip the redundant final ``msign``.
    """
    E = M_hat.shape[0]

    f0, Phi0 = _h_lambda_3d_with_phi(M_hat, Theta, init, msign_steps)  # [E], [E,M,N]

    # Per-expert step magnitude (in floats) for bracket search.
    step = 0.0625 * torch.clamp(init.abs(), min=1.0)

    # Initial bracket endpoints: walk in the direction implied by sign(f0).
    sign_pos = (f0 >= 0)
    lam_a = torch.where(sign_pos, init - step, init).clone()
    lam_b = torch.where(sign_pos, init, init + step).clone()

    # Compute h at each side: when sign_pos, the "init" endpoint is the b side;
    # otherwise it's the a side. We do two batched evaluations and select.
    f_neg, Phi_neg = _h_lambda_3d_with_phi(M_hat, Theta, lam_a, msign_steps)
    f_pos, Phi_pos = _h_lambda_3d_with_phi(M_hat, Theta, lam_b, msign_steps)
    f_a = torch.where(sign_pos, f_neg, f0)
    f_b = torch.where(sign_pos, f0, f_pos)
    sign_pos_3d = sign_pos.view(-1, 1, 1)
    Phi_a = torch.where(sign_pos_3d, Phi_neg, Phi0)
    Phi_b = torch.where(sign_pos_3d, Phi0, Phi_pos)

    bracketed = (f_a <= 0) & (f_b >= 0)

    for _ in range(max_expand):
        if bool(bracketed.all()):
            break
        need_left = (~bracketed) & (f_a > 0)
        need_right = (~bracketed) & (f_b < 0)
        step = step * 2.0

        new_lam_a = torch.where(need_left, lam_a - step, lam_a)
        new_lam_b = torch.where(need_right, lam_b + step, lam_b)
        new_lam_a = torch.maximum(new_lam_a, -bracket_hi)
        new_lam_b = torch.minimum(new_lam_b, bracket_hi)

        f_new_a, Phi_new_a = _h_lambda_3d_with_phi(M_hat, Theta, new_lam_a, msign_steps)
        f_new_b, Phi_new_b = _h_lambda_3d_with_phi(M_hat, Theta, new_lam_b, msign_steps)

        nl3 = need_left.view(-1, 1, 1)
        nr3 = need_right.view(-1, 1, 1)
        lam_a = torch.where(need_left, new_lam_a, lam_a)
        f_a = torch.where(need_left, f_new_a, f_a)
        Phi_a = torch.where(nl3, Phi_new_a, Phi_a)
        lam_b = torch.where(need_right, new_lam_b, lam_b)
        f_b = torch.where(need_right, f_new_b, f_b)
        Phi_b = torch.where(nr3, Phi_new_b, Phi_b)

        bracketed = (f_a <= 0) & (f_b >= 0)

    # Best endpoint as starting "best" before bisection (preserves Phi).
    a_better = f_a.abs() <= f_b.abs()
    a_better_3d = a_better.view(-1, 1, 1)
    best_lam = torch.where(a_better, lam_a, lam_b).clone()
    best_f = torch.minimum(f_a.abs(), f_b.abs())
    best_Phi = torch.where(a_better_3d, Phi_a, Phi_b).clone()

    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_a + lam_b)
        f_mid, Phi_mid = _h_lambda_3d_with_phi(M_hat, Theta, lam_mid, msign_steps)

        improved = f_mid.abs() < best_f
        improved_3d = improved.view(-1, 1, 1)
        best_lam = torch.where(improved, lam_mid, best_lam)
        best_f = torch.where(improved, f_mid.abs(), best_f)
        best_Phi = torch.where(improved_3d, Phi_mid, best_Phi)

        if bool((best_f <= tol).all()):
            break

        # Standard bisection bracket update.
        f_mid_neg = (f_mid < 0)
        f_mid_neg_3d = f_mid_neg.view(-1, 1, 1)
        lam_a = torch.where(f_mid_neg, lam_mid, lam_a)
        f_a = torch.where(f_mid_neg, f_mid, f_a)
        Phi_a = torch.where(f_mid_neg_3d, Phi_mid, Phi_a)
        lam_b = torch.where(f_mid_neg, lam_b, lam_mid)
        f_b = torch.where(f_mid_neg, f_b, f_mid)
        Phi_b = torch.where(f_mid_neg_3d, Phi_b, Phi_mid)

    return best_lam, best_Phi


# ---------------------------------------------------------------------------
# Variant 1 (kexue 11241): fixed-point iteration. K iterations of
#
#     Z = M_hat + lambda * Theta
#     Phi = msign(Z)
#     X   = Theta^T Phi      (m x m)
#     Q   = Z^T Phi          (m x m, symmetric)
#     lambda <- (sum(X*Q) - tr(X)*tr(Q)/m - tr(Theta^T M_hat)) / tr(Theta^T Theta)
#
# Pure tensor ops on-device (no GPU<->CPU sync inside the loop). Returns the
# pair (lambda*, Phi*) with Phi* = msign at the final lambda.
# ---------------------------------------------------------------------------


@torch.no_grad()
def _solve_lambda_2d_fixed_point(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    *,
    init: float,
    K: int,
    msign_steps: int,
) -> tuple[float, torch.Tensor]:
    """Variant 1 — kexue 11241 fixed-point iteration (2-D)."""
    d_out, d_in = M_hat.shape
    m = float(min(d_out, d_in))

    # Constants reusable across iterations (only depend on Theta, M_hat).
    Theta_T_M_hat = (Theta * M_hat).sum()
    Theta_T_Theta = (Theta * Theta).sum().clamp_min(1e-12)

    # Track lambda as a 0-D tensor to keep all math on device (no per-iter
    # sync). We .item() once at the end to return a Python float for the
    # state["prev_lambda"] cache.
    lam = torch.tensor(float(init), device=M_hat.device, dtype=M_hat.dtype)

    Phi = None  # set inside loop
    for _ in range(K):
        Z = M_hat + lam * Theta
        Phi = _msign_2d(Z, msign_steps)
        # X = Theta^T Phi, Q = Z^T Phi.  Both are (d_in x d_in) in general.
        X = Theta.transpose(-1, -2) @ Phi
        Q = Z.transpose(-1, -2) @ Phi
        num = (X * Q).sum() - X.diagonal().sum() * Q.diagonal().sum() / m - Theta_T_M_hat
        lam = num / Theta_T_Theta

    return float(lam), Phi


@torch.no_grad()
def _solve_lambda_3d_fixed_point(
    M_hat: torch.Tensor,
    Theta: torch.Tensor,
    *,
    init: torch.Tensor,
    K: int,
    msign_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variant 1 (3-D batched): per-expert fixed-point iteration on a
    ``[E, M, N]`` MoE expert tensor."""
    E, M, N = M_hat.shape
    m = float(min(M, N))

    # Per-expert constants. Sums are over the matrix dims (-2, -1).
    Theta_T_M_hat = (Theta * M_hat).sum(dim=(-2, -1))            # [E]
    Theta_T_Theta = (Theta * Theta).sum(dim=(-2, -1)).clamp_min(1e-12)  # [E]

    lam = init.to(M_hat.dtype).clone()  # [E]

    Phi = None
    for _ in range(K):
        Z = M_hat + lam.view(E, 1, 1) * Theta                     # [E, M, N]
        Phi = _msign_3d(Z, msign_steps)
        X = Theta.transpose(-1, -2) @ Phi                          # [E, m, m] (m=N if M>=N etc.)
        Q = Z.transpose(-1, -2) @ Phi                              # [E, m, m]
        # Per-expert traces.
        tr_X = torch.diagonal(X, dim1=-2, dim2=-1).sum(dim=-1)     # [E]
        tr_Q = torch.diagonal(Q, dim1=-2, dim2=-1).sum(dim=-1)     # [E]
        sum_XQ = (X * Q).sum(dim=(-2, -1))                         # [E]
        num = sum_XQ - tr_X * tr_Q / m - Theta_T_M_hat             # [E]
        lam = num / Theta_T_Theta                                  # [E]

    return lam, Phi


# ---------------------------------------------------------------------------
# Variant 3 ("linear" and "linear_dual_gd"):
#
#     lambda_lin = -tr(Theta^T M_hat) / tr(Theta^T Theta)        (closed form)
#     lambda     = lambda_lin + delta
#     Phi        = msign(M_hat + lambda * Theta)
#     # for "linear_dual_gd" only:
#     delta_new  = delta - eta2 * tr(Theta^T Phi)
#
# "linear" is just V3 with eta2 == 0 (delta is forever 0). Both modes do
# exactly ONE msign call per param per step.
# ---------------------------------------------------------------------------


@torch.no_grad()
def _lambda_linear_2d(M_hat: torch.Tensor, Theta: torch.Tensor) -> float:
    """Closed-form V3 baseline: F-norm Lagrange multiplier (2-D)."""
    num = -(Theta * M_hat).sum()
    den = (Theta * Theta).sum().clamp_min(1e-12)
    return float(num / den)


@torch.no_grad()
def _lambda_linear_3d(M_hat: torch.Tensor, Theta: torch.Tensor) -> torch.Tensor:
    """Closed-form V3 baseline (3-D, per expert). Returns ``[E]`` fp32 tensor."""
    num = -(Theta * M_hat).sum(dim=(-2, -1))
    den = (Theta * Theta).sum(dim=(-2, -1)).clamp_min(1e-12)
    return num / den


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


class MuonSpectralSphere(Optimizer):
    """Muon + Spectral Sphere (SSO).

    Behaves as a hybrid optimizer: groups marked ``use_msphere=True`` are
    optimised by the spectral-sphere step described in the module docstring;
    all other groups are optimised by an internal fused AdamW step (matching
    ``muon_v2.Muon``'s adamw branch).

    Per-group keys (set via ``params=[{"params": ..., "use_msphere": True/False}]``):

        - ``use_msphere``: bool (required on every group).
        - ``names``: parallel list of FQNs (required on the True group; used to
          compute per-matrix ``R`` and to detect 3-D MoE experts).
        - ``lr_mult``: optional multiplier applied to the group's effective lr
          (used for the router lr boost knob).

    Constructor args:
        params: torch param groups.
        lr: peak learning rate ``eta``. Update size = ``eta * R``.
        momentum: EMA coefficient ``beta`` (default 0.9).
        nesterov: enable Nesterov-style momentum (default True).
        weight_decay: applied **only** to the AdamW branch. The spectral-sphere
            branch zeros it (retraction enforces ``||W||_2 = R`` so WD is
            redundant; see paper §3.3).
        adamw_betas: AdamW betas (default (0.9, 0.95)).
        adamw_eps: AdamW eps (default 1e-15).
        msign_steps: NS steps for msign (5 = our default; 8 = paper default).
        radius_scaler: ``c`` in ``R = c * sqrt(d_out / d_in)`` (default 1.0).
        solver_tol: bisection tol on |h(lambda)|.
        solver_max_iter: max bisection iterations.
        solver_max_expand: max bracket-expansion iterations.
        power_iter_max: max power-iter steps per matrix (early-exits earlier).
        power_iter_rel_tol: relative-sigma early-exit threshold.
        project_init: at construction, do ``W <- R * W / ||W||_2``.
    """

    # Supported lambda-solver modes. See module docstring + paper §3.2 +
    # kexue.fm 11241 / 11388 for derivations.
    _VALID_SOLVERS = ("bisection", "fixed_point", "linear", "linear_dual_gd")

    def __init__(
        self,
        params,
        *,
        lr: float = 5e-3,
        momentum: float = 0.9,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-15,
        msign_steps: int = 5,
        radius_scaler: float = 1.0,
        radius_mode: str = "spectral_mup",
        solver: str = "bisection",
        solver_tol: float = 2e-4,
        solver_max_iter: int = 20,
        solver_max_expand: int = 10,
        solver_K: int = 5,
        solver_eta2: float = 0.05,
        power_iter_max: int = 20,
        power_iter_rel_tol: float = 1e-3,
        project_init: bool = True,
    ):
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if msign_steps < 1:
            raise ValueError(f"msign_steps must be >= 1, got {msign_steps}")
        if power_iter_max < 1:
            raise ValueError(f"power_iter_max must be >= 1, got {power_iter_max}")
        if solver not in self._VALID_SOLVERS:
            raise ValueError(
                f"Invalid solver={solver!r}; must be one of {self._VALID_SOLVERS}"
            )
        if solver_K < 1:
            raise ValueError(f"solver_K must be >= 1, got {solver_K}")
        if radius_mode not in _VALID_RADIUS_MODES:
            raise ValueError(
                f"Invalid radius_mode={radius_mode!r}; must be one of "
                f"{_VALID_RADIUS_MODES}"
            )

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            msign_steps=msign_steps,
            radius_scaler=radius_scaler,
            radius_mode=radius_mode,
            solver=solver,
            solver_tol=solver_tol,
            solver_max_iter=solver_max_iter,
            solver_max_expand=solver_max_expand,
            solver_K=solver_K,
            solver_eta2=solver_eta2,
            power_iter_max=power_iter_max,
            power_iter_rel_tol=power_iter_rel_tol,
            use_msphere=False,
            lr_mult=1.0,
        )
        # Validate group structure.
        super().__init__(params, defaults)
        for idx, group in enumerate(self.param_groups):
            if group.get("use_msphere", None) is None:
                raise ValueError(
                    f"MuonSpectralSphere param group {idx} is missing the "
                    "'use_msphere' key. Use "
                    "get_default_msphere_param_groups(model) to construct "
                    "valid groups."
                )

        self._project_init = project_init
        self._init_done = False

    # ------------------------------------------------------------------
    # One-time on-sphere projection of the constrained params.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _maybe_project_init(self) -> None:
        """One-time on-sphere projection ``W <- R * W / ||W||_2``.

        For 3-D MoE expert tensors with a Shard(0)/Replicate placement we
        operate on the local shard directly (no ``full_tensor()`` collective)
        — same fast path as the per-step body. For 2-D weights we still
        gather to full because PI requires the whole matrix.
        """
        if self._init_done or not self._project_init:
            self._init_done = True
            return
        for group in self.param_groups:
            if not group.get("use_msphere", False):
                continue
            radius_scaler = group["radius_scaler"]
            radius_mode = group["radius_mode"]
            power_iter_max = group["power_iter_max"]
            power_iter_rel_tol = group["power_iter_rel_tol"]
            for name, p in zip(group.get("names", []), group["params"]):
                # 3-D fast path: process the local expert shard in place.
                if (
                    p.ndim == 3
                    and isinstance(p, DTensor)
                    and _can_process_locally(p)
                ):
                    W_local = p.to_local()
                    if W_local.numel() == 0:
                        continue
                    W = W_local.float()
                    E, M, N = W.shape
                    R = _compute_R(M, N, radius_scaler, radius_mode)
                    sigma, _, v = _power_iteration_batched(
                        W, None,
                        max_steps=power_iter_max,
                        rel_tol=power_iter_rel_tol,
                    )
                    scale = (R / sigma.clamp_min(1e-12)).view(E, 1, 1)
                    W.mul_(scale)
                    self.state[p].setdefault("v_cache", v.detach().clone())
                    W_local.copy_(W.to(W_local.dtype))
                    continue

                # Fallback: gather full + project + scatter.
                W_full = self._materialise_full(p)
                W = W_full.float()
                if W.ndim == 2:
                    R = _compute_R(W.shape[0], W.shape[1], radius_scaler, radius_mode)
                    sigma, _, v = _power_iteration(
                        W, None,
                        max_steps=power_iter_max,
                        rel_tol=power_iter_rel_tol,
                    )
                    if float(sigma) > 0:
                        W.mul_(R / float(sigma))
                    self.state[p].setdefault("v_cache", v.detach().clone())
                elif W.ndim == 3:
                    E, M, N = W.shape
                    R = _compute_R(M, N, radius_scaler, radius_mode)
                    sigma, _, v = _power_iteration_batched(
                        W, None,
                        max_steps=power_iter_max,
                        rel_tol=power_iter_rel_tol,
                    )
                    scale = (R / sigma.clamp_min(1e-12)).view(E, 1, 1)
                    W.mul_(scale)
                    self.state[p].setdefault("v_cache", v.detach().clone())
                else:
                    logger.warning(
                        "[muon_spectral_sphere] init: skipping %r (ndim=%d) "
                        "from spectral group; expected 2-D or 3-D.",
                        name, W.ndim,
                    )
                    continue
                self._write_back_full(p, W.to(W_full.dtype))
        self._init_done = True

    # ------------------------------------------------------------------
    # DTensor materialisation helpers.
    # ------------------------------------------------------------------
    @staticmethod
    def _materialise_full(p: torch.Tensor) -> torch.Tensor:
        """Return a full-tensor view of ``p`` suitable for SSO compute.

        For DTensor: returns ``p.full_tensor()`` (replicated on every rank).
        For local Tensor: returns ``p.data`` directly.
        """
        if isinstance(p, DTensor):
            return p.full_tensor()
        return p.data

    @staticmethod
    def _materialise_grad_full(p: torch.Tensor) -> torch.Tensor | None:
        g = p.grad
        if g is None:
            return None
        if isinstance(g, DTensor):
            return g.full_tensor()
        return g

    @staticmethod
    def _write_back_full(p: torch.Tensor, W_full: torch.Tensor) -> None:
        """Write a full-tensor result back into the param's local shard."""
        if isinstance(p, DTensor):
            shard_mesh, _, shard_placements = construct_shard_mesh(
                placements=p.placements,
                mesh=p.device_mesh,
            )
            slices = get_slices_of_dtensor(
                target=p,
                local_rank=dist.get_rank(),
                shard_mesh=shard_mesh,
                shard_placements=shard_placements,
            )
            p.to_local().copy_(W_full[slices])
        else:
            p.data.copy_(W_full)

    # ------------------------------------------------------------------
    # Spectral-sphere step body (per-param).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sso_body_2d(
        self,
        p: torch.Tensor,
        W_full: torch.Tensor,
        g_full: torch.Tensor,
        group: dict[str, Any],
        lr_eff: float,
    ) -> torch.Tensor:
        """Compute one SSO step on the **full** W and gradient tensors.

        Returns the updated full ``W`` cast back to the parameter's dtype.
        Maintains per-param optimizer state in ``self.state[p]`` (so this
        must only be called on the owner rank when running the owner-rank-
        only path; non-owners must use the broadcast result instead).
        """
        W = W_full.float()
        g = g_full.float()

        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(W)
        if "prev_lambda" not in state:
            state["prev_lambda"] = 0.0

        beta = group["momentum"]
        nesterov = group["nesterov"]
        msign_steps = group["msign_steps"]
        radius_scaler = group["radius_scaler"]
        radius_mode = group["radius_mode"]
        solver = group["solver"]
        solver_tol = group["solver_tol"]
        solver_max_iter = group["solver_max_iter"]
        solver_max_expand = group["solver_max_expand"]
        solver_K = group["solver_K"]
        solver_eta2 = group["solver_eta2"]
        power_iter_max = group["power_iter_max"]
        power_iter_rel_tol = group["power_iter_rel_tol"]

        # Momentum (EMA, paper Algorithm 1 line 5)
        buf = state["momentum_buffer"]
        buf.mul_(beta).add_(g, alpha=(1.0 - beta))

        # Nesterov + Frobenius normalize
        if nesterov:
            M_hat = buf.mul(beta).add_(g, alpha=(1.0 - beta))
        else:
            M_hat = buf.clone()
        M_hat.div_(M_hat.norm().clamp_min(1e-12))

        # Power iteration on W (warm-started) -> sigma, u, v, Theta
        v0 = state.get("v_cache", None)
        sigma, u, v = _power_iteration(
            W, v0,
            max_steps=power_iter_max,
            rel_tol=power_iter_rel_tol,
        )
        state["v_cache"] = v.detach().clone()

        d_out, d_in = W.shape
        R = _compute_R(d_out, d_in, radius_scaler, radius_mode)

        # Pre-update retraction (cheap; reuses sigma).
        sigma_safe = float(sigma)
        if sigma_safe > 0:
            W.mul_(R / sigma_safe)

        Theta = u.unsqueeze(-1) * v.unsqueeze(0)  # [d_out, d_in]

        # ---- Lambda solver dispatch -------------------------------------
        # All solvers return (lam_star, Phi_star) where Phi_star is the
        # ``msign(M_hat + lam_star * Theta)`` matrix used by the update
        # below — the optimizer never has to call msign again.
        if solver == "bisection":
            # Paper SSO default (paper §3.2 + Thm A.2). Warm-started by
            # ``prev_lambda``.
            bracket_hi = 2.0 * math.sqrt(min(d_out, d_in))
            lam_star, Phi = _solve_lambda_2d(
                M_hat, Theta,
                init=float(state["prev_lambda"]),
                bracket_hi=bracket_hi,
                tol=solver_tol,
                max_iter=solver_max_iter,
                max_expand=solver_max_expand,
                msign_steps=msign_steps,
            )
            state["prev_lambda"] = float(lam_star)

        elif solver == "fixed_point":
            # Variant 1 — kexue 11241 fixed-point iteration. Pure on-device
            # tensor ops, no GPU<->CPU sync inside the loop.
            lam_star, Phi = _solve_lambda_2d_fixed_point(
                M_hat, Theta,
                init=float(state["prev_lambda"]),
                K=solver_K,
                msign_steps=msign_steps,
            )
            state["prev_lambda"] = float(lam_star)

        elif solver == "linear":
            # Variant 3 with eta2=0: just the closed-form F-norm answer.
            # One msign per param, no inner loop, no state to carry beyond
            # the standard SSO state.
            lam_star = _lambda_linear_2d(M_hat, Theta)
            Phi = _msign_2d(M_hat + lam_star * Theta, msign_steps)

        elif solver == "linear_dual_gd":
            # Variant 3 — closed-form linear init plus a slow-moving
            # dual-GD residual ``delta`` carried across training steps.
            if "delta" not in state:
                state["delta"] = 0.0
            lam_lin = _lambda_linear_2d(M_hat, Theta)
            lam_star = lam_lin + float(state["delta"])
            Phi = _msign_2d(M_hat + lam_star * Theta, msign_steps)
            # Dual-GD update on the constraint <Theta, Phi> ~ 0.
            constraint_violation = float((Theta * Phi).sum())
            state["delta"] = float(state["delta"]) - solver_eta2 * constraint_violation

        else:
            raise RuntimeError(f"unreachable solver={solver!r}")

        # mu-P scaled update; reuse Phi cached from the solver (avoids one
        # redundant msign call).
        W.add_(Phi.float(), alpha=-lr_eff * R)

        return W.to(W_full.dtype)

    @torch.no_grad()
    def _step_msphere_2d(
        self,
        p: torch.Tensor,
        name: str,
        group: dict[str, Any],
        lr_eff: float,
        owner_rank: int = 0,
        my_rank: int = 0,
    ) -> None:
        """Owner-rank-only SSO step for a 2-D parameter.

        Cluster-wide layout (called once per param, with ``owner_rank``
        chosen round-robin across params):
            1. **All ranks** participate in ``full_tensor()`` to materialise
               the full W and gradient (necessary because PI / msign need the
               whole matrix).
            2. **Only the owner rank** runs the actual SSO compute (PI,
               retract, bisection, msign, update). Non-owner ranks allocate
               an empty buffer.
            3. **All ranks** call ``broadcast(new_W, src=owner_rank)`` so
               every rank obtains the same new full tensor.
            4. Each rank writes its own local shard into ``p`` from the
               broadcast result.

        This eliminates the ``world_size`` × redundant SSO compute on 2-D
        weights that was the dominant remaining bottleneck after the 3-D
        local-shard fix. Optimizer state (momentum, prev_lambda, v_cache)
        lives only on the owner rank — the round-robin assignment must
        therefore be **stable across steps** (we use the param's index in
        the group, which is stable as long as param ordering doesn't
        change).
        """
        # Skip the param entirely if no gradient on this rank. This must be
        # consistent across ranks (FSDP keeps gradient existence
        # synchronised), otherwise the broadcast below would deadlock.
        if p.grad is None:
            return

        is_dtensor = isinstance(p, DTensor)
        is_owner = (my_rank == owner_rank)
        is_distributed = dist.is_initialized() and dist.get_world_size() > 1

        # Step 1: every rank materialises the full W and grad. For DTensor
        # this is an all_gather collective; all ranks must participate.
        W_full = self._materialise_full(p)
        g_full = self._materialise_grad_full(p)
        if g_full is None:
            return

        # Step 2: only the owner runs SSO and produces the new W. Non-owners
        # allocate a placeholder of identical shape/dtype to receive the
        # broadcast.
        if is_owner:
            new_W = self._sso_body_2d(p, W_full, g_full, group, lr_eff)
            # Make sure the broadcast tensor is contiguous and has the
            # expected dtype matching what the owner actually wrote.
            new_W = new_W.contiguous()
        else:
            new_W = torch.empty_like(W_full).contiguous()

        # Step 3: synchronise the new W across ranks via broadcast. Owner's
        # `new_W` propagates to all non-owner ranks. Single-process / single-
        # rank fallbacks: skip the collective (no peer to broadcast to).
        if is_distributed:
            dist.broadcast(new_W, src=owner_rank)

        # Step 4: each rank writes its local shard. For DTensor this slices
        # `new_W` into the rank's shard region; for plain Tensor it's a
        # full overwrite (only the owner-or-single-process case).
        if is_dtensor:
            self._write_back_full(p, new_W)
        else:
            p.data.copy_(new_W)

    @torch.no_grad()
    def _step_msphere_3d(
        self,
        p: torch.Tensor,
        name: str,
        group: dict[str, Any],
        lr_eff: float,
    ) -> None:
        """Per-expert SSO step on a 3-D ``[E, M, N]`` MoE expert tensor.

        Fast path (the common case for FSDP/EP setups in flame): if the
        tensor is sharded along the expert dim only (``Shard(0)`` placement),
        each rank operates on its **local experts** in place — no
        ``full_tensor()``, no comm, no redundant per-rank work. Per-expert
        SSO is naturally embarrassingly parallel.

        Fallback: gather the full tensor, run SSO redundantly on every rank,
        write back the local shard. Used only for unusual placements
        (e.g. sharded along M or N, which we don't expect in practice).
        """
        # Common helper: run the actual SSO body on a local 3-D buffer.
        def _sso_body(W_local: torch.Tensor, g_local: torch.Tensor,
                      out_dtype: torch.dtype) -> torch.Tensor:
            W = W_local.float()
            g = g_local.float()
            E, M, N = W.shape

            state = self.state[p]
            if (
                "momentum_buffer" not in state
                or state["momentum_buffer"].shape != W.shape
            ):
                state["momentum_buffer"] = torch.zeros_like(W)
            if (
                "prev_lambda" not in state
                or not isinstance(state["prev_lambda"], torch.Tensor)
                or state["prev_lambda"].shape != (E,)
            ):
                state["prev_lambda"] = torch.zeros(
                    E, device=W.device, dtype=torch.float32,
                )

            beta = group["momentum"]
            nesterov = group["nesterov"]
            msign_steps = group["msign_steps"]
            radius_scaler = group["radius_scaler"]
            radius_mode = group["radius_mode"]
            solver = group["solver"]
            solver_tol = group["solver_tol"]
            solver_max_iter = group["solver_max_iter"]
            solver_max_expand = group["solver_max_expand"]
            solver_K = group["solver_K"]
            solver_eta2 = group["solver_eta2"]
            power_iter_max = group["power_iter_max"]
            power_iter_rel_tol = group["power_iter_rel_tol"]

            # Momentum + Nesterov + per-expert Frobenius normalize.
            buf = state["momentum_buffer"]
            buf.mul_(beta).add_(g, alpha=(1.0 - beta))
            if nesterov:
                M_hat = buf.mul(beta).add_(g, alpha=(1.0 - beta))
            else:
                M_hat = buf.clone()
            norms = M_hat.flatten(1).norm(dim=1).clamp_min(1e-12).view(E, 1, 1)
            M_hat.div_(norms)

            v0 = state.get("v_cache", None)
            if v0 is not None and v0.shape != (E, N):
                v0 = None
            sigma, u, v = _power_iteration_batched(
                W, v0,
                max_steps=power_iter_max,
                rel_tol=power_iter_rel_tol,
            )
            state["v_cache"] = v.detach().clone()

            R = _compute_R(M, N, radius_scaler, radius_mode)
            scale = (R / sigma.clamp_min(1e-12)).view(E, 1, 1)
            W.mul_(scale)

            Theta = u.unsqueeze(-1) * v.unsqueeze(-2)

            # ---- Lambda solver dispatch (3-D batched) -------------------
            if solver == "bisection":
                bracket_hi = torch.full(
                    (E,), 2.0 * math.sqrt(min(M, N)),
                    device=W.device, dtype=torch.float32,
                )
                lam_star, Phi = _solve_lambda_3d(
                    M_hat, Theta,
                    init=state["prev_lambda"],
                    bracket_hi=bracket_hi,
                    tol=solver_tol,
                    max_iter=solver_max_iter,
                    max_expand=solver_max_expand,
                    msign_steps=msign_steps,
                )
                state["prev_lambda"] = lam_star.detach().clone()

            elif solver == "fixed_point":
                lam_star, Phi = _solve_lambda_3d_fixed_point(
                    M_hat, Theta,
                    init=state["prev_lambda"],
                    K=solver_K,
                    msign_steps=msign_steps,
                )
                state["prev_lambda"] = lam_star.detach().clone()

            elif solver == "linear":
                lam_star = _lambda_linear_3d(M_hat, Theta)  # [E]
                Phi = _msign_3d(M_hat + lam_star.view(E, 1, 1) * Theta, msign_steps)

            elif solver == "linear_dual_gd":
                if (
                    "delta" not in state
                    or not isinstance(state["delta"], torch.Tensor)
                    or state["delta"].shape != (E,)
                ):
                    state["delta"] = torch.zeros(
                        E, device=W.device, dtype=torch.float32,
                    )
                lam_lin = _lambda_linear_3d(M_hat, Theta)
                lam_star = lam_lin + state["delta"]                    # [E]
                Phi = _msign_3d(M_hat + lam_star.view(E, 1, 1) * Theta, msign_steps)
                # Per-expert constraint violation -> dual GD update.
                cv = (Theta * Phi).sum(dim=(-2, -1))                    # [E]
                state["delta"] = state["delta"] - solver_eta2 * cv

            else:
                raise RuntimeError(f"unreachable solver={solver!r}")

            W.add_(Phi.float(), alpha=-lr_eff * R)
            return W.to(out_dtype)

        if _can_process_locally(p) and isinstance(p, DTensor):
            # Fast path: each rank only sees its own experts. No comm.
            W_local = p.to_local()
            g_local_dt = p.grad
            g_local = g_local_dt.to_local() if isinstance(g_local_dt, DTensor) else g_local_dt
            if g_local is None:
                return
            if W_local.numel() == 0:
                return  # No experts assigned to this rank.
            W_out = _sso_body(W_local, g_local, W_local.dtype)
            W_local.copy_(W_out)
            return

        # Fallback (e.g. Shard(1) / Shard(2) placements): gather, redundant
        # compute on every rank, write back local shard.
        W_full = self._materialise_full(p)
        g_full = self._materialise_grad_full(p)
        if g_full is None:
            return
        W_out = _sso_body(W_full, g_full, W_full.dtype)
        self._write_back_full(p, W_out)

    @torch.no_grad()
    def _step_msphere(self, group: dict[str, Any]) -> None:
        """Dispatch one SSO step over a use_msphere=True param group.

        For 2-D params: round-robin owner-rank assignment + broadcast pattern,
        so that the SSO compute is split across ranks (only ``world_size`` /
        N ranks run SSO per param). The owner choice is **deterministic by
        param index** so that per-param optimizer state (which lives only on
        the owner) is consistent across steps.

        For 3-D MoE expert tensors: the ``_step_msphere_3d`` body already
        runs on the local expert shard (no comm, no redundant compute),
        because per-expert SSO is naturally embarrassingly parallel.
        """
        names = group.get("names", [None] * len(group["params"]))
        lr_eff = float(group["lr"]) * float(group.get("lr_mult", 1.0))

        if dist.is_initialized():
            my_rank = dist.get_rank()
            world_size = max(dist.get_world_size(), 1)
        else:
            my_rank = 0
            world_size = 1

        # Round-robin owner assignment by param INDEX in the group. The
        # index is stable across steps (param ordering inside a group is
        # fixed at construction time), which is what makes per-param state
        # caching on the owner valid step-to-step. We also count only
        # 2-D params for owner round-robin so the load is balanced over
        # the parameters that actually need owner-rank-only computation.
        two_d_idx = 0
        for n, p in zip(names, group["params"]):
            if p is None or p.grad is None:
                continue
            ndim = p.ndim
            if ndim == 2:
                owner_rank = two_d_idx % world_size
                two_d_idx += 1
                self._step_msphere_2d(
                    p, n, group, lr_eff,
                    owner_rank=owner_rank,
                    my_rank=my_rank,
                )
            elif ndim == 3:
                self._step_msphere_3d(p, n, group, lr_eff)
            else:
                logger.warning(
                    "[muon_spectral_sphere] skipping param %r with ndim=%d "
                    "(expected 2 or 3).",
                    n, ndim,
                )

    # ------------------------------------------------------------------
    # Internal AdamW step (mirrors muon_v2.Muon._step_adamw, simplified).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _step_adamw(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"]) * float(group.get("lr_mult", 1.0))
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]
        wd = group["weight_decay"]

        params: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        moment1s: list[torch.Tensor] = []
        moment2s: list[torch.Tensor] = []
        steps: list[torch.Tensor] = []

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                state["moment1"] = torch.zeros_like(g)
                state["moment2"] = torch.zeros_like(g)
            params.append(p)
            grads.append(g)
            moment1s.append(state["moment1"])
            moment2s.append(state["moment2"])
            if not isinstance(state["step"], torch.Tensor):
                state["step"] = torch.tensor(state["step"], dtype=torch.float32, device=p.device)
            steps.append(state["step"])

        if not params:
            return

        torch._foreach_add_(steps, 1)
        torch._fused_adamw_(
            params, grads, moment1s, moment2s, [], steps,
            amsgrad=False, beta1=beta1, beta2=beta2,
            lr=lr, weight_decay=wd, eps=eps, maximize=False,
        )

    # ------------------------------------------------------------------
    # step()
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # One-time projection onto the spectral sphere for the constrained
        # params. Done lazily on the first step so that any model loading /
        # reshape that happens after construction is respected.
        if not self._init_done:
            self._maybe_project_init()

        for group in self.param_groups:
            if group.get("use_msphere", False):
                self._step_msphere(group)
            else:
                self._step_adamw(group)
        return loss
