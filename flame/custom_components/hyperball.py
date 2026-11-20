"""
Hyperball constraint (post-step Frobenius-norm projection).

Adapted from terrence's reference implementation
``terrence_components/hyperball.py`` (from an external cluster reference
implementation; the original cluster path is intentionally omitted)
with two MoE-specific extensions:

  1. **Per-expert projection for 3-D MoE tensors.** Terrence's dense-340M code
     captures a single scalar ``r_init = ||p||_F`` per parameter. For a 3-D
     expert tensor of shape ``(E, O, I)`` that would scale all experts by the
     same global factor — a strange constraint for MoE, where each expert is
     an independent matrix. We instead capture a per-expert
     ``r_init[e] = ||p[e]||_F`` (shape ``(E,)``) and project each expert
     independently:

         p[e]  <-  p[e] · (r_init[e] / ||p[e]||_F)

  2. **Filter customization.** A caller can pass extra skip-substrings to the
     param collector. The router-only-Pion workflow uses this to exclude
     ``".router."`` from the hyperball set in phase 2 (the router is handled
     by Pion in that phase; the rest of the constrained 2-D / 3-D matrices
     stay on AdamW + hyperball).

Constraint geometry (unchanged from the reference):
    AdamW (or any optimizer) takes a free step; afterwards, each constrained
    weight is rescaled back onto the (N-1)-sphere of radius ``r_init`` that
    it lived on at initialization. The optimizer is free to *rotate* the
    parameter; only the *radial* degree of freedom is removed.

Skip-set: ``embeddings``, ``embed_tokens``, ``lm_head``, ``model.norm``
(matches Muon's ``default_is_muon`` and Pion's ``default_is_pion``). 1-D
parameters (biases, norms) are skipped by ``ndim < 2``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

logger = logging.getLogger(__name__)


_DEFAULT_SKIP_TOKENS: tuple[str, ...] = (
    "embeddings",
    "embed_tokens",
    "lm_head",
    "model.norm",
)


def _is_constrained(
    name: str,
    p: torch.Tensor,
    extra_skip_substrings: tuple[str, ...] = (),
) -> bool:
    """True iff ``p`` should be constrained by hyperball.

    Same predicate as ``custom_components.muon_v2.default_is_muon`` and
    ``custom_components.pion.default_is_pion`` (transformer-block matrix
    weights), with an additional ``extra_skip_substrings`` exclusion list
    so callers can carve out e.g. ``.router.`` when those params are being
    handled by another optimizer (Pion) in the same run.
    """
    if p.ndim < 2:
        return False
    for tok in _DEFAULT_SKIP_TOKENS:
        if tok in name:
            return False
    for tok in extra_skip_substrings:
        if tok in name:
            return False
    return True


@torch.no_grad()
def _full_frobenius_norm_scalar(p: torch.Tensor) -> torch.Tensor:
    """Global Frobenius norm (single fp32 scalar). Works on DTensor via
    auto-reduction in ``sum()``."""
    return (p.float() * p.float()).sum().sqrt()


@torch.no_grad()
def _per_expert_frobenius_norm(p: torch.Tensor) -> torch.Tensor:
    """Per-expert Frobenius norm for a 3-D MoE tensor of shape (E, O, I).

    Returns a 1-D tensor of shape (E,) — the Frobenius norm of each (O, I)
    expert slice. For DTensor inputs sharded on dim 0 (the expert dim), this
    is a fully local computation (no all-reduce needed); each rank produces
    norms for its local subset of experts and we reassemble the full vector.

    For DTensor inputs sharded on a different dim (Shard(1), Shard(2), TP),
    we fall back to ``p.full_tensor()`` first — those layouts are unusual
    for MoE expert weights but we don't want hyperball to silently break.
    """
    if not isinstance(p, DTensor):
        # Plain tensor: (E, O, I). Frobenius norm per expert.
        return (p.float() ** 2).flatten(1).sum(dim=1).sqrt()

    # DTensor case.
    placements = tuple(p.placements)
    # Only Shard(0) (over expert dim) + optional Replicate placements are
    # fully-local-friendly. Anything else: gather.
    shard_dims = [pl.dim for pl in placements if hasattr(pl, "dim")]
    if any(d != 0 for d in shard_dims):
        full = p.full_tensor()
        return (full.float() ** 2).flatten(1).sum(dim=1).sqrt()

    # Shard(0): each rank holds (local_E, O, I). Compute local norms, then
    # all-gather across the shard process group to assemble the full (E,)
    # vector. Replicate placements are a no-op here.
    local = p.to_local()                          # (local_E, O, I)
    local_norms = (local.float() ** 2).flatten(1).sum(dim=1).sqrt()  # (local_E,)

    # Find the shard process group (the mesh dim(s) that actually shard).
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size <= 1:
        return local_norms
    # All-gather along the shard process group.  We use the param's
    # device_mesh — for typical FSDP2 setups there's one mesh dim shared
    # across all ranks. ``p.device_mesh`` gives the right group.
    # Simpler: do a global all_gather and stitch. local_E may differ across
    # ranks if the expert count isn't divisible; we rely on FSDP2's even
    # padding.
    full_E = p.shape[0]
    out = torch.zeros(full_E, dtype=local_norms.dtype, device=local_norms.device)
    # Compute this rank's offset into the full vector. For an even
    # Shard(0) split, rank r owns experts [r * local_E, (r + 1) * local_E).
    local_E = local_norms.shape[0]
    rank = dist.get_rank()
    out[rank * local_E : rank * local_E + local_E] = local_norms
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out


@dataclass
class HyperballRecord:
    """Hyperball state for one constrained parameter.

    For 2-D weights, ``r_target`` is a 0-D fp32 scalar.
    For 3-D MoE weights, ``r_target`` is a 1-D fp32 tensor of shape (E,) —
    one Frobenius norm per expert.
    """
    name: str
    p: torch.nn.Parameter
    r_target: torch.Tensor


@torch.no_grad()
def collect_hyperball_param_records(
    model_parts: list[nn.Module],
    *,
    extra_skip_substrings: tuple[str, ...] = (),
    include_3d_experts: bool = True,
    skip_2d: bool = False,
) -> list[HyperballRecord]:
    """Capture ``r_init`` for every constrained parameter.

    Must be called *after* FSDP2 wrapping so DTensor reductions return the
    correct global / per-expert norms.

    Args:
        model_parts: list of (post-FSDP2-wrapped) model parts.
        extra_skip_substrings: additional FQN substrings to skip. E.g. pass
            ``(".router.",)`` to exclude router params from the hyperball set
            when they are being optimised by another optimizer in the same run.
        include_3d_experts: if True (default), 3-D MoE expert tensors are
            included with per-expert Frobenius projection. If False, only 2-D
            matrices are constrained (3-D experts get unconstrained AdamW).
        skip_2d: if True, ALL 2-D params are excluded from the constrained
            set. Used by the 2D-only Pion workflow: 2-D matrices are owned by
            Pion (already spectrum-preserving), so hyperball only acts on the
            3-D MoE experts that AdamW handles. Implies that 3-D experts
            should be included (otherwise the constrained set is empty).
    """
    records: list[HyperballRecord] = []
    n_2d = n_3d = 0
    for model in model_parts:
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if not _is_constrained(n, p, extra_skip_substrings):
                continue
            if p.ndim == 2:
                if skip_2d:
                    continue
                r0 = _full_frobenius_norm_scalar(p).clamp_min(1e-12).detach()
                # 0-D tensor on the same device as p; survives state copies.
                records.append(HyperballRecord(name=n, p=p, r_target=r0))
                n_2d += 1
            elif p.ndim == 3:
                if not include_3d_experts:
                    continue
                r0 = _per_expert_frobenius_norm(p).clamp_min(1e-12).detach()
                records.append(HyperballRecord(name=n, p=p, r_target=r0))
                n_3d += 1
            else:
                # ndim > 3 isn't a layout we use; skip with a warning.
                logger.warning(
                    "[Hyperball] %s has ndim=%d (>3); skipping (no projection rule defined).",
                    n, p.ndim,
                )

    if int(os.environ.get("RANK", "0")) == 0:
        sample = ", ".join(
            f"{r.name.split('.')[-2]}.{r.name.split('.')[-1]}(ndim={r.p.ndim})"
            for r in records[:5]
        )
        logger.info(
            "[Hyperball] #constrained=%d (2-D=%d, 3-D-MoE=%d, skip=%s, include_3d_experts=%s, skip_2d=%s); sample: %s",
            len(records), n_2d, n_3d,
            list(extra_skip_substrings), include_3d_experts, skip_2d, sample,
        )
    return records


@torch.no_grad()
def project_records_to_target_norm(records: list[HyperballRecord]) -> None:
    """In-place projection p <- p · (r_target / ||p||) for every record.

    2-D path: ``p *= r_target_scalar / ||p||_F`` (global Frobenius).
    3-D path: per-expert rescale, broadcast over (O, I).
    """
    for rec in records:
        p = rec.p
        if p.ndim == 2:
            r_now = _full_frobenius_norm_scalar(p).clamp_min(1e-12)
            scale = rec.r_target / r_now
            # ``scale`` is a 0-D fp32 tensor; cast to p's dtype implicitly.
            p.mul_(scale.to(p.dtype))
        elif p.ndim == 3:
            r_now = _per_expert_frobenius_norm(p).clamp_min(1e-12)  # (E,)
            scale = (rec.r_target / r_now).to(p.dtype)              # (E,)
            # For DTensor sharded on dim 0, multiply the local slice by the
            # scale slice corresponding to this rank's experts.
            if isinstance(p, DTensor):
                placements = tuple(p.placements)
                if all((hasattr(pl, "dim") and pl.dim == 0)
                       or pl.__class__.__name__ == "Replicate"
                       for pl in placements):
                    local = p.to_local()                            # (local_E, O, I)
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    local_E = local.shape[0]
                    scale_slice = scale[rank * local_E : rank * local_E + local_E]
                    local.mul_(scale_slice.view(-1, 1, 1))
                else:
                    # Unusual placement: fall back to a full-tensor scale.
                    full = p.full_tensor()
                    full.mul_(scale.view(-1, 1, 1))
                    # Rewrite back via redistribute.
                    from torch.distributed.tensor import Replicate
                    placements_repl = [Replicate() for _ in p.placements]
                    dt = DTensor.from_local(
                        full, device_mesh=p.device_mesh,
                        placements=placements_repl, run_check=False,
                    )
                    dt = dt.redistribute(
                        device_mesh=p.device_mesh, placements=p.placements,
                    )
                    p.data.copy_(dt)
            else:
                p.mul_(scale.view(-1, 1, 1))


@torch.no_grad()
def recapture_r_target(records: list[HyperballRecord]) -> None:
    """Re-capture ``r_target`` from each record's current parameter value.

    Used after a warm-start ``checkpoint.load()`` so the projection radius
    reflects the LOADED weights (e.g. end of phase 1), not the freshly-
    initialized weights that existed when ``collect_hyperball_param_records``
    was first called inside ``build_optimizers``.

    Mutates each record's ``r_target`` in place (preserving the closure over
    ``records`` held by ``make_hyperball_step_post_hook``).
    """
    for rec in records:
        p = rec.p
        if p.ndim == 2:
            rec.r_target = _full_frobenius_norm_scalar(p).clamp_min(1e-12).detach()
        elif p.ndim == 3:
            rec.r_target = _per_expert_frobenius_norm(p).clamp_min(1e-12).detach()


def make_hyperball_step_post_hook(records: list[HyperballRecord]):
    """Return a callable suitable for ``OptimizersContainer.register_step_post_hook``."""
    def _hook(*_args, **_kwargs):
        project_records_to_target_norm(records)
    return _hook
