"""Checkpoint-resume learning-rate validation helpers."""

from __future__ import annotations

import math
import os
from typing import Any


def resolve_wsd_decay_steps_and_checkpoint_milestones(
    training_steps: int,
    warmup_steps: int,
    decay_ratio: float | None,
    *,
    checkpoint_decay_step_offset: int = 0,
) -> tuple[int, set[int]]:
    training_steps = int(training_steps)
    warmup_steps = min(int(warmup_steps), training_steps)
    if decay_ratio is not None:
        decay_steps = round(training_steps * float(decay_ratio))
        if warmup_steps + decay_steps > training_steps:
            decay_steps = training_steps - warmup_steps
    else:
        decay_steps = training_steps - warmup_steps

    milestones = {
        round(training_steps * 0.25),
        round(training_steps * 0.5),
        round(training_steps * 0.75),
        training_steps - decay_steps + checkpoint_decay_step_offset,
        training_steps,
    }
    return decay_steps, {step for step in milestones if 0 < step <= training_steps}


def _schedule_factor(
    current_step: int,
    *,
    training_steps: int,
    warmup_steps: int,
    decay_ratio: float | None,
    decay_type: str,
    lr_min: float,
) -> float:
    training_steps = int(training_steps)
    warmup_steps = min(int(warmup_steps), training_steps)
    decay_steps, _ = resolve_wsd_decay_steps_and_checkpoint_milestones(
        training_steps,
        warmup_steps,
        decay_ratio,
    )
    stable_steps = int(training_steps) + 1 - warmup_steps - decay_steps
    warmup_stable_steps = warmup_steps + stable_steps

    if current_step < warmup_steps:
        if warmup_steps == 0:
            raise ValueError("warmup_steps must not be zero in warmup branch")
        return float(current_step + 1) / float(warmup_steps)
    if current_step < warmup_stable_steps:
        return 1.0

    if decay_steps == 0:
        raise ValueError("decay_steps must not be zero in decay branch")
    progress = float(current_step + 1 - warmup_stable_steps) / float(decay_steps)
    if decay_type == "linear":
        adjustment = 1.0 - progress
    elif decay_type == "sqrt":
        adjustment = 1.0 - math.sqrt(progress)
    elif decay_type == "cosine":
        adjustment = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"unsupported lr_scheduler.decay_type={decay_type!r}")
    return float(lr_min) + (1.0 - float(lr_min)) * adjustment


def _as_list(container: Any, attr: str) -> list[Any]:
    values = getattr(container, attr, None)
    if values is None:
        return [container]
    return list(values)


def _load_step(job_config: Any) -> int:
    checkpoint = getattr(job_config, "checkpoint", None)
    return int(getattr(checkpoint, "load_step", -1))


def _training_steps(job_config: Any) -> int:
    override = os.environ.get("LR_TOTAL_STEPS_OVERRIDE", "").strip()
    if override:
        return int(override)
    return int(getattr(job_config.training, "steps"))


def validate_checkpoint_resume_lr_state(
    job_config: Any,
    train_state: Any,
    optimizers: Any,
    lr_schedulers: Any,
    *,
    logger: Any | None = None,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-12,
) -> dict[str, Any]:
    """Fail before training when checkpoint resume LR state is not global-step aligned."""
    checkpoint_step = int(getattr(train_state, "step"))
    if _load_step(job_config) < 0 and checkpoint_step <= 0:
        return {"skipped": True, "reason": "no checkpoint resume"}

    training_steps = _training_steps(job_config)
    warmup_steps = int(getattr(job_config.lr_scheduler, "warmup_steps"))
    decay_ratio = getattr(job_config.lr_scheduler, "decay_ratio", None)
    decay_type = getattr(job_config.lr_scheduler, "decay_type")
    lr_min = float(getattr(job_config.lr_scheduler, "lr_min"))
    factor = _schedule_factor(
        checkpoint_step,
        training_steps=training_steps,
        warmup_steps=warmup_steps,
        decay_ratio=decay_ratio,
        decay_type=decay_type,
        lr_min=lr_min,
    )

    failures: list[str] = []
    param_group_count = 0
    actual_lrs: list[float] = []
    optimizer_base_lr = float(getattr(job_config.optimizer, "lr"))
    for opt_idx, optimizer in enumerate(_as_list(optimizers, "optimizers")):
        groups = getattr(optimizer, "param_groups", None)
        if groups is None:
            failures.append(f"optimizer[{opt_idx}] missing param_groups")
            continue
        for group_idx, group in enumerate(groups):
            if "lr" not in group:
                failures.append(f"optimizer[{opt_idx}].param_groups[{group_idx}] missing lr")
                continue
            base_lr = float(group.get("initial_lr", optimizer_base_lr))
            expected_lr = base_lr * factor
            actual_lr = float(group["lr"])
            actual_lrs.append(actual_lr)
            param_group_count += 1
            if not math.isclose(actual_lr, expected_lr, rel_tol=rel_tol, abs_tol=abs_tol):
                failures.append(
                    "optimizer[%d].param_groups[%d].lr=%r expected=%r"
                    % (opt_idx, group_idx, actual_lr, expected_lr)
                )

    if param_group_count == 0:
        failures.append("no optimizer param group LR values found")

    scheduler_summaries: list[dict[str, Any]] = []
    for sched_idx, scheduler in enumerate(_as_list(lr_schedulers, "schedulers")):
        last_epoch = getattr(scheduler, "last_epoch", None)
        if last_epoch is None:
            failures.append(f"lr_scheduler[{sched_idx}] missing last_epoch")
            continue
        if int(last_epoch) != checkpoint_step:
            failures.append(
                f"lr_scheduler[{sched_idx}].last_epoch={last_epoch} expected={checkpoint_step}"
            )
        step_count = getattr(scheduler, "_step_count", None)
        if step_count is None:
            failures.append(f"lr_scheduler[{sched_idx}] missing _step_count")
        elif int(step_count) != checkpoint_step + 1:
            failures.append(
                f"lr_scheduler[{sched_idx}]._step_count={step_count} "
                f"expected={checkpoint_step + 1}"
            )
        try:
            last_lrs = [float(value) for value in scheduler.get_last_lr()]
        except Exception as exc:
            failures.append(f"lr_scheduler[{sched_idx}].get_last_lr failed: {exc!r}")
            last_lrs = []
        if not last_lrs:
            failures.append(f"lr_scheduler[{sched_idx}] missing last_lr values")
        base_lrs = [float(value) for value in getattr(scheduler, "base_lrs", [])]
        expected_last_lrs = [
            (base_lrs[i] if i < len(base_lrs) else optimizer_base_lr) * factor
            for i in range(len(last_lrs))
        ]
        for lr_idx, (actual_lr, expected_lr) in enumerate(zip(last_lrs, expected_last_lrs)):
            if not math.isclose(actual_lr, expected_lr, rel_tol=rel_tol, abs_tol=abs_tol):
                failures.append(
                    "lr_scheduler[%d].last_lr[%d]=%r expected=%r"
                    % (sched_idx, lr_idx, actual_lr, expected_lr)
                )
        scheduler_summaries.append(
            {
                "index": sched_idx,
                "last_epoch": int(last_epoch),
                "step_count": None if step_count is None else int(step_count),
                "last_lr": last_lrs,
                "base_lrs": base_lrs,
            }
        )

    expected_lr = optimizer_base_lr * factor
    summary = {
        "checkpoint_step": checkpoint_step,
        "training_steps": training_steps,
        "warmup_steps": warmup_steps,
        "decay_ratio": decay_ratio,
        "decay_type": decay_type,
        "lr_min": lr_min,
        "expected_lr": expected_lr,
        "param_group_count": param_group_count,
        "unique_param_group_lrs": sorted(set(actual_lrs)),
        "schedulers": scheduler_summaries,
    }
    if failures:
        raise ValueError(
            "checkpoint resume LR validation failed: "
            + "; ".join(failures[:8])
        )
    if logger is not None:
        logger.info("[resume-lr] checkpoint resume LR validation passed: %s", summary)
    return summary


_validate_checkpoint_resume_lr_state = validate_checkpoint_resume_lr_state
