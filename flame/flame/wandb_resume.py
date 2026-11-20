import os
from collections.abc import MutableMapping


def apply_i002_wandb_resume_settings(
    init_kwargs: MutableMapping[str, object],
    environ: MutableMapping[str, str] | None = None,
) -> None:
    env = os.environ if environ is None else environ
    resume_from = env.get("WANDB_RESUME_FROM", "").strip()
    fork_from = env.get("WANDB_FORK_FROM", "").strip()
    run_id = env.get("WANDB_RUN_ID", "").strip()
    resume = env.get("WANDB_RESUME", "").strip()

    if env.get("I002_WANDB_CHECKPOINT_RESUME", "").strip() != "1":
        for key in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_RESUME_FROM", "WANDB_FORK_FROM"):
            env.pop(key, None)
        return

    if fork_from:
        raise RuntimeError("WANDB_FORK_FROM is forbidden for this workflow; use WANDB_RESUME_FROM for same-run rewind")

    if resume_from:
        if run_id or resume:
            raise RuntimeError("WANDB_RESUME_FROM cannot be combined with WANDB_RUN_ID or WANDB_RESUME")
        init_kwargs["resume_from"] = resume_from
        return

    if run_id:
        init_kwargs["id"] = run_id
    if resume:
        init_kwargs["resume"] = resume


def retain_paper_training_metrics(metric_processor) -> None:
    """Limit W&B training history without changing training or validation metrics."""
    backend = metric_processor.logger
    if not hasattr(backend, "wandb"):
        return

    original_log = backend.log
    keys = {
        "loss/lm_loss",
        "maxvio_micro_batch_mean",
        "maxvio_optimizer_batch_merged",
        "maxvio_train_history_cumulative",
    }

    def log_selected(metrics: dict, step: int) -> None:
        original_log({key: value for key, value in metrics.items() if key in keys}, step)

    backend.log = log_selected
