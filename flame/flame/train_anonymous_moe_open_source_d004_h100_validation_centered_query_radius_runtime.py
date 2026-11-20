"""One-load H100/D004 validation for the five formal Anonymous MoE methods."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from flame import train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics as metrics
from flame import train_anonymous_moe_open_source_resume_validation_v1_geometric_atlas as geometry
from flame import formal_v3_geometric_atlas as atlas
CONTRACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_anonymous_moe_centered_query_radius_full_runtime.yaml"
)
IDENTITY = "anonymous-moe-open-source-d004-h100-validation"


def configure_reused_collectors() -> None:
    metrics._SUITE_CONTRACT_PATH = Path(
        os.environ.get("FORMAL_V3_VALIDATION_SUITE_CONFIG") or CONTRACT_PATH
    ).resolve()
    metrics.load_suite_contract.cache_clear()
    metrics.WORKFLOW_VISIBLE_IDENTITY = IDENTITY
    metrics.WORKFLOW_TOPOLOGY_LABEL = f"{os.environ.get('GPU_COUNT', '8')}gpu"
    metrics.WORKFLOW_ARTIFACT_PREFIX = "anonymous-moe-d004-h100-validation"
    metrics.WORKFLOW_METHOD_COUNT = 5
    metrics.WORKFLOW_EVALUATOR_RELATIVE_PATHS = (
        "flame/formal_v3_checkpoint_metric_data.py",
        "flame/formal_v3_checkpoint_metrics.py",
        "flame/formal_v3_geometric_atlas.py",
        "flame/train_anonymous_moe_open_source_d004_h100_validation_centered_query_radius_runtime.py",
        str(metrics._SUITE_CONTRACT_PATH),
        "scripts/validate_anonymous_moe_open_source_d004_h100_centered_query_radius_runtime.sh",
    )
    metrics.WORKFLOW_WANDB_JOB_TYPES = {
        "validation-smoke": "anonymous-moe-checkpoint-metrics-validation",
        "validation-full": "anonymous-moe-checkpoint-metrics-validation-full",
    }
    geometry.load_geometry_contract = metrics.load_suite_contract
    atlas.GEOMETRY_KIND = "five_method_unified_geometric_atlas"


def main() -> None:
    configure_reused_collectors()
    if len(os.sys.argv) >= 2 and os.sys.argv[1] == "--finalize-validation":
        torch.set_num_threads(1)
        metrics.finalize_persisted_validation_run(os.sys.argv[2])
        return
    method = os.environ["FORMAL_V3_CHECKPOINT_METRIC_METHOD"]
    base, restore_train_spec = metrics._select_trainer(method)
    restorers = [restore_train_spec]
    try:
        base.init_logger()
        config = base.JobConfig()
        config.parse_args()
        metrics.enforce_validation_only_config(config)
        contract = metrics.load_suite_contract()
        metrics.enforce_suite_contract(config, method, contract)
        checkpoint_path = Path(config.checkpoint.initial_load_path)
        if int(os.environ.get("RANK", "0")) == 0:
            inventory = metrics.checkpoint_preflight_inventory(checkpoint_path)
            config._checkpoint_metric_checkpoint_inventory_before = inventory
            config._geometry_checkpoint_inventory_before = inventory
        os.environ["ANONYMOUS_MOE_COMBINED_VALIDATION"] = "1"
        restorers.append(metrics._install_suite_validation(base, config))
        restorers.append(geometry._install_geometry_validation(base, config, method))
        restorers.append(metrics._require_syncable_offline_validation(base))
        base._prepare_formal_v3_wandb_contract(config)
        restorers.append(metrics.install_validation_only_builders(base, config))
        restorers.append(metrics.install_read_only_checkpoint_manager(base))
        base.main(config)
        if metrics.suite_job_role(os.environ["WANDB_JOB_TYPE"]) == "validation-full":
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            metrics.persist_full_validation_stage(config)
    finally:
        for restore in reversed(restorers):
            restore()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
