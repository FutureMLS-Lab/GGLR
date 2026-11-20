"""Prepare the paper's downstream job configs or run one prepared job."""

import os
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
FLAME_ROOT = ROOT / "flame"


def jobs(config, table):
    for method, metadata in table["methods"].items():
        model_spec = config["models"][method]
        model = {key: model_spec[key] for key in ("method", "model_module", "model_config")}
        profile = config["batch_profiles"][model_spec["batch_profile"]]
        for training_seed in metadata["training_seeds"]:
            checkpoint = Path(config["checkpoint_root"]) / method / f"seed-{training_seed}" / f"step-{config['step']}"
            for eval_seed in table["evaluation_seeds"]:
                for name, tasks in config["task_groups"][model_spec["task_groups"]].items():
                    identity = f"{method}-train{training_seed}-eval{eval_seed}-{name}"
                    base = Path(config["output_dir"]) / identity
                    yield identity, {
                        "environment": config["environment"],
                        "quack_tuned": config["quack_tuned"],
                        "adapter": model_spec["batch_profile"],
                        "selected_run": {
                            **model, "checkpoint_path": str(checkpoint), "run_identity": identity,
                        },
                        "evaluation": {
                            **config["evaluation"], **profile,
                            "tasks": tasks,
                            "task_overrides": {task: config["task_overrides"][task] for task in tasks},
                            "output_path": str(base) + "-results.json",
                            "samples_path": str(base) + "-samples.jsonl",
                            "random_seed": eval_seed,
                            "numpy_random_seed": eval_seed,
                            "torch_random_seed": eval_seed,
                            "fewshot_random_seed": eval_seed,
                        },
                        "repeat_metadata": {
                            "method": method,
                            "training_seed": training_seed,
                            "evaluation_seed": eval_seed,
                            "repeat": table["evaluation_seeds"].index(eval_seed) + 1,
                        },
                        "wandb": {
                            **config["wandb"],
                            "directory": str(base.parent / "runs" / identity),
                            "job_type": "zero-shot",
                        },
                    }


def run(config):
    os.chdir(ROOT)
    os.environ.update(config["environment"])
    sys.path[:0] = [str(FLAME_ROOT), str(FLAME_ROOT / "3rdparty" / "flash-linear-attention")]

    from native_gemm import configure_native_gemm

    calls = configure_native_gemm(config["quack_tuned"])

    from adapter import evaluate

    if config["adapter"] == "candidate_isolated":
        from ac_isolated import CandidateIsolatedACLM as adapter_class
    else:
        from batched import BatchedNativeLM as adapter_class
    evaluate(config, adapter_class)
    print(f"Native GEMM calls: {dict(calls)}", flush=True)


def main(config_path):
    config = yaml.safe_load(config_path.read_text())
    if "selected_run" in config:
        run(config)
        return

    table = yaml.safe_load((config_path.parent / config["table_config"]).read_text())
    directory = ROOT / config["output_dir"] / "configs"
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for identity, job in jobs(config, table):
        path = directory / f"{identity}.yaml"
        path.write_text(yaml.safe_dump(job, sort_keys=False))
        count += 1
    print(f"Wrote {count} downstream evaluation configs to {directory}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
