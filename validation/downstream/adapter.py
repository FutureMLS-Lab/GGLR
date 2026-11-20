"""Score zero-shot multiple-choice requests with frozen routing state."""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import lm_eval
import torch
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.utils import handle_non_serializable
from lm_eval.api.model import TemplateLM

from flame.anonymous_moe_wikitext_ppl_config_runtime import load_checkpoint


class FrozenMoEMultipleChoiceLM(TemplateLM):
    """Candidate likelihoods; the five MC tasks do not request generation/PPL."""

    loglikelihood_rolling = None
    generate_until = None

    def __init__(self, model, tokenizer, evaluation):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self._device = next(model.parameters()).device
        self.max_length = int(evaluation["context_length"])
        self.batch_size = int(evaluation["batch_size"])
        self.scored_requests = 0
        self.shifted_targets = 0
        self.truncated_contexts = 0
        self.longest_sequence = 0
        self.request_order = evaluation["request_order"]
        self.execution_trace = []

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        # Preserve the checkpoint's training tokenizer and no automatic BOS/EOS.
        return self.tokenizer.encode(string, add_special_tokens=False, **kwargs)

    def _encode_pair(self, context, continuation):
        """Fixed prompt IDs and complete target IDs; native trailing-space transfer, no added specials."""
        boundary = len(context.rstrip())
        continuation = context[boundary:] + continuation
        return (
            self.tok_encode(context[:boundary]),
            self.tok_encode(continuation, add_special_tokens=False),
        )


def evaluate(config, adapter_class):
    from transformers import LlamaTokenizerFast, __version__ as transformers_version

    evaluation = config["evaluation"]
    sample_selection = evaluation.get("samples")
    output_path = Path(evaluation["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    task_manager = TaskManager()
    task_configs = [
        {
            **load_yaml(task_manager.task_index[name].yaml_path),
            **evaluation["task_overrides"][name],
        }
        for name in evaluation["tasks"]
    ]
    tasks = task_manager.load(task_configs)["tasks"]
    selected_run = config["selected_run"]
    wandb_config = config["wandb"]
    samples_path = Path(evaluation["samples_path"])
    for directory in (samples_path.parent, Path(wandb_config["directory"])):
        directory.mkdir(parents=True, exist_ok=True)
    tokenizer = LlamaTokenizerFast.from_pretrained(evaluation["tokenizer_path"])
    protocol = {
        "tokenizer": str(evaluation["tokenizer_path"]),
        "tokenizer_loader": "transformers.LlamaTokenizerFast.from_pretrained",
        "tokenizer_class": type(tokenizer).__name__,
        "transformers_version": transformers_version,
        "pair_encoding": adapter_class._encode_pair.__doc__,
        "pre_tokenizer": str(tokenizer.backend_tokenizer.pre_tokenizer),
        "add_special_tokens": False,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "context_length": int(evaluation["context_length"]),
        "context_truncation": "physical input at most context_length; truncate left context, retain every candidate target",
        "candidate_score": "sum of encoded target-token logprobs; nonempty targets use target-only output projection",
        "greedy": "all encoded targets match per-token argmax; an empty target has no mismatch",
        "zero_target_semantics": "logprob 0.0 and greedy True describe the empty token sequence; nonempty literal text remains unmeasured",
        "batch_size": int(evaluation["batch_size"]),
        "request_order": evaluation["request_order"],
        "multirow_padding": "right, with native attention mask",
        "pad_token_id": tokenizer.pad_token_id,
        "tasks": evaluation["tasks"],
        "samples": sample_selection,
        "samples_path": str(samples_path),
    }
    import wandb

    run = wandb.init(
        mode=wandb_config["mode"], entity=wandb_config["entity"],
        project=wandb_config["project"], group=wandb_config["group"],
        job_type=wandb_config["job_type"], name=selected_run["run_identity"],
        dir=str(Path(wandb_config["directory"])),
        config={
            "method": selected_run["method"],
            "checkpoint": selected_run["checkpoint_path"],
            "evaluation": evaluation, **protocol,
        },
    )
    exit_code = 1
    try:
        model, provenance = load_checkpoint(
            selected_run["method"], selected_run["checkpoint_path"], evaluation["device"],
            selected_run["model_module"], selected_run["model_config"],
        )
        print(json.dumps({"loaded": provenance}, sort_keys=True), flush=True)
        adapter = adapter_class(model, tokenizer, evaluation)
        persistent_keys = set(model.state_dict())
        before = {
            key: value.detach().cpu().clone()
            for key, value in model.named_buffers() if key in persistent_keys
        }
        started = time.perf_counter()
        result = lm_eval.simple_evaluate(
            model=adapter, tasks=list(tasks.values()), task_manager=task_manager,
            num_fewshot=int(evaluation["num_fewshot"]),
            batch_size=int(evaluation["batch_size"]), device=evaluation["device"],
            limit=evaluation["limit"], bootstrap_iters=int(evaluation["bootstrap_iters"]),
            samples=sample_selection,
            log_samples=bool(evaluation["log_samples"]),
            random_seed=evaluation["random_seed"],
            numpy_random_seed=evaluation["numpy_random_seed"],
            torch_random_seed=evaluation["torch_random_seed"],
            fewshot_random_seed=evaluation["fewshot_random_seed"],
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        result["changed_persistent_buffers"] = [
            key for key, value in model.named_buffers()
            if key in before and not torch.equal(before[key], value.detach().cpu())
        ]
        result["frozen_persistent_buffers"] = len(before)
        result["scored_requests"] = adapter.scored_requests
        result["shifted_targets"] = adapter.shifted_targets
        result["truncated_contexts"] = adapter.truncated_contexts
        result["longest_sequence"] = adapter.longest_sequence
        result["forward_calls"] = len(adapter.execution_trace)
        result["execution_trace"] = adapter.execution_trace
        samples = result.pop("samples")
        with samples_path.open("w") as handle:
            for task, rows in samples.items():
                for row in rows:
                    # Preserve actual requests/responses, without standalone hash bookkeeping.
                    sample = {key: value for key, value in row.items()
                              if key not in ("doc_hash", "prompt_hash", "target_hash")}
                    handle.write(json.dumps({"task": task, **sample}, default=handle_non_serializable) + "\n")
        result.update(provenance)
        result["run_identity"] = selected_run["run_identity"]
        result["protocol"] = protocol
        result["repeat_metadata"] = config["repeat_metadata"]
        result["fast_inference"] = {
            "batch_cap": adapter.batch_size,
            "max_padded_tokens": adapter.max_padded_tokens,
            "projection_chunk_tokens": adapter.projection_chunk_tokens,
            "compare_legacy_ce": adapter.compare_legacy,
            "legacy_same_hidden_comparisons": adapter.comparisons,
            "target_only_projection": True,
        }
        result["runtime"] = {
            "python": platform.python_version(), "torch": torch.__version__,
            "device": str(adapter.device), "cuda": torch.version.cuda,
            "lm_eval": version("lm_eval"),
        }
        result["finished_pdt"] = datetime.now(timezone(timedelta(hours=-7))).isoformat()
        if torch.device(evaluation["device"]).type == "cuda":
            result["torch_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(adapter.device)
            result["torch_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(adapter.device)
        output_path.write_text(json.dumps(result, indent=2, default=handle_non_serializable) + "\n")
        run.log({
            "downstream/" + task + "/" + key: value
            for task, metrics in result["results"].items()
            for key, value in metrics.items() if isinstance(value, (int, float))
        })
        print(json.dumps(result, indent=2, default=handle_non_serializable), flush=True)
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)
