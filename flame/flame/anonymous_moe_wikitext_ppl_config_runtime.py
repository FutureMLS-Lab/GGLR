"""Wikipedia-only frozen-checkpoint PPL; no training or metric-suite execution.

Data/overlapping windows follow https://huggingface.co/docs/transformers/perplexity
and https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py.
Count labels AFTER the causal shift, including the final partial window.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch


FLAME_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = (
    "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_aux_loss_paper_aligned.yaml",
    "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_sign_bias_original.yaml",
    "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_sign_bias_sigmoid_normalized.yaml",
    "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_online_kmeans_paper.yaml",
    "configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_anonymous_moe_centered_query_radius_full_runtime.yaml",
)


def prepare_tokens(tokenizer_path, cache_dir=None, *, add_special_tokens=True):
    from datasets import load_dataset
    from transformers import LlamaTokenizerFast, __version__ as transformers_version

    dataset = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir
    )
    # Match flame.data and the checkpoint metric dataloader, including HF's versioned alias.
    tokenizer = LlamaTokenizerFast.from_pretrained(tokenizer_path)
    text = "\n\n".join(dataset["text"])
    ids = tokenizer(text, add_special_tokens=add_special_tokens, return_tensors="pt").input_ids
    protocol = {
        "dataset": "Salesforce/wikitext",
        "configuration": "wikitext-2-raw-v1",
        "split": "test",
        "rows": len(dataset),
        "characters": len(text),
        "join": "\\n\\n",
        "tokenizer": str(tokenizer_path),
        "tokenizer_loader": "transformers.LlamaTokenizerFast.from_pretrained",
        "tokenizer_class": type(tokenizer).__name__,
        "transformers_version": transformers_version,
        "pre_tokenizer": str(tokenizer.backend_tokenizer.pre_tokenizer),
        "add_special_tokens": add_special_tokens,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "first_token_ids": ids[0, :8].tolist(),
        "last_token_ids": ids[0, -8:].tolist(),
        "input_tokens": ids.numel(),
        "predictable_targets": ids.numel() - 1,
    }
    return {"input_ids": ids, "protocol": protocol}


def load_checkpoint(method, checkpoint_path, device, model_module=None, model_config=None):
    import yaml
    import torch.distributed.checkpoint as dcp
    from fla.modules import FusedLinearCrossEntropyLoss

    if model_module is None or model_config is None:
        records = {}
        for relative_path in CONTRACTS:
            records.update(yaml.safe_load((FLAME_ROOT / relative_path).read_text())["method_contracts"])
        record = records[method]
        model_module = model_module or record["route_module"]
        model_config = model_config or record["model_config"]
    owner = importlib.import_module(model_module)
    config_path = FLAME_ROOT / model_config
    config = owner.MoETransformerConfig.from_pretrained(config_path)
    model = owner.MoETransformerForCausalLM(config)
    model.criterion = FusedLinearCrossEntropyLoss(num_chunks=8)
    metadata = dcp.FileSystemReader(checkpoint_path).read_metadata()
    state = {
        key: torch.empty_like(value, device="cpu", dtype=metadata.state_dict_metadata["model." + key].properties.dtype)
        for key, value in model.state_dict().items()
    }
    step_metadata = metadata.state_dict_metadata["train_state.step"]
    restored = {
        "model": state,
        "train_state": {"step": torch.empty(step_metadata.size, dtype=step_metadata.properties.dtype)},
    }
    dcp.load(restored, checkpoint_id=checkpoint_path, no_dist=True)
    incompatible = model.load_state_dict(restored["model"], assign=True)
    model.tie_weights()
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    provenance = {
        "method": method,
        "checkpoint": str(checkpoint_path),
        "step": int(restored["train_state"]["step"].item()),
        "model_module": model_module,
        "model_config": str(config_path),
        "checkpoint_model_entries": sum(k.startswith("model.") for k in metadata.state_dict_metadata),
        "loaded_model_entries": len(state),
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
        "checkpoint_dtypes": sorted({str(value.dtype) for value in state.values()}),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, provenance


def evaluate_wikitext_ppl(model, input_ids, *, context_length=4096, stride=2048, max_windows=None, progress=print):
    """Return token-weighted LM NLL/PPL with overlapping context counted once."""
    device = next(model.parameters()).device
    original_training = model.training
    model.eval()
    persistent_keys = set(model.state_dict())
    before = {
        key: value.detach().cpu().clone()
        for key, value in model.named_buffers() if key in persistent_keys
    }
    total_nll = 0.0
    total_targets = 0
    previous_end = 0
    windows = 0
    started = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, input_ids.size(1) - 1, stride):
            end = min(begin + context_length, input_ids.size(1))
            new_targets = end - previous_end
            window = input_ids[:, begin:end].to(device)
            labels = window.clone()
            labels[:, :-new_targets] = -100
            positions = torch.arange(window.size(1), device=device, dtype=torch.int32).unsqueeze(0)
            output = model(
                input_ids=window, labels=labels, position_ids=positions,
                use_cache=False, freeze_routing_state=True, is_metrics_probe=True,
                validation_fused_linear_ce=True,
            )
            targets = int((labels[..., 1:] != -100).sum().item())
            nll = float(output.lm_loss.item())
            total_nll += nll * targets
            total_targets += targets
            windows += 1
            previous_end = end
            progress(json.dumps({"window": windows, "begin": begin, "end": end, "targets": targets, "mean_nll": nll, "cumulative_targets": total_targets}, sort_keys=True))
            if end == input_ids.size(1) or (max_windows is not None and windows >= max_windows):
                break
    changed_buffers = [
        key for key, value in model.named_buffers()
        if key in before and not torch.equal(before[key], value.detach().cpu())
    ]
    model.train(original_training)
    return {
        "context_length": context_length, "stride": stride, "windows": windows,
        "complete_test": previous_end == input_ids.size(1),
        "last_window_end": previous_end, "shifted_targets": total_targets,
        "nll_sum": total_nll, "mean_nll": total_nll / total_targets,
        "perplexity": math.exp(total_nll / total_targets),
        "elapsed_seconds": time.perf_counter() - started,
        "changed_persistent_buffers": changed_buffers,
        "frozen_persistent_buffers": len(before),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parsed = parser.parse_args()
    import yaml

    config = yaml.safe_load(parsed.config.read_text())
    if config.get("prepare_only", False):
        preparation = config["preparation"]
        prepared = prepare_tokens(
            preparation["tokenizer_path"],
            preparation.get("cache_dir"),
            add_special_tokens=preparation.get("add_special_tokens", True),
        )
        tokens_path = Path(preparation["tokens_path"])
        tokens_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(prepared, tokens_path)
        print(json.dumps(prepared["protocol"], indent=2), flush=True)
        return

    selected_run = config["selected_run"]
    evaluation = config["evaluation"]
    wandb_config = config["wandb"]
    args = argparse.Namespace(
        method=selected_run["method"],
        checkpoint=selected_run["checkpoint_path"],
        tokens=Path(evaluation["tokens_path"]),
        device=evaluation["device"],
        context_length=int(evaluation["context_length"]),
        stride=int(evaluation["stride"]),
        max_windows=evaluation["max_windows"],
        output=Path(evaluation["output_path"]),
    )
    prepared = torch.load(args.tokens, map_location="cpu", weights_only=True)
    import wandb

    run = wandb.init(
        mode=wandb_config["mode"], entity=wandb_config["entity"],
        project=wandb_config["project"], group=wandb_config["group"],
        job_type=wandb_config["job_type"], name=selected_run["run_identity"],
        dir=str(Path(wandb_config["directory"])),
        config={
            "method": args.method, "checkpoint": args.checkpoint,
            "context_length": args.context_length, "stride": args.stride,
            "max_windows": args.max_windows, **prepared["protocol"],
        },
    )
    exit_code = 1
    try:
        model, provenance = load_checkpoint(
            args.method, args.checkpoint, args.device,
            selected_run.get("model_module"), selected_run.get("model_config"),
        )
        print(json.dumps({"loaded": provenance}, sort_keys=True), flush=True)
        result = evaluate_wikitext_ppl(
            model, prepared["input_ids"], context_length=args.context_length,
            stride=args.stride, max_windows=args.max_windows,
            progress=lambda line: print(line, flush=True),
        )
        if torch.device(args.device).type == "cuda":
            result["torch_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
            result["torch_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(args.device)
        run.log({"wikitext/" + key: result[key] for key in ("mean_nll", "perplexity", "shifted_targets", "elapsed_seconds", "complete_test", "windows")})
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)
    result.update(provenance)
    result["protocol"] = prepared["protocol"]
    result["runtime"] = {"python": platform.python_version(), "torch": torch.__version__, "device": args.device, "cuda": torch.version.cuda}
    result["finished_pdt"] = datetime.now(timezone(timedelta(hours=-7))).isoformat()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
