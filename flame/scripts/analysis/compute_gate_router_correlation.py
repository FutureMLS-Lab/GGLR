#!/usr/bin/env python3
"""Compute last-layer gate/router correlations from checkpoint and geometry data."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner


PROTOCOL = (
    "last_layer_actual_top2_pairs;"
    "expert_gate=mean(SiLU(even_c_fc_projection));"
    "within_expert_population_zscore_then_pooled_Pearson"
)


def load_runs(config: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(config["runs_manifest"])
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        report = json.load(handle)
    return [
        {
            "method": row["method"],
            "checkpoint": row["checkpoints"][0],
            "source_dir": row["source_dir"],
        }
        for row in report["runs"]
        if row["group"] == config["run_group"]
    ]


def compute_run(
    run: dict[str, Any], layer: int, expert_count: int, device: torch.device
) -> dict[str, Any]:
    started = time.time()
    reader = dcp.FileSystemReader(run["checkpoint"])
    metadata = reader.read_metadata()
    stem = f"model.model.layers.{layer}."
    keys = [
        key
        for key in metadata.state_dict_metadata
        if key.startswith(stem)
        and (
            ".moe.c_fc." in key
            or ".moe.router." in key
            or "hybrid_v3_centroids" in key
            or "hybrid_v3_bootstrap_complete" in key
            or key.endswith("geo_router.centroids")
        )
    ]
    state = {
        key: torch.empty(
            metadata.state_dict_metadata[key].size,
            dtype=metadata.state_dict_metadata[key].properties.dtype,
        )
        for key in keys
    }
    dcp.load(
        state,
        storage_reader=reader,
        planner=DefaultLoadPlanner(flatten_state_dict=False),
    )

    source_dir = Path(run["source_dir"])
    samples = torch.load(
        source_dir / "geometry-samples.pt",
        map_location="cpu",
        weights_only=True,
    )
    h = samples[str(layer)].to(device)
    del samples
    geometry = json.loads(
        (source_dir / "geometry-global.json").read_text(encoding="utf-8")
    )
    sample = geometry["layers"][str(layer)]["sample"]
    top = torch.tensor(sample["actual_top2"], device=device)
    identities = sample["identities"]
    w = state[stem + "moe.c_fc.weight"].to(device)
    rw = state[stem + "moe.router.weight"].to(device)

    kind = run["method"]
    scores: dict[str, torch.Tensor] = {}
    if kind == "GGLR":
        unit = F.normalize(h.float(), dim=-1, eps=1e-8).to(h.dtype)
        centroids = state[stem + "hybrid_v3_centroids"].to(device).float()
        mean = centroids.mean(0, keepdim=True)
        radius = (centroids - mean).square().sum(-1).mean().sqrt()
        bootstrap_complete = bool(
            state[stem + "hybrid_v3_bootstrap_complete"].item()
        )
        query = (
            ((h.float() - mean) / radius.clamp_min(1e-8)).to(h.dtype)
            if bootstrap_complete
            else unit
        )
        scores["gain_pre_sigmoid"] = F.linear(unit, rw).float()
        scores["selection_pre_sigmoid"] = F.linear(query, rw).float()
    elif kind == "Online K-means":
        centroids = state[stem + "geo_router.centroids"].to(device).float()
        scores["unbiased_centroid_cosine"] = F.normalize(
            h.float(), dim=-1
        ) @ F.normalize(centroids, dim=-1).T
    else:
        scores["raw_pre_activation_logit"] = F.linear(h, rw).float()

    accum = {
        key: {"x": [], "y": [], "per_expert": []} for key in scores
    }
    for expert in range(expert_count):
        ids = (top == expert).any(-1).nonzero().flatten()
        n = ids.numel()
        gh = F.linear(h.index_select(0, ids), w[expert, ::2, :]).float()
        y = F.silu(gh).mean(-1).double().cpu()
        del gh
        for key, score in scores.items():
            x = score.index_select(0, ids)[:, expert].double().cpu()
            score_std = x.std(correction=0)
            gate_std = y.std(correction=0)
            row = {
                "expert": expert,
                "n": n,
                "score_std": score_std.item(),
                "gate_mean_std": gate_std.item(),
            }
            if n > 1 and score_std > 0 and gate_std > 0:
                zx = (x - x.mean()) / score_std
                zy = (y - y.mean()) / gate_std
                row["pearson"] = float((zx * zy).mean())
                accum[key]["x"].append(zx)
                accum[key]["y"].append(zy)
            else:
                row["pearson"] = None
            accum[key]["per_expert"].append(row)

    metrics = {}
    for key, values in accum.items():
        x = torch.cat(values["x"])
        y = torch.cat(values["y"])
        metrics[key] = {
            "within_expert_standardized_pooled_pearson": float(
                torch.corrcoef(torch.stack([x, y]))[0, 1]
            ),
            "paired_count": x.numel(),
            "per_expert": values["per_expert"],
        }

    result = {
        **run,
        "layer": layer,
        "sample_count": h.shape[0],
        "actual_routed_pairs": top.numel(),
        "identity_count": len(identities),
        "metrics": metrics,
        "elapsed_seconds": time.time() - started,
        "loaded_keys": keys,
        "selected_storage_bytes": sum(
            value.length
            for storage_key, value in metadata.storage_data.items()
            if storage_key.fqn in keys
        ),
    }
    del h, w, rw, state, scores, accum
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))

    torch.set_num_threads(int(config["torch_threads"]))
    device = torch.device(config["device"])
    runs = load_runs(config)
    results = [
        compute_run(
            run,
            layer=int(config["layer"]),
            expert_count=int(config["expert_count"]),
            device=device,
        )
        for run in runs
    ]
    document = {
        "protocol": PROTOCOL,
        "gate_projection_dtype": "bf16; SiLU and mean fp32",
        "torch": torch.__version__,
        "device": str(device),
        "results": results,
    }
    output_path = Path(config["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "run_count": len(results)}))


if __name__ == "__main__":
    main()
