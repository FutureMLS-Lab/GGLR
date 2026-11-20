from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from population import D003Population, SAMPLE_SEED, SAMPLE_TOKENS, build_d003_population


class PublicGeometryCapture:
    def __init__(
        self, population: D003Population, layer_count: int, expert_count: int, hidden_size: int
    ) -> None:
        self.population = population
        self.hidden = np.empty((SAMPLE_TOKENS, hidden_size), dtype=np.float32)
        self.routes = np.empty((SAMPLE_TOKENS, 2), dtype=np.int16)
        self.counts = np.zeros((layer_count, expert_count), dtype=np.int64)
        self.sums = np.zeros((layer_count, expert_count, hidden_size), dtype=np.float32)
        self.final_layer = layer_count - 1

    def start_sequence(self, sequence_index: int) -> None:
        sequence_length = len(self.population.input_ids[sequence_index])
        base = sequence_index * sequence_length
        positions = np.arange(sequence_length) + base
        self.chosen = np.flatnonzero(np.isin(positions, self.population.sample_global_indices))
        self.targets = np.searchsorted(self.population.sample_global_indices, positions[self.chosen])

    def observe(self, layer: int, hidden: Any, selected: Any) -> None:
        import torch

        rows = hidden.detach().reshape(-1, hidden.shape[-1])
        selected = selected.detach().reshape(-1, selected.shape[-1])[:, :2]
        chosen = torch.from_numpy(self.chosen)
        sample = rows[chosen.to(rows.device)].float().cpu().numpy()
        routes = selected[chosen.to(selected.device)].cpu().numpy()
        for experts in routes.T:
            np.add.at(self.counts[layer], experts, 1)
            np.add.at(self.sums[layer], experts, sample)
        if layer == self.final_layer:
            self.hidden[self.targets] = sample
            self.routes[self.targets] = routes

    def write(self, config: dict, native_top_k: int, learned_rows: dict[int, Any]) -> None:
        identities = []
        sequence_length = len(self.population.input_ids[0])
        for global_index in self.population.sample_global_indices:
            sequence, position = divmod(int(global_index), sequence_length)
            identities.append(
                f"{self.population.document_ids[sequence][position]}|{sequence}|{position}|"
                f"{self.population.input_ids[sequence][position]}"
            )
        output = Path(config["capture_output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            rows=self.hidden,
            routes=self.routes,
            identities=np.asarray(identities),
            layer=self.final_layer,
            model=config["model"],
            revision=config["revision"],
            native_top_k=native_top_k,
            sample_seed=SAMPLE_SEED,
            population_sums=self.sums,
            population_counts=self.counts,
            **{
                f"router_rows_{layer}": rows.detach().float().cpu().numpy()
                for layer, rows in learned_rows.items()
            },
        )


def capture_deepseek(config: dict) -> None:
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(config["inference_source"]).resolve()))
    from model import ModelArgs, Transformer

    world_size, rank, local_rank = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    torch.set_default_dtype(torch.bfloat16)
    args = ModelArgs(**json.loads(Path(config["native_config_path"]).read_text()))
    model = Transformer(args).cuda().eval()
    converted = Path(config["converted_path"])
    load_model(model, str(converted / f"model{rank}-mp{world_size}.safetensors"), strict=False)
    torch.set_default_device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(converted, local_files_only=True)
    population = build_d003_population(tokenizer, config["d003_data_root"], config["geometry_sequence_length"])
    handles = []
    if rank == 0:
        capture = PublicGeometryCapture(population, len(model.layers), args.n_routed_experts, args.dim)
        learned_rows = {}
        for layer, block in enumerate(model.layers):
            gate = block.ffn.gate
            if not gate.hash:
                learned_rows[layer] = gate.weight

            def hook(_module, inputs, result, *, layer=layer):
                capture.observe(layer, inputs[0], result[1])

            handles.append(gate.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            for sequence, token_ids in enumerate(population.input_ids):
                if rank == 0:
                    capture.start_sequence(sequence)
                model(torch.tensor([token_ids], device="cuda", dtype=torch.long), start_pos=0)
        if rank == 0:
            capture.write(config, args.n_activated_experts, learned_rows)
    finally:
        for handle in handles:
            handle.remove()
        dist.destroy_process_group()


def capture_minimax(config: dict) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot = config["snapshot_path"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).eval()
    population = build_d003_population(tokenizer, config["d003_data_root"], config["geometry_sequence_length"])
    layers = model.model.layers
    native = model.config
    capture = PublicGeometryCapture(
        population, len(layers), int(native.num_local_experts), int(native.hidden_size)
    )
    handles = []
    original_routes = []
    learned_rows = {}
    latest_hidden = {}
    for layer, decoder_layer in enumerate(layers):
        moe = decoder_layer.block_sparse_moe
        learned_rows[layer] = moe.gate.weight

        def pre_hook(_module, inputs, *, layer=layer):
            latest_hidden[layer] = inputs[0]

        handles.append(moe.gate.register_forward_pre_hook(pre_hook))
        original = moe.route_tokens_to_experts

        def wrapped(router_logits, *, layer=layer, original=original):
            selected = original(router_logits)
            capture.observe(layer, latest_hidden.pop(layer), selected[0])
            return selected

        moe.route_tokens_to_experts = wrapped
        original_routes.append((moe, original))
    try:
        with torch.inference_mode():
            for sequence, token_ids in enumerate(population.input_ids):
                capture.start_sequence(sequence)
                model(input_ids=torch.tensor([token_ids], device="cuda", dtype=torch.long))
        capture.write(config, int(native.num_experts_per_tok), learned_rows)
    finally:
        for handle in handles:
            handle.remove()
        for moe, original in original_routes:
            moe.route_tokens_to_experts = original


def main() -> None:
    config_path = Path(sys.argv[1])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    os.environ["CUDA_VISIBLE_DEVICES"] = config["cuda_visible_devices"]
    if config["capture_model"] == "deepseek" and "RANK" not in os.environ:
        command = [
            sys.executable,
            "-m", "torch.distributed.run",
            "--nproc-per-node", str(config["world_size"]),
            "--master-port", str(config["master_port"]),
            str(Path(__file__).resolve()),
            str(config_path),
        ]
        raise SystemExit(subprocess.run(command).returncode)
    runner = {"deepseek": capture_deepseek, "minimax": capture_minimax}[config["capture_model"]]
    runner(config)


if __name__ == "__main__":
    main()
