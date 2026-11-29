# GGLR: Geometry-Guided Learnable Router

GGLR is a learned router for mixture-of-experts (MoE) language models. This repository contains the training and evaluation code, experiment recipes, and measured inputs for redrawing selected paper figures on CPU.

[Redraw figures](#redraw-figures) · [Prepare data](#prepare-nemotron-cc-v2-data) · [Train GGLR](#train-gglr) · [Reproduction map](paper/iclr2027/README.md)

## How GGLR works

GGLR uses the geometry of the tokens assigned to each expert to guide selection and update the learned router weights.

- To **select two experts**, the router centers each token's hidden state at the mean expert centroid and scales it by the experts' shared root-mean-square radius.
- The router computes **output weights** for the selected experts using the unit raw input direction.
- For each nonempty expert, a **moving average** estimates its centroid from raw inputs assigned across ranks and accumulated batches.
- Each **router update** combines the task optimizer's displacement with a displacement toward the centered centroid directions.

[<img src="paper/iclr2027/figures/gglr_method.png" width="560" alt="Schematic of GGLR expert selection and router updates">](paper/iclr2027/figures/gglr_method.png)

### Recorded endpoint results

At optimizer step 63,579, we evaluated the seed-42 checkpoints on the same held-out Nemotron sequences with routing state frozen. GGLR recorded a loss of **2.2960** and a global **MaxViO** of **0.037**, compared with **2.2974** and **0.608** for Original Loss-Free Balancing (LFB). **MaxViO** summarizes the most overloaded expert relative to uniform load per layer, averaged across layers. In the same recorded protocol, gain-normalized LFB had lower imbalance at the 95th percentile of 65,536-token windows.

See the [eight-method comparison](paper/iclr2027/figures/quality_global.png), [ablation results](paper/iclr2027/figures/ablation.png), [geometry results](paper/iclr2027/figures/geometry.png), and [efficiency figure](paper/iclr2027/figures/efficiency.png).

For a result-to-artifact map and the legacy five-method ledger workflow, see [`paper/iclr2027/README.md`](paper/iclr2027/README.md).

## Base CPU setup

All commands below assume execution from the repository root unless a subshell changes directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Redraw figures

Run these commands after the [base CPU setup](#base-cpu-setup). They use bundled measurements and cached coordinates.

```bash
python paper/iclr2027/figures/plot_results.py
python paper/iclr2027/figures/plot_population_tsne_latest_completed.py
python validation/downstream/aggregate.py validation/downstream/table.yaml
python training/efficiency/summarize.py
```

The first command writes eight PNG/PDF pairs to `outputs/figures/`. The second writes two PNG/PDF pairs with seven t-SNE panels, plus `population_color_ranks.csv`, to `paper/iclr2027/outputs/tsne/`. The [figure manifest](paper/iclr2027/repro_data/manifest.json) links the underlying measurements and coordinate caches.

The last two commands print the 40-cell downstream accuracy table and the B200 timing summary. All four commands completed locally with the bundled inputs.

## Prepare Nemotron-CC-v2 data

Request access to [nvidia/Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) and make `HF_TOKEN` available in your environment.

The [download config](flame/configs/data_preparation/download_nemotron.json) selects Parquet files and writes them with a manifest under `data/nemotron-raw`. The [shuffle config](flame/configs/data_preparation/shuffle_nemotron.json) uses seed 42 to group and shuffle the documents, holds out group 29, and writes shards with `training_files.txt` and `validation_files.txt` under `data/nemotron-shuffled`.

The downloader reads Hugging Face `main`, which can change. Exact replay requires verified original shards and ordered manifests. Training and validation use the matching DeepSeek-V3-0324 tokenizer through `LlamaTokenizerFast`. Local checks covered the configuration and a shuffle fixture. Full gated download and paper data replay remain unrun.

```bash
python flame/scripts/download_anonymous_moe_d004_raw_continuation_runtime.py flame/configs/data_preparation/download_nemotron.json
python flame/scripts/anonymous_moe_d004_group_row_shuffle_parallel_runtime.py flame/configs/data_preparation/shuffle_nemotron.json
```

## GPU environment (training and validation)

GPU training uses Linux x86-64, Python 3.12, and matched CUDA/PyTorch dependencies. The FlashAttention wheel below targets PyTorch 2.7 and the C++11 ABI. The CuTe DSL runtime needs a CUDA 12.9-capable driver. This is the dependency recipe for the training launcher. [`flame/pyproject.toml`](flame/pyproject.toml) describes the package extras, and [WikiText-2](#wikitext-2-perplexity) uses its own environment. The GPU installation recipe received static verification.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1'
python -m pip install 'torchdata==0.11.0' 'transformers==4.57.6' 'wandb==0.28.0' \
  'cuda-python==12.9.5' 'sonic-moe==0.1.1' \
  'torchtitan @ git+https://github.com/pytorch/torchtitan.git@0b44d4c' -e ./flame/3rdparty/flash-linear-attention
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

## Train GGLR

After setting up the GPU environment, data, and matching tokenizer, copy [`flame/configs/anonymous_moe_open_source_clean_paths.example.yaml`](flame/configs/anonymous_moe_open_source_clean_paths.example.yaml) outside the repository tree as `PATHS.yaml`, and populate project root, device visibility, data root/split, tokenizer, Python, and output paths. Relative paths resolve from `remote_project_root`. When using the example data layout, set `dataset.root` to `data/nemotron-shuffled` and `dataset.split` to `train`.

Choose a run YAML from [`flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/`](flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/).

- `01_direct_sigmoid_normalized_lambda050_smoke.yaml`: 1 GPU, 5 optimizer steps, offline W&B.
- `01_direct_sigmoid_normalized_lambda050_formal.yaml`: 8-H100 GGLR layout (24 sequences/GPU/microbatch, 2 accumulation steps, context length 4096, 63,579 steps, Muon and AdamW). Configure eight visible devices or remove the device key to inherit a scheduler-provided eight-device list (the template's single-device entry overrides it).

The formal-v3/direct model configuration selects the [GGLR trainer](flame/flame/train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py), which uses the [router implementation](flame/custom_components/anonymous_moe_direct_debug_centered_query_radius_select_formal_moe_load_balance_runtime.py) and [ordered manifest loader](flame/flame/data.py). Formal Weights & Biases (W&B) logging uses the operator’s entity and project. Logs remain syncable in offline mode if the service check fails.

The launcher writes checkpoints and logs to the configured paths. The repository includes eight seed-42 formal recipes, two LFB seed-43 repeat recipes, and six ablation recipes. The documentation refresh checked configuration selection without running GPU training.

Set `PATHS` to your filled-in paths YAML, and select the run YAML before checking and launching. The block uses the smoke recipe.

```bash
PATHS=/path/to/PATHS.yaml
RUN=flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_smoke.yaml
python flame/scripts/path_yaml_exports.py check "$PATHS"
python flame/scripts/formal_v3_run_yaml.py check "$RUN"
bash training/anonymous_moe_open_source_clean_train.sh \
  --paths-config "$PATHS" --run-config "$RUN"
```

## Frozen Nemotron validation

This workflow uses the GPU environment, a trained checkpoint, the matching tokenizer, and the validation manifests. For GGLR, copy its [metric-suite YAML](flame/configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_anonymous_moe_centered_query_radius_full_runtime.yaml) to `VALIDATION.yaml`. Set the checkpoint, input manifests, tokenizer, device layout, target budget, and output root. The [suite directory](flame/configs/anonymous_moe_open_source_d004_h100_validation/) also contains the baseline and repeat recipes.

The wrapper runs frozen inference and writes raw validation artifacts under the configured output root. The recorded endpoint protocol used eight ranks, 48 sequences per rank, and 64 batches for 100,638,720 shifted targets. Local checks parsed eight seed-42 and six repeat configurations. Scoring the paper checkpoints requires the original external inputs.

```bash
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_centered_query_radius_runtime.sh VALIDATION.yaml
```

## WikiText-2 perplexity

Use a separate environment with `transformers==5.12.1`. Update [`flame/configs/wikitext/prepare.yaml`](flame/configs/wikitext/prepare.yaml) and [`flame/configs/wikitext/gglr_seed42.yaml`](flame/configs/wikitext/gglr_seed42.yaml) with paths to the matching tokenizer, cache, and checkpoint.

The preparation command creates the token cache with added special tokens disabled. The scoring command uses the cache and checkpoint to write JSON metrics and offline logs. Local CPU preparation matched the archived 318,523 shifted targets and window count. Checkpoint scoring remains unrun locally.

```bash
(
  cd flame
  python -m flame.anonymous_moe_wikitext_ppl_config_runtime configs/wikitext/prepare.yaml
  python -m flame.anonymous_moe_wikitext_ppl_config_runtime configs/wikitext/gglr_seed42.yaml
)
```

## Downstream evaluation

The plan covers HellaSwag, PIQA, ARC-Easy, ARC-Challenge, and SST-2. [`paper.yaml`](validation/downstream/paper.yaml) generates 81 job YAMLs under `outputs/downstream/configs/`. Supply the checkpoint and tokenizer paths in the chosen job YAML. GPU inference with `lm-eval[hf]==0.4.13` writes a `*-results.json` per job under `outputs/downstream/`. [`table_fresh.yaml`](validation/downstream/table_fresh.yaml) aggregates the fresh results to stdout after the plan finishes. Local verification covered job generation and aggregation of bundled scores. GPU inference remains unrun locally.

```bash
python -m pip install 'lm-eval[hf]==0.4.13'
python validation/downstream/run.py validation/downstream/paper.yaml
python validation/downstream/run.py outputs/downstream/configs/gglr-train42-eval42-main.yaml
python validation/downstream/aggregate.py validation/downstream/table_fresh.yaml
```

## Geometry recomputation

Fill in the [DeepSeek-V4-Flash](validation/geometry/deepseek-v4-flash.json) and [MiniMax-M2.7](validation/geometry/minimax-m2.7.json) configs with the matching weights, tokenizers, data, and GPU settings. The first two commands collect public-model captures. The analyzer uses `scikit-learn` from the Flame analysis extras. Its [configuration](validation/geometry/analysis.json) specifies the public captures and external controlled-run artifacts that it reads to produce geometry analysis. Full recomputation on the original inputs remains unverified.

```bash
python validation/geometry/capture_public.py validation/geometry/deepseek-v4-flash.json
python validation/geometry/capture_public.py validation/geometry/minimax-m2.7.json
python validation/geometry/analyze.py validation/geometry/analysis.json
```

## Repository layout

| Directory | Contents |
| --- | --- |
| [`flame/`](flame/) | Training, data loading, model and router code, plus experiment configurations. |
| [`training/`](training/) | Shared training launcher and timing-log summary. |
| [`validation/`](validation/) | Downstream evaluation and geometry tools. Frozen Nemotron launchers live in [`flame/scripts/`](flame/scripts/). |
| [`paper/iclr2027/`](paper/iclr2027/) | Reproduction map, measured values, figure scripts and compact inputs. |

## License notices

GGLR uses the [MIT License](LICENSE). See the notices for [Flash Linear Attention](flame/3rdparty/flash-linear-attention/LICENSE) and [SonicMoE](validation/downstream/LICENSE.sonic-moe).
