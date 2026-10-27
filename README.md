# GGLR — Geometry-Guided Learnable Router

GGLR is a learnable router for mixture-of-experts language models. It selects
experts using centered, radius-scaled input coordinates and combines task
optimization with updates toward centered expert centroids. Expert computation
and centroid statistics use the raw hidden states.

This repository provides GGLR training, baseline configurations, checkpoint
evaluation and routing analysis on the Flame training backend. Existing internal
module and configuration names are retained for checkpoint compatibility.

## Methods

| Method | 1.7B training configuration |
| --- | --- |
| GGLR | [gglr.yaml](flame/configs/train/1p7b/gglr.yaml) |
| Auxiliary-loss balancing | [auxiliary_loss.yaml](flame/configs/train/1p7b/auxiliary_loss.yaml) |
| Sign Original / Loss-Free Balancing | [sign_original.yaml](flame/configs/train/1p7b/sign_original.yaml) |
| Sign Normalized | [sign_normalized.yaml](flame/configs/train/1p7b/sign_normalized.yaml) |
| Online K-means | [online_kmeans.yaml](flame/configs/train/1p7b/online_kmeans.yaml) |

The release also includes [six 1.7B ablations](flame/configs/train/ablation_1p7b/) and
[five smoke configurations](flame/configs/train/smoke/).

## Installation

Use Python 3.12 or newer and a CUDA-enabled PyTorch environment compatible
with the selected kernels. The training dependencies specify Transformers
5.12.1, SonicMoE 0.1.2.post1 and TorchTitan at revision `0b44d4c`. FlashAttention
3 must be built separately with a matching `flash_attn_interface` module.

Establish the CUDA/PyTorch environment first. The pinned
[SonicMoE 0.1.2.post1 release](https://pypi.org/project/sonic-moe/0.1.2.post1/)
specifies CUDA 12.9 or newer and PyTorch 2.7 or newer; the supplied FA3 recipes
target Hopper-class hardware. Match the kernel builds to that environment.

Build FA3 in the selected CUDA/PyTorch environment before installing the
training stack. The [official FlashAttention v2.7.4.post1 Hopper instructions](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/README.md#flashattention-3-beta-release)
document the top-level interface used here:

```bash
git clone --branch v2.7.4.post1 --recursive https://github.com/Dao-AILab/flash-attention.git
cd flash-attention/hopper
python setup.py install
cd ../..
```

This identifies an official interface source; select compatible CUDA, PyTorch
and kernel builds for the target hardware. The release checks below did not
build or validate a complete GPU environment.

Clone the project, then install the bundled Flash Linear Attention source and
the GGLR backend with training and analysis dependencies:

```bash
git clone https://github.com/gyy0592/GGLR.git
cd GGLR
python -m pip install -e flame/3rdparty/flash-linear-attention
python -m pip install -e 'flame[training,analysis]'
```

The backend distribution is named `gglr-moe`; its Python modules retain the
`flame` and `custom_models` names used by the original checkpoints. Built
distributions include their required script helpers and configuration resources.

The saved model configurations select the SonicMoE backend. These dependency
specifications do not lock the complete environment; verify the CUDA, PyTorch
and kernel builds on the target hardware before training.

## Data and configuration

Provide the NVIDIA Nemotron-CC-v2 data, ordered training and validation
manifests, and the matching DeepSeek-V3 tokenizer files. D004 in existing
filenames identifies the processed dataset version. Preserve the configured
manifest order and tokenizer construction when reproducing those runs.

Training uses two persistent YAML files: a [paths configuration](flame/configs/paths.example.yaml)
for external inputs, the Python environment and output locations, and a run configuration
for the method, model, seed, batch, training budget and logging settings. Keep
private path configurations and credentials in ignored `.local/` storage or
outside the working tree. Fill external placeholders before running; runtime settings belong in configuration
files rather than command-line overrides.

### Preparing the dataset

The raw input is [NVIDIA Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2).
Download access requires an approved Hugging Face identity. Supply its token
through `HF_TOKEN`, keeping credentials outside configuration files.

Copy the [full-download template](flame/configs/data_preparation/charlie_moe_download_full.json)
and [parallel-preparation template](flame/configs/data_preparation/charlie_moe_shuffle_parallel.json)
to local configuration files. Set the download `output_root`, use that directory
as the preparation `input_root`, and choose a separate preparation `output_root`.
After replacing the path placeholders, run from the repository root:

```bash
python flame/scripts/download_anonymous_moe_d004_raw_continuation_runtime.py /absolute/path/download.json
python flame/scripts/anonymous_moe_d004_group_row_shuffle_parallel_runtime.py /absolute/path/shuffle.json
```

The download configuration starts from an empty selection with `old_root: null`.
It shuffles the official candidate list with seed 20260720, then selects two
successive segments of at least 100,000,000,000 bytes each, retaining whole files.
The raw `manifest.jsonl` records the actual selection; `download_status.jsonl`
and `final_status.json` record download outcomes. The upstream revision is
mutable `main`, so the recipe alone does not establish identical historical
file contents or selection when the upstream candidate list changes.

The preparation configuration uses seed 42, 64 groups and one validation group.
It writes shuffled Parquet shards under `parquet/train/` and
`parquet/validation/`, plus `training_files.txt`, `validation_files.txt` and
`metadata.json`. Manifest paths are relative to their containing directory;
the training loader consumes the saved order, tokenizes text and packs sequences.

A [serial template](flame/configs/data_preparation/charlie_moe_shuffle_serial.json)
uses the same data transformation through:

```bash
python flame/scripts/d003_group_row_shuffle_runtime.py /absolute/path/shuffle_serial.json
```

The [continuation template](flame/configs/data_preparation/charlie_moe_download_continuation.json)
uses the same downloader with an existing raw `manifest.jsonl` in `old_root`.
It downloads only the new segment into its `output_root`; prepare the full
dataset from a root containing both the old and new selected files.

## Training

From the repository root, copy the path template and configure your data,
tokenizer, Python environment, GPU devices and output directories:

```bash
mkdir -p .local
cp flame/configs/paths.example.yaml .local/paths.yaml
```

The Python environment path must contain `bin/python`. A five-update smoke
configuration is available for each method; for GGLR:

```bash
bash scripts/train.sh \
  --paths-config .local/paths.yaml \
  --run-config flame/configs/train/smoke/gglr.yaml
```

For full 1.7B GGLR training, select the formal configuration:

```bash
bash scripts/train.sh \
  --paths-config .local/paths.yaml \
  --run-config flame/configs/train/1p7b/gglr.yaml
```

CLI configuration paths and relative paths inside the paths YAML resolve from
the invocation directory. Run these commands from the repository root, or use
absolute paths. The run YAML's `model_config` resolves from the `flame/` backend
directory, or accepts an absolute path.

Each run YAML explicitly selects `launcher`, `trainer_module` and `seed`.
Copying or renaming a run YAML does not select a different algorithm. Preserve
these fields when adapting a configuration; update `model_config` if its model
JSON moves. Training runs in the backend directory selected by the paths file.

The 1.7B formal configuration uses 16 MoE layers, 32 experts, Top-2 routing,
BF16 and SonicMoE. Its budget is 63,579 optimizer steps on eight GPUs, with
per-GPU batch 24, gradient accumulation 2, effective global batch 384 and
checkpoint interval 500. Five-step smoke configurations use checkpoint interval
5 and offline W&B. Select the intended run YAML; retain its configured budget.

The six [1.7B ablation configurations](flame/configs/train/ablation_1p7b/) cover
No Centroid, No Geometry, mixing coefficient 0.25 or 0.75, and centroid EMA
momentum 0 or 0.5, all at seed 42. They retain 63,579 optimizer steps and
checkpoint interval 500. Configuration coverage does not establish that a
new complete training run has been performed.

## Evaluation and analysis

Start from the [GGLR validation template](flame/configs/anonymous_moe_open_source_d004_h100_validation/metric_suite_anonymous_moe_centered_query_radius_full_runtime.yaml)
or select the matching [baseline](flame/configs/anonymous_moe_open_source_d004_h100_validation/)
or [1.7B ablation suite](flame/configs/charlie_moe_pure_validation/).
Copy the selected YAML to `.local/validation.yaml` and bind the actual
checkpoint, data manifests, tokenizer, Python executables, GPU layout and
output directory.

The validation entry loads the selected checkpoint, evaluates the configured
validation budget and writes the paper's numerical and input-sample artifacts.
Set `launcher.training_steps` to the original training plan: 63,579 for the
supplied 1.7B recipes. Keep the method contract and metric definitions;
choose the evaluation budget in the persistent configuration.

Run from the repository root:

```bash
bash flame/scripts/validate_charlie_moe_pure_data.sh .local/validation.yaml
```

`launcher.flame_root` denotes the repository root, with `.` suitable for this
layout; `launcher.fla_source_path` is relative to it. Use repository-relative
or absolute paths for data, checkpoint and outputs, and preserve the matching
`selected_run.method`, checkpoint path and run identity.

The configuration selects the method, checkpoint, dataset manifests, tokenizer,
GPU layout, evaluation budget and output paths. Validation consumes external
checkpoints and writes metric and geometry data without saving a checkpoint.
Keep method, model scale, seed and checkpoint identities together when comparing
results.

The paper's evaluation reports D004 loss and perplexity, global and worst-layer
MARD/MaxVio, normalized load entropy, and the per-layer p95 over complete,
non-overlapping 65,536-token windows. Representation analysis uses sampled raw
inputs for mean separation, explained fraction, Silhouette, expert-neighborhood
overlap and Davies–Bouldin; learned router rows provide the router cosine
comparison. Source specialization reports token-weighted and document-weighted
normalized mutual information with a document-category shuffle reference.
Gate correlation uses the actually selected token–expert pairs and standardizes
router scores and expert gate responses within each expert.

### WikiText-2 perplexity

Copy the [token-preparation configuration](flame/configs/evaluation/wikitext2_tokens.example.json)
and [evaluation configuration](flame/configs/evaluation/wikitext2.example.json)
to `.local/wikitext2_tokens.json` and `.local/wikitext2.json`, respectively.
Bind the training-matched tokenizer and cache location in
`tokenization`, then use the same file as `evaluation.tokens_path`. Set the
selected checkpoint, output path and offline logging directory in the
evaluation configuration. Create the chosen token/output parent directories
before running.

With the project installed, run from the repository root:

```bash
python -m flame.anonymous_moe_wikitext_ppl_config_runtime .local/wikitext2_tokens.json
python -m flame.anonymous_moe_wikitext_ppl_config_runtime .local/wikitext2.json
```

The first configuration selects `operation: prepare_tokens` and reuses the
existing cache producer. The second consumes the saved tokens and checkpoint;
it uses a 4,096-token context, 2,048-token stride and frozen routing state.
The recorded protocol constructs the tokenizer with `LlamaTokenizerFast`.
Use repository-relative or absolute paths in these configurations. Token
preparation and GPU scoring require their actual external inputs; the package
checks did not regenerate the corpus or rerun checkpoint scoring.

### Routing and representation analysis

Aggregate completed validation outputs with the
[data-extraction configuration](flame/configs/data_only_analysis/charlie_moe_open_source_d004_h100_validation_data.json).
Copy it to `.local/validation_data.json`, set `mode` to `local` and point
`validation_root` at the validation output root. The existing extraction code
writes `summary.json` and the per-run input artifacts under `output_dir`:

```bash
python flame/scripts/extract_charlie_moe_open_source_d004_h100_validation_data.py .local/validation_data.json
```

The gate-correlation and source-specialization templates read `summary.json`;
the spatial-metric template selects the extracted per-run directories. Group
selections must match the validation configuration's `wandb.group`; update
those selections when renaming groups. Optional `mode: k8s` uses the
configuration's Kubernetes and remote-Python bindings to aggregate remote outputs.

| Analysis | Script and configuration |
| --- | --- |
| Silhouette, expert-neighborhood overlap and Davies–Bouldin | [Script](flame/scripts/analysis/compute_seven_sc.py), [configuration](flame/configs/data_only_analysis/compute_seven_sc.json) |
| Selected-expert gate-router correlation | [Script](flame/scripts/analysis/compute_gate_router_correlation.py), [configuration](flame/configs/data_only_analysis/compute_gate_router_correlation.json) |
| Source specialization using normalized mutual information | [Script](flame/scripts/analysis/summarize_expert_function_specialization.py), [configuration](flame/configs/data_only_analysis/summarize_expert_function_specialization.json) |

Copy the selected JSON templates to `.local/`, bind their metric/checkpoint
inputs and output paths, then run from the repository root:

```bash
python flame/scripts/analysis/compute_seven_sc.py .local/compute_seven_sc.json
python flame/scripts/analysis/compute_gate_router_correlation.py .local/compute_gate_router_correlation.json
python flame/scripts/analysis/summarize_expert_function_specialization.py .local/summarize_expert_function_specialization.json
```

These three tools take a positional configuration path. Their relative
input/output paths resolve from the working directory; use repository-relative
or absolute bindings when copying configurations into `.local/`.

These postprocessors require their configured inputs; they do not generate a
training run or replace checkpoint evaluation.

## Plotting

Create projection caches with the
[projection-data configuration](flame/configs/data_only_analysis/charlie_moe_openweight_lastlayer_tsne.json)
and the existing producer:

```bash
python flame/scripts/project_charlie_moe_openweight_lastlayer_tsne.py .local/projection.json
```

Copy that template to `.local/projection.json`. For the controlled comparison,
set `raw_inputs` to the five validation-run directories containing the geometry
JSON/PT artifacts and set `expert_count` to 32. For the public references, retain
the matching NPZ inputs and expert count. Use separate `output_root` and
`direct_stem` values for the two comparisons. These producer paths resolve from
the working directory. It writes `{direct_stem}.json` and one projection NPZ
per input; use that JSON as the corresponding renderer's metrics input.

Figure rendering is separate from numerical metric production. Copy and edit
the [result-figure configuration](scripts/plotting/plot_results.example.json)
or [t-SNE configuration](scripts/plotting/plot_population_tsne.example.json),
then run from the repository root:

```bash
python scripts/plotting/plot_results.py /absolute/path/plot_results.json
python scripts/plotting/plot_population_tsne_latest_completed.py /absolute/path/plot_tsne.json
```

Paths resolve relative to the configuration file. The result renderer reads
an external Markdown results ledger through `ledger` and writes three bar-chart
groups to `output_dir`. Its module docstring describes the required table
headings and columns; the renderer does not fill in missing experimental data.

The t-SNE renderer reads `metrics` JSON and projection caches. Each metrics row
provides `key`, `projection_cache` and
`metrics.original.slot0_davies_bouldin`; each NPZ cache provides `coordinates`
and either `actual_top2` or `recorded_routes`. Set `cache_root` when caches are
not located relative to the metrics file. Optional `public_metrics` and
`public_cache_root` add public-model reference panels; `public_metrics: null`
renders only the controlled comparison. The script renders saved coordinates
and metrics rather than recomputing them. Outputs include PNG/PDF figures and
an expert-color mapping CSV. Manuscripts, original result ledgers and projection
caches remain external inputs.

## Repository layout

```text
GGLR/
├── README.md
├── LICENSE
├── .gitignore
├── scripts/
│   ├── train.sh
│   └── plotting/
└── flame/
    ├── pyproject.toml
    ├── configs/              # data, training, model, validation and analysis settings
    ├── scripts/              # data writers, launchers, postprocessing and analysis
    ├── custom_models/        # model and configuration classes
    ├── custom_components/    # routers, dispatch and optimizers
    ├── flame/                # training loops, data loading and evaluation
    └── 3rdparty/flash-linear-attention/
```

The root training script provides the project entry point. The `flame/` tree
contains the reused training backend, model and router implementations,
configurations, evaluation and analysis tools, and bundled Flash Linear Attention.

## Source code map

The repository includes the implementations behind the launchers:

| Component | Implementation |
| --- | --- |
| Raw data download and file selection | [`download_anonymous_moe_d004_raw_continuation_runtime.py`](flame/scripts/download_anonymous_moe_d004_raw_continuation_runtime.py) |
| Dataset partitioning, row shuffle and Parquet/manifest writing | [Parallel producer](flame/scripts/anonymous_moe_d004_group_row_shuffle_parallel_runtime.py), [serial producer and shared definitions](flame/scripts/d003_group_row_shuffle_runtime.py) |
| Data reading, tokenization and sequence packing | [`data.py`](flame/flame/data.py); [evaluation document provenance](flame/flame/formal_v3_checkpoint_metric_data.py) |
| GGLR training loop | [GGLR trainer](flame/flame/train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py); [1.7B ablation training loop](flame/flame/train_charlie_moe_gglr_scaling_ablation_v1_k8s.py) |
| Baseline training loop | [`train_formal_v3.py`](flame/flame/train_formal_v3.py); [auxiliary-loss registration](flame/flame/train_formal_v3_aux_loss_paper_aligned.py) |
| Model structure and routing | [Model/configuration classes](flame/custom_models/moe_transformer/); [GGLR model](flame/custom_models/moe_transformer/modeling_moe_transformer_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py); [GGLR routing and centroid updates](flame/custom_components/anonymous_moe_direct_debug_centered_query_radius_select_formal_moe_load_balance_runtime.py) |
| Optimizer implementation | [`optimizer.py`](flame/custom_components/optimizer.py) |
| Checkpoint evaluation | [Configuration-driven validation entry](flame/flame/train_charlie_moe_pure_validation_runtime.py), [checkpoint loading and evaluation](flame/flame/train_anonymous_moe_open_source_resume_validation_v1_checkpoint_metrics.py) |
| Validation metric and geometry computation | [`formal_v3_checkpoint_metrics.py`](flame/flame/formal_v3_checkpoint_metrics.py), [`formal_v3_geometric_atlas.py`](flame/flame/formal_v3_geometric_atlas.py) |
| Numerical analysis | [`flame/scripts/analysis/`](flame/scripts/analysis/) |
| Figure rendering | [`scripts/plotting/`](scripts/plotting/) |

Training constructs the configured model and updates its parameters. Validation
loads an external checkpoint and writes metrics and geometry artifacts. Analysis
and plotting consume those artifacts separately; they do not retrain the model.

## Verification scope

| Area | Checked behavior |
| --- | --- |
| Training entry | All 16 configurations were checked through the real shell entry, including renamed run YAMLs and model JSONs. Renaming preserves the selected trainer and scientific settings. The final Torch invocation was isolated; no new GPU training is claimed. |
| Installed distribution | A wheel was built and installed outside the source tree. Eleven helper/evaluation modules imported, all 16 training configurations and 12 validation suites loaded, and their model, launcher and trainer resources were present. Configuration switching and atomic JSON output were checked. The 141 wheel members exclude private/local configuration files. |
| WikiText configuration | The installed preparation/evaluation examples and operation dispatch were checked from the repository root and outside the source tree. Actual token generation and checkpoint scoring were not run without their tokenizer, cache and checkpoint inputs. |
| Dataset preparation | Both real preparation entry points wrote and read back 4,096 generated text rows. Their 63 training shards, one validation shard, ordered manifests and complete row values matched. This checks preprocessing behavior, not full Nemotron data reproduction. |
| Validation paths | Six launchers resolve and load the packaged job TOML. Checkpoint forward evaluation was not rerun during this repository cleanup. |
| Validation failures | The four shared training entry points propagate a requested post-training validation error. The original validation-disabled path remains a no-op; errors are not converted into a successful training-and-validation result. |
| Plotting | The result and t-SNE renderers produced PNG/PDF figures from retained inputs; rendered outputs were visually inspected, including the controlled-only t-SNE configuration. The updated raw-geometry-to-projection producer chain was not executed without its original raw geometry inputs. |
| Raw download | The real Nemotron download attempt was denied by dataset access controls. Successful full-data download is not established by these checks. |

The isolated installation checks do not validate CUDA compilation or the full
training stack. Full GPU training and checkpoint evaluation require matching
FLA, TorchTitan, SonicMoE and FlashAttention builds, the configured external
inputs and the original experiment protocol. Existing completed research runs
were not repeated for this release cleanup.

## External assets

Datasets, tokenizer files, checkpoints, generated outputs, credentials,
manuscripts and internal logs are external or local assets and are not part of
the release. Supply input and output paths through persistent configurations.
Online W&B logging uses the operator's authentication; smoke and validation
runs use offline logging where selected by their configurations.

## License and acknowledgments

See [LICENSE](LICENSE) for the MIT license and retained upstream copyright
notices. This project builds on [Flame](https://github.com/fla-org/flame),
[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) and
[SonicMoE](https://github.com/Dao-AILab/sonic-moe).
