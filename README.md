# Anonymous MoE paper reproduction package

This package accompanies the paper on the Geometry-Guided Learnable Router
(GGLR) for mixture-of-experts models. It contains training and evaluation code,
configuration templates, and compact data for selected figures. The commands
below identify the external inputs each experiment needs and which reported
results the included inputs can redraw.

The anonymous package consists of the Git-tracked tree. Use that tree for the
t-SNE caches and other package files. Exclude local checkout overlays, including
untracked t-SNE directory links, when collecting the package.

![GGLR method overview](paper/iclr2027/figures/gglr_method.png)

## Method identity

The revised paper compares eight methods. The formal YAMLs under
`flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/` select the method
and training settings.

| Paper method | Method key | Clean run family |
| --- | --- | --- |
| Geometry-Guided Learnable Router | `direct-centered-query-radius-select-formal` | `gglr` |
| Auxiliary-loss balancing | `aux-loss-paper-aligned` | `aux-loss-paper-aligned` |
| Loss-Free Balancing / Sign Original | `sign-bias-original` | `sign-bias-original` |
| LFB + gain normalization | `sign-bias-sigmoid-normalized` | `sign-bias-sigmoid-normalized` |
| Online K-means | `online-kmeans-paper` | `online-kmeans-paper` |
| Global-batch LBL | See `06_global_batch_lbl_formal.yaml` | |
| Original LFB + SimBal | See [`07_original_lfb_simbal_formal.yaml`](flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/07_original_lfb_simbal_formal.yaml) | `original-lfb-simbal` |
| AC with previous-layer MAD | See `08_adaptive_clustering_formal.yaml` | |

The historical eight-H100 training used the `formal-v3` model family with 16
MoE layers, 32 experts, top-2 routing, BF16 and SonicMoE. Each device processed
24 sequences per microbatch with two gradient accumulation steps, for 384
sequences per optimizer step. It used a 4,096-token context, 63,579 optimizer
steps, Muon and AdamW, and a peak learning rate of 0.000713. The separate
one-device smoke configuration uses batch 24, accumulation 16, five optimizer
steps and offline W&B.

The revision repeats GGLR, Original LFB and LFB with gain normalization at
seeds 43 and 44. The ablation study tests six changes to GGLR.

- Keep half the optimizer displacement and remove the geometric displacement.
- Remove population centering and radius scaling from selection while retaining
  the moving-average centroid update and geometric update.
- Set the mixing weight to 0.25 or 0.75. The default is 0.5.
- Set the exponential moving-average retention to 0 or 0.5. The default is 0.99.

The ablation recipe filenames are
`gglr_{no_geometry,no_centroid,lambda025,lambda075,ema000,ema050}_formal.yaml`
under `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/`. Each
selects its matching model configuration and the seed-42 formal budget.
The no-geometry recipe has launch and checkpoint-save evidence. The exact
source revision loaded by that historical run remains unrecorded.

## Relative package layout

* `flame/` contains the reused model, router, trainer, data loader, optimizer,
  checkpoint reader, validation and third-party FLA source.
* `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/` contains the
  formal comparison, smoke and ablation YAMLs.
* `flame/configs/anonymous_moe_open_source_clean_paths.example.yaml` supplies
  placeholders for the dataset, tokenizer, Python environment and output paths.
* `flame/configs/data_preparation/` holds the download and deterministic
  seed-42 grouping and shuffle settings.
* `flame/configs/anonymous_moe_open_source_d004_h100_validation/` holds the
  D004 checkpoint evaluation YAMLs. They use checkpoint placeholders such as
  `external/checkpoints/<method>/step-63579`.
* `flame/configs/anonymous_moe_open_source_resume_validation_v1_geometric_atlas/metric_suite.yaml`
  is the separate anonymous one-batch geometry-atlas contract used by the
  corresponding validation wrapper; it is offline, relative-path based, and
  does not include a private service identity.
* `paper/iclr2027/figures/` contains the rendered paper figures shown here and
  the result and population plotting scripts.
* `paper/iclr2027/repro_data/` contains de-identified measured values for the
  earlier five-method comparison and coordinates for the two t-SNE figures.
  The compact figure data and metadata total 944,900 bytes, excluding the
  manifest and preview images.

## Install and prepare data

Run from the package root. Create a Python 3.12 environment and install the
dependencies for data preparation and plot redraws. Replace `VENV_DIR` with
the path to your environment.

```bash
python3.12 -m venv VENV_DIR
source VENV_DIR/bin/activate
python -m pip install -r requirements.txt
```

For training and checkpoint-based evaluation, install the GPU dependencies in
the same environment. The FlashAttention wheel below requires Linux x86-64,
Python 3.12, PyTorch 2.7 and the C++11 ABI. The CuTe DSL runtime 4.4.0 requires
a CUDA 12.9-capable driver.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1'
python -m pip install 'torchdata==0.11.0' 'transformers==4.57.6' 'wandb==0.28.0' \
  'cuda-python==12.9.5' 'sonic-moe==0.1.1' \
  'torchtitan @ git+https://github.com/pytorch/torchtitan.git@0b44d4c' \
  -e ./flame/3rdparty/flash-linear-attention
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

The base dependency imports and Python 3.12 package resolution were checked
locally. GPU installation and training were unrun. The exact historical
SonicMoE source revision was unrecorded.

Request access to the gated dataset on Hugging Face and make your own
`HF_TOKEN` available to the download process. Review the input, output and
shuffle settings in the committed configs, then run download and shuffle in
that order. [Nemotron-CC-v2 dataset card](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2)

```bash
python flame/scripts/download_anonymous_moe_d004_raw_continuation_runtime.py \
  flame/configs/data_preparation/download_nemotron.json
python flame/scripts/anonymous_moe_d004_group_row_shuffle_parallel_runtime.py \
  flame/configs/data_preparation/shuffle_nemotron.json
```

The seed-42 shuffle selects group 29 for validation and writes
`data/nemotron-shuffled`. Keep `training_files.txt` and `validation_files.txt`
at that root. They list the ordered shard paths relative to it. The training
paths template points to `external/d004/nemotron_cc_v2_group_shuffle_seed42_64groups`.
For data prepared by the commands above, replace that placeholder in your
copied `PATHS_PRIVATE.yaml` with the following settings and set `tokenizer.path`
to the matching DeepSeek-V3-0324 tokenizer. Relative paths resolve from
`remote_project_root`.

```yaml
remote_project_root: .
dataset:
  root: data/nemotron-shuffled
  split: train
```

The downloader reads Hugging Face `main`, a mutable revision. Exact replay
requires the original source shards from a verified source manifest or a
pinned revision, and the original ordered training and validation manifests.
Local checks verified config parsing and imports. Download, shuffle and packed
data loading were unrun.

## Local configuration checks and run entry

Create your paths YAML outside the package. Fill in the dataset, tokenizer,
Python environment and output paths, then check both persistent configs from
the package root. Replace `PRIVATE_CONFIG_DIR` with your own directory.

```bash
cp flame/configs/anonymous_moe_open_source_clean_paths.example.yaml \
   PRIVATE_CONFIG_DIR/PATHS_PRIVATE.yaml
python flame/scripts/path_yaml_exports.py check \
  PRIVATE_CONFIG_DIR/PATHS_PRIVATE.yaml
python flame/scripts/formal_v3_run_yaml.py check \
  flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_smoke.yaml
```

Provide credentials through your environment or service login. Run the smoke
recipe with one GPU. It exercises five optimizer steps and uses offline W&B.

```bash
training/anonymous_moe_open_source_clean_train.sh \
  --paths-config PRIVATE_CONFIG_DIR/PATHS_PRIVATE.yaml \
  --run-config flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_smoke.yaml
```

Allocate eight GPUs through your scheduler for this GGLR formal recipe. Copy
your filled `PATHS_PRIVATE.yaml` to `PRIVATE_CONFIG_DIR/PATHS_FORMAL_PRIVATE.yaml`.
In the formal copy, set `environment.cuda_visible_devices` to the comma-separated
list of your eight assigned devices, or remove that key if your scheduler already
sets `CUDA_VISIBLE_DEVICES` for all eight. The template's `0` overrides the
scheduler's device list and exposes only one GPU.

```bash
training/anonymous_moe_open_source_clean_train.sh \
  --paths-config PRIVATE_CONFIG_DIR/PATHS_FORMAL_PRIVATE.yaml \
  --run-config flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_formal.yaml
```

The public W&B wrapper reports four training metrics: `loss/lm_loss`,
`maxvio_micro_batch_mean`, `maxvio_optimizer_batch_merged` and
`maxvio_train_history_cumulative`.

## Validation, WikiText and figures

Validation is read-only and consumes a user's external checkpoint, data
manifests and tokenizer. The method-specific YAMLs under
`flame/configs/anonymous_moe_open_source_d004_h100_validation/` select the
method, checkpoint placeholder, 8-GPU layout, 4,096-token sequence length,
100M-target validation budget and offline W&B output. The launchers pass the
selected YAML to the shared validation loader.

```bash
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_aux_loss_paper_aligned.sh
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_sign_bias_original.sh
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_sign_bias_sigmoid_normalized.sh
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_online_kmeans_paper.sh
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_centered_query_radius_runtime.sh
```

The launchers read the external paths and checkpoint locations from their
configuration files. To set your own paths, copy the matching validation YAML,
edit its inputs and pass it as the sole argument. For example, use the GGLR
launcher with your copy of its YAML.

```bash
bash flame/scripts/validate_anonymous_moe_open_source_d004_h100_centered_query_radius_runtime.sh VALIDATION.yaml
```

The same launcher accepts the Global-batch LBL, AC and SimBal frozen-evaluation
YAMLs. Select `metric_suite_global_batch_lbl.yaml`,
`metric_suite_adaptive_clustering.yaml` or `metric_suite_original_lfb_simbal.yaml`
from `flame/configs/anonymous_moe_open_source_d004_h100_validation/`. The loader
parsed all eight seed-42 configurations locally.

The paper's frozen held-out endpoint evaluation uses eight ranks, 48 sequences
per rank, and 64 batches for 100,638,720 shifted targets.

All 14 persisted configurations parsed. The validation source captures the
expert outputs needed by the frozen Nemotron endpoint's artifact schema.
Verification of that implementation was static. The eight-rank evaluation
with the paper checkpoint and data was unrun.

### WikiText-2 perplexity

Use a separate environment with `transformers==5.12.1` for WikiText-2. Set the
matching tokenizer and data paths in `prepare.yaml` and the checkpoint path in
the evaluation YAML. The example scores the seed-42 GGLR checkpoint. The
directory also includes GGLR, Original LFB and normalized LFB YAMLs for seeds
42–44.

```bash
(
  cd flame
  python -m flame.anonymous_moe_wikitext_ppl_config_runtime configs/wikitext/prepare.yaml
  python -m flame.anonymous_moe_wikitext_ppl_config_runtime configs/wikitext/gglr_seed42.yaml
)
```

The paper preparation YAML disables added special tokens. With Transformers
5.12.1, local CPU preparation produced 318,524 token IDs from 4,358 raw test
rows, matching the archived target and window counts.
Evaluation would score 318,523 shifted targets across 155 windows of 4,096
tokens with stride 2,048 and frozen routing state. The generic training pin
Transformers 4.57.6 selected a different tokenizer backend and produced
288,923 targets. Checkpoint perplexity evaluation was unrun.

### Zero-shot downstream evaluation

The paper reports raw accuracy for HellaSwag, PIQA, ARC-Easy, ARC-Challenge and
SST-2. It averages evaluation seeds 42–44 for each checkpoint, then averages
training seeds 42–44 for GGLR and the two LFB variants. The other methods use
training seed 42.

The first run command writes 81 job YAMLs under `outputs/downstream/configs/`.
Set the checkpoint and tokenizer paths before running a generated job. The
second run command selects the main task group for GGLR at training and
evaluation seed 42.

```bash
python -m pip install 'lm-eval[hf]==0.4.13'
python validation/downstream/run.py validation/downstream/paper.yaml
python validation/downstream/run.py outputs/downstream/configs/gglr-train42-eval42-main.yaml
```

The plan ran locally and matched all 210 expected method, training-seed,
evaluation-seed and task combinations. Checkpoint inference was unrun. The
archived GPU runs used PyTorch `2.7.0a0+79aa17489c.nv25.04`, CUDA 12.9,
SonicMoE `0.1.2.post1`, Quack 0.4.1, Transformers 5.12.1 and NumPy 1.26.4.
The historical GGLR job allocated over 100 GB of GPU memory.

### Recompute public-model geometry

The capture configs select the paper's DeepSeek-V4-Flash and MiniMax-M2.7
models and their native tokenizers. Set the input and output paths in the
persistent configs, capture each model, then run the geometry analysis.

```bash
python validation/geometry/capture_public.py validation/geometry/deepseek-v4-flash.json
python validation/geometry/capture_public.py validation/geometry/minimax-m2.7.json
python validation/geometry/analyze.py validation/geometry/analysis.json
```

The public-model capture was unrun locally. It requires the matching weights,
tokenizers, validation data and GPU resources. The analyzer ran on a separate
archived gain-normalized LFB capture and returned different measurements from
the paper. The available public-model archive lacks the per-layer inputs for
the full analysis.

### Redraw measured figures and summarize results

The plotting commands use the bundled compact `repro_data/` files. The first
command wrote eight revised and retained result plots to `outputs/figures/`.
The second rendered seven t-SNE panels in `paper/iclr2027/outputs/tsne/`.
Both ran locally using the supplied values. The [paper README](paper/iclr2027/README.md)
also documents the separate `--ledger` command for three earlier figures.

```bash
python3 paper/iclr2027/figures/plot_results.py
python3 paper/iclr2027/figures/plot_population_tsne_latest_completed.py
```

The downstream aggregator reproduced all 40 published accuracy cells from
the bundled `recorded_accuracy.csv`. The efficiency summary recovered the
published throughput and step times from the supplied timing logs.

```bash
python validation/downstream/aggregate.py validation/downstream/table.yaml
python training/efficiency/summarize.py
```

After running the full downstream inference plan, aggregate the fresh
`*-results.json` files written directly under `outputs/downstream/` with the
separate config below. Fresh checkpoint inference and table generation were
unrun locally.

```bash
python validation/downstream/aggregate.py validation/downstream/table_fresh.yaml
```

## Result-to-command map

| Paper result | Producer and required input | Public command status |
|---|---|---|
| Eight-method benchmark and seed repeats | Formal training with the matching data and tokenizer for each method and seed | All eight seed-42 formal recipes and both LFB variants at seed 43 are included. Four repeat-seed recipes remain unavailable. Local formal training was unrun. |
| Held-out endpoint loss and perplexity, load, geometry, and source association | Matching validation launcher and metric YAML, prepared data, tokenizer and step-63,579 checkpoint | All eight seed-42 and six repeat-seed YAMLs parsed in the validation loader. Checkpoint-dependent evaluation was unrun. |
| WikiText-2 perplexity | The WikiText YAMLs and module command above, with matching tokenizer, token cache and checkpoint | CPU preparation matched the archived target and window counts. Perplexity evaluation was unrun. |
| Downstream HellaSwag, PIQA, ARC-Easy, ARC-Challenge and SST-2 | `run.py` with the persisted plan or an individual GPU job, and `aggregate.py` with the measured scores | Job generation and table aggregation ran. Checkpoint inference was unrun. |
| Six GGLR ablations | Formal recipes listed above with the matching tokenizer and prepared training data. Endpoint evaluation also needs each matching checkpoint. | Training YAMLs are included. Local training and checkpoint evaluation were unrun. |
| 100-step GGLR versus Original LFB efficiency comparison | `training/efficiency/summarize.py` with measured step logs. Exact training replay requires four B200 GPUs and the timed diagnostics used in the historical runs. | The log summary recovered the paper values. Training replay was unrun. |
| Earlier five-method quality/load and geometry figures | `plot_results.py` and the package ledger | The command redrew the measured values locally. |
| Controlled and public-model population geometry, t-SNE and normalized mutual information (NMI) | Compact metrics and t-SNE coordinates for redraws. Matching weights, layer captures, data and analysis settings for recomputing the measurements. | t-SNE redraw ran. Recomputing the measurements on the paper inputs remains unverified. |

Pass `07_original_lfb_simbal_formal.yaml` from the formal training directory to
the shared Bash launcher. The recipe selects `flame.train_simbal` with the
existing SimBal model JSON, the original router QR initialization and the router
orthogonality loss. Configuration parsing, model and trainer selection, Bash
syntax, Python compilation and scheduler resolution passed local checks. An
eight-H100 formal run and a paired numerical comparison with the historical
trainer were unrun. The archived run force-saved the checkpoint at decay step
57,221 and excluded it from long-term retention. The public formal policy
retains that checkpoint.

Use `05_original_formal_seed43.yaml` and `02_normalized_formal_seed43.yaml` in
the formal training directory for the Original LFB and normalized LFB repeats
under the current checkpoint policy. Both archived seed-43 runs saved a
checkpoint at decay step 57,221. The Original LFB checkpoint was later removed
from the training filesystem. The archived GGLR seeds 43–44,
Original LFB seed 44 and normalized LFB seed 44 recipes omitted that forced
save. Replaying that legacy checkpoint behavior requires explicit authorization.

For the six frozen repeats, use the shared validation launcher with
`metric_suite_{gglr,original,normalized}_seed{43,44}.yaml` in the validation
configuration directory.

Local inspection confirmed the exact GGLR WikiText checkpoint metadata and
shards. The historical NVIDIA runtime was unavailable. The published SonicMoE
0.1.1 and Quack 0.2.5 kernel sources target device capability major versions
9 and 10. The local RTX 5090 reported capability 12.0, and checkpoint
perplexity remained unrun.

The compact-data manifest is `paper/iclr2027/repro_data/manifest.json`.
The CSV preserves earlier five-method values. The JSON also includes revised
figure inputs and is the default input to `plot_results.py`. The compact
t-SNE coordinates support figure redraws without checkpoints or training data.

## Selected paper results

In the paper's eight-method comparison, GGLR recorded validation loss of
2.2960 and global MaxViO, the reported measure of load imbalance, of 0.037.
Original LFB recorded 2.2974 and 0.608 on the same metrics. Select either
figure to view it at full resolution.

[![Quality and global expert load across the paper methods](paper/iclr2027/figures/quality_global.png)](paper/iclr2027/figures/quality_global.png)

[![Measured results of the structural GGLR ablations](paper/iclr2027/figures/ablation.png)](paper/iclr2027/figures/ablation.png)

The efficiency comparison used steps 51–100 of 100-step runs on four B200 GPUs
at seed 43, with 24 sequences per GPU per microbatch, four accumulation steps,
and checkpointing and profiling disabled.

| Method | Tokens/s per GPU | Seconds per step |
| --- | ---: | ---: |
| GGLR | 156,265.08 | 2.530 |
| Original LFB | 161,974.84 | 2.443 |

[Geometry results](paper/iclr2027/figures/geometry.png) ·
[Efficiency figure](paper/iclr2027/figures/efficiency.png)

## Environment and observed runtime boundary

The validation contracts record Python 3.12, PyTorch 2.7 and CUDA 12. The
vendored Flash Linear Attention code declares Python 3.10 or later, PyTorch 2.5
or later, Triton 3.0 or later and Transformers 4.45.0 or later. Install the GPU
builds of PyTorch and the kernel dependencies for your device and CUDA runtime.
The model configuration selects SonicMoE, Quack and Triton integrations.

A historical eight-H100 formal observation reached optimizer step 30, used
about 54.89 GiB per GPU, and projected 2 days, 9 hours and 45 minutes at that
step. The process was stopped after the observation. The local check host has
one 32 GB RTX 5090. The eight-H100 formal recipe and four-B200 efficiency
recipe were unrun on that host. The one-GPU smoke run also remained unrun
because it requires the ordered data manifests, matching tokenizer, configured
GPU Python environment and kernel dependencies. The checked Python lacked
SonicMoE, Quack, torchdata and torchao.

## External inputs and evidence boundary

The package intentionally does not include D004 Parquet data, tokenizer files,
the step-63,579 checkpoints, CUDA/Python environments, FLA build products,
SonicMoE/Quack/Triton caches, W&B runs or raw validation artifacts. The paper
ledger `paper/iclr2027/anonymous_moe_paper_results.md` records the measured
results and states that its comparison-validation field remains
`PENDING_ALL_PERSISTED_MANIFESTS`; this clean package does not upgrade that
status. This task adds no checkpoint save, retention or cleanup mechanism.
