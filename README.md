<h1 align="center">GGLR: Geometry-Guided Learnable Router</h1>

<p align="center">
  <a href="paper/iclr2027/figures/gglr_method.png"><img src="paper/iclr2027/figures/gglr_method.png" width="760" alt="Schematic of GGLR expert selection and router updates"></a>
</p>

GGLR is a learned router for mixture-of-experts language models. The eight-method comparison uses a 1.79B model with 16 MoE layers, 32 experts per layer, and two selected experts per token.

- Total parameters: 1,785,496,576
- Parameters excluding shared embedding: 1,653,113,856

Compact plots and summary tables use bundled measured data and cached coordinates on CPU. Training requires the prepared Nemotron-CC-v2 dataset and a matching tokenizer. Frozen checkpoint scoring also requires matching external model weights.

* Inspect the controlled validation loss and expert-load balance summary in [Recorded endpoint results](#recorded-endpoint-results).
* Browse the paper figures and their inputs in the [reproduction map](paper/iclr2027/README.md).
* Reproduce CPU figures and tables from bundled inputs in [Redraw figures](#redraw-figures).
* Prepare external data and run model workflows in [Prepare Nemotron-CC-v2 data](#prepare-nemotron-cc-v2-data), [Train GGLR](#train-gglr), and [Frozen Nemotron validation](#frozen-nemotron-validation).
* Recompute routing geometry from matching model inputs and saved captures in [Geometry recomputation](#geometry-recomputation).

## How GGLR works

GGLR uses the geometry of the tokens assigned to each expert to guide selection and update the learned router weights.

- To **select two experts**, the router centers each token's hidden state at the mean expert centroid and scales it by the experts' shared root-mean-square radius.
- The router computes **output weights** for the selected experts using the unit raw input direction.
- For each nonempty expert, a **moving average** estimates its centroid from raw inputs assigned across ranks and accumulated batches.
- Each **router update** combines the task optimizer's displacement with a displacement toward the centered centroid directions.

When the direct router update executes on a processed interval from pre-update router state $\mathbf W_{\mathrm{pre}}$ and interval-start target $\mathbf T^{\mathrm{pre}}$, let $\mathbf W^{\mathrm{opt}}$ denote the router state after the task optimizer update on that interval, and let $\mathbf T^{\mathrm{post}}$ denote the target-direction matrix formed from the updated EMA means after that interval. GGLR combines the optimizer displacement with the change in target directions on that executed update,

$$
\mathbf W_{\mathrm{post}}=\mathbf W_{\mathrm{pre}}+(1-\lambda)\bigl(\mathbf W^{\mathrm{opt}}-\mathbf W_{\mathrm{pre}}\bigr)+\lambda\bigl(\mathbf T^{\mathrm{post}}-\mathbf T^{\mathrm{pre}}\bigr),
$$

with $\lambda=0.5$ in our experiments.

### Recorded endpoint results

At step 63,579, all eight seed-42 checkpoints were evaluated on the same held-out Nemotron-CC-v2 sequences with routing state frozen. The evaluation scored 100,638,720 next-token targets.

<a href="paper/iclr2027/figures/quality_global.png"><img src="paper/iclr2027/figures/quality_global.png" alt="Validation loss and global MaxViO across eight routing methods at step 63,579" width="850" /></a>

GGLR recorded the lowest validation loss and lowest global MaxViO among the eight compared methods at this endpoint. Global MaxViO measures how far the busiest expert's token count exceeds the mean expert count, relative to that mean. The reported value averages this statistic equally across the 16 MoE layers.

* GGLR reached 2.2960 validation loss and 0.037 global MaxViO.
* Original Loss-Free Balancing (LFB) reached 2.2974 validation loss and 0.608 global MaxViO.

In the same evaluation, the layer-averaged 95th-percentile MaxViO over 65,536-token windows was 1.051 for LFB with gain normalization and 1.296 for GGLR.

* Generate the supporting local-tail plot `quality_local.png` from bundled measurements in [Redraw figures](#redraw-figures).
* View structural ablation, geometry, and timing figures in [Figure previews](paper/iclr2027/README.md#figure-previews).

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

The [D004 archive](https://huggingface.co/datasets/B4RryG/charlie-moe-nemotroncc-d004) contains ordered training and validation manifests, metadata, and checkpoints. The manifests use historical cluster paths; preserve their order and map the paths when moving the data.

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

The downstream suite evaluates HellaSwag, PIQA, ARC-Easy, ARC-Challenge, and SST-2 using [the downstream paper config](validation/downstream/paper.yaml) and [the fresh aggregation table config](validation/downstream/table_fresh.yaml). Local verification covered job config generation and bundled-score aggregation. GPU inference remains unrun locally.

We evaluate all eight routing methods zero-shot at the step-63,579 training endpoint on HellaSwag, PIQA, ARC-Easy, ARC-Challenge, and SST-2, averaging each checkpoint over three shared evaluation seeds. On the shared training seed (Run A) across all eight methods, GGLR attains the highest accuracy on ARC-Easy (56.187%) and ARC-Challenge (25.939%). Across three matched training seeds (Runs A, B, and C) for the three multi-seed methods, GGLR attains the highest equal-weight mean on four of the five tasks: HellaSwag (35.640%), ARC-Easy (54.924%), ARC-Challenge (26.451%), and SST-2 (51.147%); Original LFB leads on PIQA (69.659%).

Zero-shot downstream accuracy (%) at step 63,579. Each checkpoint's accuracy is averaged over three shared evaluation seeds, distinct from training seeds. Higher is better; bold values mark the highest accuracy in each column within each block.

| Shared training seed (Run A; all eight methods) | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | SST-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auxiliary-loss balancing | 35.471 | 69.587 | 54.209 | 25.853 | 49.083 |
| Original LFB | 35.531 | **70.131** | 55.051 | 24.147 | 49.885 |
| LFB + gain normalization | **35.780** | 69.097 | 54.040 | 25.427 | 49.083 |
| Online K-means | 35.023 | 69.532 | 53.872 | 24.744 | **51.032** |
| Global-batch LBL | 35.332 | 69.206 | 53.030 | 24.659 | 49.083 |
| Original LFB + SimBal | 35.053 | 68.988 | 53.830 | 25.427 | 49.083 |
| AC, previous-layer MAD | 26.648 | 53.047 | 29.251 | 20.478 | 48.968 |
| GGLR | 35.720 | 69.967 | **56.187** | **25.939** | 50.459 |

| Three matched training seeds (Runs A, B, and C equal-weight mean) | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | SST-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original LFB | 35.325 | **69.659** | 54.251 | 24.602 | 50.344 |
| LFB + gain normalization | 35.405 | 69.314 | 54.195 | 25.256 | 49.350 |
| GGLR | **35.640** | 69.097 | **54.924** | **26.451** | **51.147** |

Generate the 81 job configuration files under `outputs/downstream/configs/`.

```bash
python validation/downstream/run.py validation/downstream/paper.yaml
```

Install `lm-eval[hf]==0.4.13`, fill in the matching checkpoint and tokenizer paths in the generated job file, and run one example job. This job covers four tasks and writes `gglr-train42-eval42-main-results.json` under `outputs/downstream/`. The suite groups SST-2 separately.

```bash
python -m pip install 'lm-eval[hf]==0.4.13'
python validation/downstream/run.py outputs/downstream/configs/gglr-train42-eval42-main.yaml
```

Aggregate the completed `outputs/downstream/` directory using the evaluation and training seed requirements in the table config. A complete fresh table requires results from all required generated jobs, and incomplete cells appear until those jobs finish. Bundled downstream observations can be aggregated immediately through [Redraw figures](#redraw-figures).

```bash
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
