# Anonymous MoE Paper Experiment Results Ledger

Maintenance date: 2026-09-22 PDT
Purpose: canonical source for the current paper numbers and measurement conventions. The only in-house method is centered-query-radius-select-formal, presented as GGLR; comparison baselines and public-model structural references are recorded separately. The complete Nemotron and independent WikiText-2 endpoint evaluations for step 63,579 are complete. Original historical reports and Git history remain traceable.

Path convention: all package-internal paths in this ledger are relative to the clean package root; external data, results, paper sources and historical documents use `<external-data-root>/` or prose placeholders. Paper sources are not submitted with this package; this file is the package-local results-ledger copy.

## 0. 2026-09-22 Current canonical status

This section mirrors the package-local experiment identity, checkpoints, code entry points and evidence boundary. Synchronize it mechanically after updating the external maintenance source; historical reports, old paths and old algorithm files must not overwrite the current values here.

| Field | Current canonical value |
|---|---|
| Current paper | External paper source (not submitted with this package) |
| Current in-house method | `direct-centered-query-radius-select-formal`; paper display name: GGLR |
| Current training identity | `anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42` |
| Current complete checkpoint | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42/step-63579` |
| Current checkpoint step | `63,579` |
| Current validation directory | `<external-data-root>/anonymous-moe-open-source-d004-formal-v1/validation/anonymous-moe-open-source-d004-h100-validation--direct-centered-query-radius-select-formal--gglr-1p7b-step63579--checkpoint-metrics-validation--attempt-02` |
| Current local raw results | `external/paper_artifacts/anonymous-moe-terminal-validation-20260921/data/gglr/` |
| Paper maintenance project | External maintenance source; not provided in the public package |

### 0.0.1 Current endpoint checkpoint paths for the five methods

Each row below comes from the `checkpoint.path` in the current five checkpoint-metrics validation manifests. These are the weights used for the current step-63,579 endpoint evaluation, not an old intermediate run. The original manifests use different external mount prefixes; this public copy consistently uses the `<external-data-root>/` placeholder and does not mix path identities.

| Method | Canonical `checkpoint.path` in the manifest |
|---|---|
| Auxiliary-loss baseline | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-aux-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-aux-1p7b-reproduction-formal-seed42/step-63579` |
| Sign Original | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-raw-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-raw-1p7b-reproduction-formal-seed42/step-63579` |
| Sign Normalized | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-norm-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-norm-1p7b-reproduction-formal-seed42/step-63579` |
| Online K-means | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-kmeans-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-kmeans-1p7b-reproduction-formal-seed42/step-63579` |
| GGLR | `<external-data-root>/exp/anonymous-moe-open-source-d004-formal-v1/anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42/anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42/step-63579` |

### 0.0.2 Current GGLR concept figure

The current GGLR concept figure is a paper asset outside the public package. The paper's `fig:gglr_overview` is a cross-column conceptual illustration, not a two-dimensional projection of training hidden states or a measured loss surface. The asset is not submitted here; the public package keeps only this results ledger and the plotting entry point.

### 0.1 Current implementation contract

- The current source entry point uses `hybrid_v3_routing`, `accumulate_hybrid_v3_assignments_`, `next_hybrid_v3_centroids`, `centroids_to_router_targets` and `apply_hybrid_v3_router_update` in `flame/custom_components/anonymous_moe_direct_debug_centered_query_radius_select_formal_moe_load_balance_runtime.py`; the old generic `i008_formal_v3_moe_load_balance.py` is not the production entry for the current best checkpoint.
- The selection score subtracts the equally weighted expert mean from the raw hidden state and divides by a shared RMS radius; sigmoid scores plus selection bias choose Top-2 experts. Gain uses the unit raw hidden-state direction and selected-sum normalization over the actually selected experts.
- After raw hidden sums/counts from all accumulation microbatches and ranks are merged, each optimizer interval applies momentum-0.99 EMA to nonempty experts; empty experts remain unchanged. Expert computation and centroid statistics continue to use raw hidden states.
- The successful optimizer-step order is: finish EMA, run the task optimizer, update bias by the sign of globally normalized load, then write back the direct router update along the centered centroid direction; task and geometric displacements each use coefficient 0.5. The bias update affects the next interval's selection.
- The first real batch bootstraps centroids and router rows, then restores the RNG state and replays that batch; there is no 100-step geometric warmup. If the optimizer fails, the completed EMA is retained and that step's bias/direct writeback is skipped.
- The sole configuration entry for the current model and run parameters is `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_formal.yaml` together with `flame/configs/moe_transformer/moe_transformer_1.7B_formal_v3_direct_sigmoid_normalized_lambda050_sonicmoe_h200_runtime.json`; training order is maintained by `flame/flame/train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py`.

### 0.2 Review correction and historical boundary

On 2026-09-22, a review conclusion was corrected: the earlier review that called the paper algorithm “not equivalent” had read the old generic `i008_formal_v3_moe_load_balance.py` and its old model files, not the dedicated centered-query-radius path used by the current `direct-centered-query-radius-select-formal` run. That “not equivalent” conclusion therefore does not apply to the current best checkpoint. The core update is equivalent to the successful optimizer step, while the earlier description omitted centering, radius scaling, raw EMA, bias timing, success/failure branches and bootstrap; the current paper and appendix algorithm now include those states and ordering.

### 0.3 Synchronization rules and completed synchronization

The complete sources for the paper text, compiled PDF, figure assets and maintenance ledger are outside the public package; this file is a read-only package-local results copy. Existing synchronization records are historical provenance, not runnable package inputs. Source mapping confirms that the training entry point performs one cross-rank EMA update per optimizer interval after the accumulation loop; the centered target row must be nonzero, and normalization adds no epsilon. Any new checkpoint, metric, code entry point, paper number or figure asset must first be recorded in its external maintenance source and then synchronized here; external identities and absolute paths must not be copied into the public package.

The paper line references below refer to the pre-edit version titled `Record current and historical paper experiment results`; after later edits, these historical source locations must not be interpreted as current line numbers.

## 1. Conclusion summary

1. The main comparison set is Auxiliary-loss baseline, Sign Original, Sign Normalized, Online K-means and current GGLR. Internal C labels are provenance only, not paper method names.
2. The new method subtracts the equally weighted per-layer expert mean from the raw hidden state and divides by the RMS radius of the centroid residual; gain uses the unit raw hidden-state direction and the same learnable router matrix. Expert computation and centroid statistics continue to use raw hidden states.
3. At each optimizer step, raw sums/counts from all accumulation microbatches and ranks are merged once, then nonempty experts receive one momentum-0.99 EMA update. The target is the unit direction after subtracting the equally weighted expert mean from each centroid. The first real batch is bootstrapped and replayed; geometric displacement coefficient is 0.5, with no 100-step geometric warmup.
4. Under the same endpoint protocol, GGLR is better than the four standard baselines on Loss, PPL, global MARD, global MaxVio and worst-layer global load. Relative to Sign Normalized, global MaxVio decreases by 23.1401%, MARD by 9.5318%, and worst-layer global MaxVio by 74.3847%. Both 65K-window p95 load values remain higher than Sign Normalized, so the result is not claimed optimal at every scale.
5. Input-mean directional separation is 0.0505681619, higher than all four baselines; router-row cosine is 0.0238340412, lower than three learned-router baselines. Explained fraction is 9.2976%, higher than three learned-router baselines and lower than Online K-means. Geometric evidence focuses on input populations and router parameters; DeepSeek/MiniMax retain the same two model-local reference types.
6. The current Auxiliary-loss baseline has source definitions (Switch term 0.01 and router z-loss 0.001); OSRI/OSI has no definitional evidence, so the paper does not invent that abbreviation.
7. Under the same complete WikiText-2 test and scoring protocol, current GGLR PPL is 11.089194565436522, below the four baselines. Section 11 records the independent raw JSON, restore state, freeze checks and all scoring fields; it is not mixed with Nemotron PPL.

### Source and historical-run evidence for the current method

- Current endpoint checkpoint identity is `anonymous-moe-gglr-scaling-ablation-v1-gglr-1p7b-reproduction-formal-seed42`, with its path in Section 4.2. The old run identity `anonymous-moe-open-source-d004-formal-v1-direct-sigmoid-normalized-lambda050-debug-centered-query-radius-select-formal` and September 14–15 intermediate observations remain historical provenance only, not endpoint-table sources; W&B service accounts, project names and service-assigned run IDs are not written into this public ledger.
- Selection and gain: `flame/custom_components/anonymous_moe_direct_debug_centered_query_radius_select_formal_moe_load_balance_runtime.py:1544-1590`. The shared radius and unit-input lower bound is 1e-8; selected gain is divided by the actual selected sum, with no old 1e-9 denominator floor.
- Raw statistics and EMA: the same file `:1695-1775`; the call is in `flame/flame/train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py:3274-3278`, outside the accumulation loop.
- Initialization, centered target and displacement update: `flame/custom_models/moe_transformer/modeling_moe_transformer_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.py:2385-2427,2624-2643`; first-batch no-grad forward and RNG-restored replay: trainer `:346-363,2923-2966`.
- Configuration and launch: `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_formal.yaml`, `flame/scripts/train_anonymous_moe_direct_debug_centered_query_radius_select_formal_runtime.sh`; shared model JSON: `flame/configs/moe_transformer/moe_transformer_1.7B_formal_v3_direct_sigmoid_normalized_lambda050_sonicmoe_h200_runtime.json`.
- At the 2026-09-14 21:40 PDT query, the current method was still training at step 39,960. For the same 39,010–39,500 window and 50 points on a 10-step grid, training loss means for the new method / Sign Normalized / Sign Original were 2.3860655 / 2.3964022 / 2.3882089; training MaxVio was 0.1154950 / 0.1279124 / 0.5743345; router cosine was 0.0223220 / 0.1260683 / 0.1708243. Exact extraction remains tied to this results entry; training values are not inserted into the endpoint validation table.
- The original diagnostic source for shared directions and scoring motivation is an external historical record. The paper uses only the qualitative motivation that checks observed a dominant shared direction and that unit normalization compresses relative differences; it does not show discarded variants or present same-state routing interventions as new training results. Translation does not change pairwise raw Euclidean distances.

## 2. Method identity mapping

### 2.1 Paper display names

This table is the naming source for the current paper text and figures; result keys and source paths below are provenance only, not paper labels. Plotting scripts read display names from this mapping, and the paper uses the same mapping. When names change, synchronize the text, tables, captions and derived images without changing result keys or experiment values.

| Result key | Paper display name | Naming source and scope |
|---|---|---|
| Auxiliary-loss baseline | Auxiliary-loss balancing | Descriptive baseline name: Switch load-balancing objective plus ST-MoE router z-loss; this experiment uses Top-2 and is not called a full Switch Transformer model |
| Sign Original | Loss-Free Balancing | Formal name from the original paper; LFB is defined at first use in the paper |
| Sign Normalized | LFB + gain normalization | Output-weight normalization variant evaluated here; not a separately named original-paper method and not hidden-state normalization |
| Online K-means | Online K-means | Online K-Means router from the original work, consistently written as Online K-means here |
| GGLR | GGLR | Geometry-Guided Learnable Router, the only in-house method |

Name sources: [Loss-Free Balancing original paper](https://arxiv.org/html/2408.15664v1), [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html), [ST-MoE](https://arxiv.org/abs/2202.08906), and [Online K-Means original paper](https://arxiv.org/html/2605.12476v1). The dataset's formal name is [NVIDIA Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2); D003/D004 are internal processing versions, not dataset names. Original public checkpoint, tokenizer and dataset-configuration identifiers remain in the reproduction appendix.

### 2.2 Internal roles and implementation evidence

| Internal result role | Internal run identity | Actual routing, gain and updates | Evidence |
|---|---|---|---|
| Auxiliary-loss baseline | `aux-loss-paper-aligned` | Learned linear router with Softmax/Top-2; training objective adds Switch term 0.01 and router z-loss 0.001; no loss-free bias | `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/04_aux_loss_paper_aligned_formal.yaml:1-9`; `flame/configs/moe_transformer/formal_v3_aux_loss_paper_aligned/moe_transformer_1.7B_formal_v3_aux_loss_paper_aligned_sonicmoe_h200_runtime.json:26-43,67-69`; `flame/custom_components/moe_load_balance_formal_v3_aux_loss_paper_aligned.py:1519-1556,1611-1665` |
| Sign Original | `sign-bias-original` | Sigmoid score without bias; bias changes Top-2 selection only; selected gain is not selected-sum normalized; bias follows expert-load sign updates | `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/05_sign_bias_original_formal.yaml:1-9`; `flame/custom_components/moe_load_balance_formal_v3.py:929-965,1451-1487` |
| Sign Normalized | `sign-bias-sigmoid-normalized` | Same score, selection-only bias and sign update as Sign Original; unbiased selected gain is divided by the selected sum | `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/02_sign_bias_sigmoid_normalized_formal.yaml:1-9`; `flame/custom_components/moe_load_balance_formal_v3.py:998-1054,1451-1487` |
| Online K-means | `online-kmeans-paper` | No learned router rows; raw hidden states and centroids are unit-normalized for cosine dispatch; actual Top-2 assignments update centroids with momentum 0.99; selected gain uses Softmax normalization | `flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/03_online_kmeans_paper_formal.yaml:1-9`; `flame/custom_models/moe_transformer/geometric_power_router_formal_v3.py:358-378,724-800,1367-1449` |
| GGLR | `direct-sigmoid-normalized-lambda050-debug-centered-query-radius-select-formal` | Centered selection input scaled by a shared radius; gain uses the unit raw input; raw-input EMA 0.99; centered-unit-target and task displacements each use 0.5; first-batch bootstrap/replay | Current method source mapping in Section 1 |

**OSRI/OSI check.** A case-insensitive independent search covered public-package source, configs, Markdown, LaTeX, shell and TOML text plus historical source trees outside the package; exact-term hits were 0. The existing Auxiliary-loss baseline is a completed comparison object, but zero hits neither proves that the user's OSRI refers to it nor proves that another unresolved object does not exist. This mapping remains pending confirmation.

## 3. Main comparison protocol

| Item | Verified definition |
|---|---|
| Model | 1.7B decoder-only Transformer; 16 MoE layers; Hidden width 1024; 32 experts; actual Top-2 per token; expert width 1024 |
| Training data | NemotronCC D004; `<external-data-root>/datasets/nemotron-cc-v2/anonymous-moe-d004-group-shuffle-seed42-full-parallel-v1`; seed 42 |
| Training budget | 63,579 optimizer steps; 8 H100; per-GPU batch 24; gradient accumulation 2; effective global batch 384; BF16; checkpoint interval 500 |
| Optimizer and schedule | Muon/AdamW parameter groups; the two-dimensional router matrix enters Muon. Learning rate 0.000713, weight decay 0.1; Muon momentum 0.95, AdamW betas 0.9/0.95, epsilon 1e-15; learning-rate warmup 1,000 steps, with the final 10% of training steps linearly decayed to 0.1 of the peak. Current GGLR has no geometric warmup; first-batch initialization and learning-rate warmup are distinct operations |
| Evaluation | step 63,579; the same fixed D004 Validation file list; 8 ranks; per-rank batch 48; 64 batches; 100,638,720 shifted targets; sequence length 4,096; frozen forward |
| Global load | For each layer, compute counts from the actual Top-2 assignments on this fixed evaluation sample, then take the arithmetic mean over 16 layers. MARD is the mean absolute deviation of expert load from the uniform-load value; MaxVio is the maximum relative overload, namely maximum expert count minus the mean, divided by the mean, without taking the absolute value of underload; lower is better for both |
| 65K window | For each layer, take the percentile within a 65,536 routed-token window at the 95th percentile, then average over 16 layers; windows are aligned to complete canonical sequences, and an incomplete final window is discarded |
| Geometry | Sample raw input: 8,192 fixed positions of unnormalized Hidden State per layer; full normalized input: take unit directions of router inputs across the entire Validation set first. Both use actual Top-2 aggregation and are not mixed |
| Source association | Token-balanced and document-balanced source-category NMI over the entire Validation set, averaged over 16 layers; document net NMI is the real-label value minus the same-seed shuffled value |
| Evidence boundary | A single training seed and fixed Validation set; no multi-seed variance, confidence intervals, or significance tests |

Evidence for the current evaluation protocol is provided by the five manifests in Section 4.2: `environment.world_size=8`, `environment.per_gpu_batch_size=48`, `comparison_contract.seq_len=4096`, `dataset.actual_shifted_targets=100638720`, and the five `dispatch-global.json` files' `validation_metrics/val/num_batches=64`. Per-GPU batch 24 and 128 batches belong to an older evaluation protocol and are not used for the current results. Training and evaluation batches are recorded separately. Metric definitions reuse `flame/flame/formal_v3_checkpoint_metrics.py`; persistent validation JSON, dispatch, and geometry results are external inputs outside the public package, while the 9/7 old report is retained only as historical provenance.

### 3.1 Actual call order of current GGLR

Section 1 lists the current source and parameters. The first batch is routed with unit raw inputs, and raw means are accumulated for the two receiving experts; after cross-rank reduction, centroids are initialized and router rows are set to the unit directions of centered centroids. The random state is restored, and this batch is replayed as the step 1 training data. Thereafter, each step first computes centers, radii, and selections from the stored old centroids, then performs one EMA update after all accumulation backward passes are complete, followed by the task optimizer, sign bias, geometric displacement writeback, and scheduler. Statistical and geometric writebacks are gradient-free and do not modify optimizer moments. Router rows remain learnable and are not forced to unit norm.

### 3.2 Public data source and preprocessing

The public source is Hugging Face `nvidia/Nemotron-CC-v2`; the downloader uses the unfixed `main` and does not record an immutable revision. The candidate Parquet list is ordered with seed 20260720 and selects 176 complete files, totaling 172,428,988 document rows and 201,645,377,529 bytes; there is no category-stratified quota. The internal D004 name is used only to locate this processed artifact and is not used as the paper dataset name.

Each row is assigned deterministically from the source-file relative path, within-file row number, document ID, and seed 42 to form 64 groups; the first group after ordering groups by seed 42 (group 29) is held out, and the remainder is used for training. Complete documents are ordered within each group using a group-derived seed, without changing document text or within-document token order. The result is 2,646 training Parquet shards and 42 held-out shards, loaded in fixed manifest order with runtime shuffle disabled. This is deterministic grouped-document shuffling, not a strictly uniform global shuffle over all documents and not the dataset's official split.

The tokenizer is `deepseek-ai/DeepSeek-V3-0324`, with `add_special_tokens=False`. The loader reads `text` (and reads `content` when that column is absent) and skips null values; document tokens are concatenated continuously and cut into 4,096-token sequences, with no BOS/EOS or other separator inserted between documents. A sequence can therefore cross document boundaries. The record does not provide exact document counts or total held-out token counts for training and held-out data separately; 100,638,720 is the number of shifted targets actually consumed by this evaluation, not the size of the full held-out set.

Tokenizer-construction supplement: the training entry `flame/flame/data.py:593` and the existing evaluation adapter `flame/flame/formal_v3_checkpoint_metric_data.py:159` both explicitly call `LlamaTokenizerFast.from_pretrained`, not `AutoTokenizer`. The current WikiText evaluation uses the same construction under Transformers 5.12.1 and produces `LlamaTokenizer`, with Metaspace as the actual pre-tokenizer; constructing through AutoTokenizer in the same directory instead produces ByteLevel, with different token IDs. Reproduction must retain the actual constructor and cannot replace the tokenization protocol with only the model asset name. This supplement comes from source inspection and a real-input counterfactual in Section 11; it does not rewrite the existing training or validation data.

Sources: `flame/scripts/download_anonymous_moe_d004_raw_continuation_runtime.py:14,29-49,61-91,99-146`; `flame/scripts/anonymous_moe_d004_group_row_shuffle_parallel_runtime.py:167-220,345-370,399-430,571-648`; `flame/flame/data.py:294-328,334-377,418-433,593-618`; and the corresponding data-processing record in the external document repository. This external record is not submitted with the package; this section does not present the original training-token sample estimate as an exact full-dataset statistic.

## 4. Main validation results

| Main role | Loss | PPL | Global MARD | Global MaxVio | Normalized load entropy | 65K MARD P95 | 65K MaxVio P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auxiliary-loss baseline | 2.304385 | 10.018013 | 0.277463 | 1.444699 | 0.980388 | 0.343330 | 1.711739 |
| Sign Original | 2.297426 | 9.948539 | 0.095787 | 0.608418 | 0.984779 | 0.262151 | 1.766937 |
| Sign Normalized | 2.303748 | 10.011640 | 0.016772 | 0.047822 | 0.999895 | 0.175599 | 1.050526 |
| Online K-means | 2.346233 | 10.446141 | 0.176536 | 0.723812 | 0.980506 | 0.320822 | 1.543625 |
| GGLR | 2.295957 | 9.933939 | 0.015173 | 0.036756 | 0.999938 | 0.211381 | 1.296055 |

All five rows are frozen evaluations at step 63,579 over 100,638,720 shifted targets. GGLR is best on quality and global load; Sign Normalized has lower values for the two local-window tail metrics.

### 4.1 Worst-layer values and missing fields

| Role | Worst-layer MARD (layer) | Worst-layer MaxVio (layer) |
|---|---:|---:|
| Auxiliary-loss baseline | 0.469462 (15) | 2.521183 (15) |
| Sign Original | 0.616244 (1) | 4.989818 (1) |
| Sign Normalized | 0.072329 (0) | 0.182296 (0) |
| Online K-means | 0.862501 (0) | 5.891560 (0) |
| GGLR | 0.018927 (13) | 0.046696 (3) |

The current paper summary does not contain five same-protocol rows for the metric that first computes MARD/MaxVio per evaluation batch and then aggregates over 64 batches. W&B optimizer-batch and micro-batch metrics come from the training stream and cannot fill the main Validation table. The 65K window is an existing local protocol and is not renamed as a batch metric.

### 4.2 Main-table numeric provenance

The reusable local results package is `external/paper_artifacts/anonymous-moe-terminal-validation-20260921/`. `tables/paper_tables_current.json` is a derived summary of the raw results in that package's `data/`; layer metrics are equally averaged over 16 layers. This pass checked the quality, load, window, and source-association values against five external dispatch files and manifests. The 9/7 old validation CSV and old-attempt results remain in historical records outside the package and no longer supply the current table.

The remote validation root is `<external-data-root>/anonymous-moe-open-source-d004-formal-v1/validation/`. Each leaf in the table below is also the prefix of its manifest filename; the filename suffix is `--manifest.json`.

| Role | Local data subdirectory | Current validation directory leaf |
|---|---|---|
| Auxiliary-loss baseline | `aux` | `anonymous-moe-open-source-d004-h100-validation--aux-loss-paper-aligned--aux-1p7b-step63579--checkpoint-metrics-validation--attempt-01` |
| Sign Original | `raw` | `anonymous-moe-open-source-d004-h100-validation--sign-bias-original--raw-1p7b-step63579--checkpoint-metrics-validation--attempt-01` |
| Sign Normalized | `norm` | `anonymous-moe-open-source-d004-h100-validation--sign-bias-sigmoid-normalized--norm-1p7b-step63579--checkpoint-metrics-validation--attempt-01` |
| Online K-means | `kmeans` | `anonymous-moe-open-source-d004-h100-validation--online-kmeans-paper--kmeans-1p7b-step63579--checkpoint-metrics-validation--attempt-03` |
| GGLR | `gglr` | `anonymous-moe-open-source-d004-h100-validation--direct-centered-query-radius-select-formal--gglr-1p7b-step63579--checkpoint-metrics-validation--attempt-02` |

The five manifests bind `checkpoint.path` to the corresponding models `anonymous-moe-gglr-scaling-ablation-v1-{gglr,raw,norm,aux,kmeans}-1p7b-reproduction-formal-seed42`; all currently selected directories are `step-63579`. These paths come from an external mount; the public copy uniformly uses `<external-data-root>/` as a placeholder. A step label in a directory does not by itself determine the cumulative training budget; the user confirmed that the earlier 42500 directory is a complete checkpoint after resume, so completion is not inferred from its name.

Raw scalars are in `dispatch-global.json`, specifically in `numeric_records[]`, with each record pairing `metric_name` and `data`: quality fields are `validation_metrics/val/{lm_loss,perplexity,num_batches,shifted_target_count}`; load fields are `load_metrics_per_layer/{layer}/{maxvio,mard,normalized_entropy}`; window fields are `window_load_metrics_per_layer/{layer}/65536/{mard_quantiles/95,maxvio_quantiles/95}`. All five groups of raw fields were read directly, with exit code 0; the model was not rerun.

In `geometry-global.json`, input separation for the raw vectors is obtained using each layer's `empirical_centers.active_expert_ids` to select the `empirical_center_cosine_distance` submatrix; the off-diagonal upper-triangle mean is then averaged over layers, and a null for an expert with no samples is not treated as zero. Router cosine is one minus the off-diagonal upper-triangle mean of `router_rows.row_cosine_distance`, then averaged over layers. This metric definition remains consistent with the validation contract in `flame/flame/formal_v3_checkpoint_metrics.py`; the five raw geometry JSON files are external inputs. Online K-means does not learn router rows. The sources of explained fraction and the remaining clustering diagnostics are given in Section 5.3.

## 5. Input and router geometry (output records for provenance only)

### 5.1 Raw Hidden State fixed sample

Each layer uses 8,192 fixed-position, unnormalized Hidden State vectors to reconstruct expert centers from the actual Top-2 assignments, then averages over 16 layers. Center distance is pairwise cosine distance; a higher value indicates more separated sample-center directions. Lower Router-row similarity indicates more separated learned router-row directions.

| Role | Raw-input mean separation | Router-row similarity | Router-row/corresponding-center cosine | Sample source NMI | Shuffled NMI |
|---|---:|---:|---:|---:|---:|
| Auxiliary-loss baseline | 0.023386670 | 0.233119364 | -0.051159139 | 0.026484222 | 0.000084306 |
| Sign Original | 0.025479171 | 0.172116642 | -0.022492499 | 0.033197227 | 0.000086523 |
| Sign Normalized | 0.023906347 | 0.135594548 | -0.001931872 | 0.027978147 | 0.000086730 |
| Online K-means | 0.041948521 | N/A | N/A | 0.039579917 | 0.000084496 |
| GGLR | 0.050568162 | 0.023834041 | -0.070529011 | 0.037735215 | 0.000084795 |

The sources are the five current `geometry-global.json` files in Section 4.2: `layers.<layer>.empirical_centers`, `router_rows`, and `category_to_expert`. Center distance and router cosine use the definitions from Section 4.2; corresponding-center cosine is computed per expert and then averaged. Sample NMI uses `category_to_expert.actual.counts` and `shuffled_labels_seed_20260814.counts`, then averages over 16 layers. This 8,192-token sample NMI does not replace the full-set association in Section 6.

### 5.2 Actual assignment structure of full normalized Hidden State

| Role | Between distance | Within distance | Within/Between | Compactness |
|---|---:|---:|---:|---:|
| Auxiliary-loss baseline | 0.021154350 | 0.114533498 | 7.347983722 | 0.885466502 |
| Sign Original | 0.022079165 | 0.118039580 | 7.091345404 | 0.881960420 |
| Sign Normalized | 0.021472296 | 0.113760143 | 7.135706541 | 0.886239857 |
| Online K-means | 0.036766584 | 0.115350853 | 3.336249371 | 0.884649147 |
| GGLR | 0.047344734 | 0.149787844 | 4.271708546 | 0.850212156 |

Between is the layer mean of pairwise cosine distance between active expert centers; Within is the layer mean of token-weighted assignment-to-center cosine distance; the ratio is computed per layer before averaging over 16 layers and is not obtained by dividing the two layer means in the table; Compactness is the token-weighted layer mean of inner products between unit directions.

Each `dispatch-global.json` from Section 4.2 supplies the numeric columns from `centroid_geometry_per_layer/{layer}/{between_distance_mean,within_distance_token_weighted_mean,within_to_between_ratio,compactness_token_weighted_mean}`.

### 5.3 Cluster-validity diagnostics

Each layer uses 8,192 raw-input samples and the actual Top-2 overlapping assignment, then averages over 16 layers; this differs from the grouping definition of the first assignment column for the final layer in Section 5.4. All Dunn values are 0 and all silhouette values are negative; these hard-clustering diagnostics are not used to rank the main paper results.

| Role | Davies–Bouldin | Calinski–Harabasz | Silhouette | Dunn | Xie–Beni | Explained variance |
|---|---:|---:|---:|---:|---:|---:|
| Auxiliary-loss baseline | 9.917196 | 38.168228 | -0.024197 | 0.000000 | 73.967568 | 6.718386% |
| Sign Original | 8.765161 | 35.127780 | -0.038157 | 0.000000 | 40.031666 | 6.166963% |
| Sign Normalized | 9.195300 | 35.896616 | -0.029438 | 0.000000 | 48.252927 | 6.362046% |
| Online K-means | ∞ (original record) | 71.192827 | -0.022558 | 0.000000 | ∞ (original record) | 11.831146% |
| GGLR | 7.351874 | 54.125511 | -0.025415 | 0.000000 | 33.752002 | 9.297622% |

The source is `data/{aux,raw,norm,kmeans,gglr}/analysis/cluster_validity_summary.json` from the local results package in Section 4.2, specifically `summary.<metric>.mean`; per-layer values are in `cluster_validity_per_layer.csv` in the same directory. This pass read the existing summaries and did not recompute clustering. In the original Online K-means record, full-layer overlapping-assignment DB and Xie–Beni are Infinity, with corresponding std equal to NaN; they are retained as recorded, without replacing them with finite values or mixing them with the finite single-label final-layer DB in Section 5.4.

The 9/9 old D004 clustering computation, old attempt directories, and historical cluster-validity report are retained only as provenance records outside the public package and no longer support the current values in this table.

### 5.4 Final-layer clustering in original space and t-SNE (2026-09-21 endpoint update)

The current five groups of original-space metrics come from the external `seven_metrics.json` summary and its derived metadata outside the public package; DB corresponds to `slot0_davies_bouldin`, and silhouette corresponds to `slot0_silhouette_2048`. The agent responsible for the figure record read the raw summary and provided the table below; this pass did not recompute embeddings or metrics. The similarly named 9/15 historical data package no longer supplies the current controlled five-group figures.

| Role | Layer index | Davies–Bouldin (lower) | Silhouette (higher) |
|---|---:|---:|---:|
| Auxiliary-loss baseline | 15 | 6.091182953159057 | -0.005743039771914482 |
| Sign Original | 15 | 6.222060499270578 | -0.003825950436294079 |
| Sign Normalized | 15 | 6.346450970651524 | -0.017353128641843796 |
| Online K-means | 15 | 5.8880946525301106 | -0.014740112237632275 |
| GGLR | 15 | 4.617992230602674 | 0.007410375867038965 |

Public models serve only as structural references in their respective representation spaces and are not ranked together with the controlled methods:

| Model | Final-layer index | Original dimension | Davies–Bouldin | Silhouette |
|---|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 42 | 4096 | 3.8918472992395436 | -0.01059013046324253 |
| MiniMax-M2.7 | 61 | 3072 | 4.8461173542162355 | -0.06874366104602814 |

**Grouping and metrics.** Each model has 8192 saved router-input vectors; labels use the first column of the actual routing array, with one group label per token and no duplication of Top-2. Original-space statistics use the saved FP32 vectors without centering, row-wise normalization, PCA, or t-SNE. DB uses all 8192 points; silhouette uses a seed-20260814 subsample with 2048 points and computes distances within that subsample. MiniMax native Top-K is not sorted, so it is uniformly called the “first recorded expert assignment” rather than highest-score Top-1. Historical source records for the public models remain outside the public package; persistent data and field descriptions for the current controlled five groups follow the 9/21 raw package and derived metadata in this section.

**Projection.** The current controlled five-group figures and input mappings are external figure and JSON assets outside the public package; `plot_population_tsne_latest_completed.py` in the README is their public plotting entry point. Each model independently runs raw FP32 → randomized PCA50 → t-SNE2D with perplexity100, Euclidean distance, PCA initialization, auto learning rate, 1000 iterations, and seed20260814. Expert labels are used only for colors and do not participate in the projection; all 8192 points are retained. Original-space DB/silhouette are not called t-SNE metrics.

**Comparison scope.** The five controlled models all use 32 experts, 1024 dimensions, layer 16, and the same held-out token positions; the public models each use a separate existing Nemotron sample and its native tokenizer, with 256 experts. GGLR is best on both of these final-layer metrics among the controlled five methods. This result uses definitions different from the full-layer mean in Section 5.3 with overlapping Top-2, cannot replace it, and cannot be generalized to claim superiority on all layers or all geometry metrics. The GGLR, DeepSeek, and MiniMax layouts in the figure serve as structural examples; public models are not ranked across coordinate spaces.

## 6. Source association

The table below is the average over the entire D004 Validation set across 16 layers, not atlas NMI from the 8,192-sample set. Document net NMI is document-balanced real-label NMI minus the same-seed shuffled value.

| Role | Token-balanced NMI | Document-balanced NMI | Shuffled token NMI | Shuffled document NMI | Document net NMI |
|---|---:|---:|---:|---:|---:|
| Auxiliary-loss baseline | 0.028399386 | 0.021265063 | 0.000022502 | 0.000006323 | 0.021258740 |
| Sign Original | 0.033878364 | 0.025945054 | 0.000035300 | 0.000008298 | 0.025936756 |
| Sign Normalized | 0.029069271 | 0.022351335 | 0.000025610 | 0.000006101 | 0.022345234 |
| Online K-means | 0.037417840 | 0.031819939 | 0.000030912 | 0.000006805 | 0.031813133 |
| GGLR | 0.037944066 | 0.030188151 | 0.000036871 | 0.000007994 | 0.030180157 |

The sources are the five current `dispatch-global.json` files in Section 4.2, with fields `category_metrics_per_layer/{layer}/{token_balanced,document_balanced,shuffled_token_balanced_seed_20260814,shuffled_document_balanced_seed_20260814}/normalized_mutual_information`. Each field is first read layer by layer and then equally averaged over 16 layers; document net NMI directly subtracts the paired shuffled mean. Physical row numbers from old CSV files are not used for the current table.

## 7. Public-model structural references

The current paper scope includes two geometry types: input populations and router rows. The public models have different coordinates, tokenizers, samples, and native Top-K, and are not ranked against the controlled five methods.

This experiment is complete, not a planned item. DeepSeek-V4-Flash uses 43 MoE layers and MiniMax-M2.7 uses 62 MoE layers; each model has 256 routed experts and uses its native tokenizer and an 8,192-row input sample. Each assignment view retains only the first two experts from its native selection: DeepSeek native Top-6 and MiniMax native Top-8. DeepSeek learned router-row statistics exclude fixed token-ID lookup layers 0–2 and cover only layers 3–42; MiniMax covers all 62 learned-selector layers. Models do not share token identities or coordinates, so values describe each model internally, cannot rank models against one another, and cannot be ranked in the same table as the current GGLR Nemotron results.

| Model | Input pair mean | Mean nearest | Mean minimum | Router-row mean | Median | Maximum | Negative fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 0.57539 | 0.26132 | 0.03593 | 0.16722 | 0.15952 | 0.92706 | 0.00237% |
| MiniMax-M2.7 | 0.55623 | 0.29393 | 0.06513 | 0.37073 | 0.37452 | 0.87692 | 0.18392% |

Aggregation definitions: Input pair mean takes the mean cosine distance between mean input vectors for distinct active experts in each layer; Mean nearest finds the nearest other mean for each mean in each layer and then averages over experts; Mean minimum retains only the nearest pair per layer. All three are then averaged over layers. Router-row mean averages the pair mean across layers; Median, Maximum, and Negative fraction are computed after pooling off-diagonal, unordered row pairs from all applicable layers and are not averages of per-layer statistics. Definitions and original-artifact review records are respectively in `../temp/paper_terminology_audit_20260830/17_expert_input_separation.md` and `../temp/paper_terminology_audit_20260830/19_router_row_cosine_statistics.md`. This pass only clarified the table protocol and did not change values or rerun measurements.

Source: the paper main text and its result records outside the public package. Checkpoint names and revisions are fixed in the external main text; this report does not duplicate revision hashes. The main text uses these results only to support that “model-local population geometry is also observed in public models”; they do not prove that GGLR causes these structures.

## 8. Conclusions the current paper should use

- The current method selects experts through relative population coordinates and lets historical directional changes participate in learnable router updates; Section 1 and the source mapping are the factual method entry points.
- The complete endpoint supports GGLR having the lowest Loss/PPL, global MARD/MaxVio, worst-layer MARD/MaxVio, and the highest mean normalized load entropy among the five methods. The Loss difference relative to Sign Normalized is -0.007791358511895, and global MaxVio is reduced by 23.1400639232% relative to it. Statistical significance is not claimed.
- Expert-mean directions at the same raw-input positions are the most separated, and learned router-row cosine is the lowest. Explained fraction is higher than the three learned-router baselines but lower than Online K-means. The within/between ratio for full unit inputs is also lower than the three learned-router baselines and higher than Online K-means; no claim of universally best geometry is made.
- MARD/MaxVio at the local 65K-window p95 are higher than Sign Normalized; the supplementary table and figure are retained with an explicit local/global distinction, and the global advantage is not used to replace the local conclusion. Assignment-weighted NMI for source association is the highest, while document-weighted NMI is lower than Online K-means; source labels are not labels of the task-best experts.
- Router-row cosine measures the alignment of router parameter directions.
- Current Nemotron quality, load, input geometry, router geometry, and source association can populate the endpoint table. GGLR also has the lowest PPL on the independent complete WikiText-2 test, supporting same-protocol quality comparison among the five methods on another text benchmark; this does not claim geometric causality, corpus deduplication, or a generalization guarantee.
- The EMA 0.99 value's 1/199 is a mean-estimation noise coefficient under stationary, uncorrelated, homoscedastic observations; it is not a measurement of complete summary error, LM loss, or actual training variance.
- DeepSeek/MiniMax are listed separately as model-local structural references and are not causal evidence for the GGLR training mechanism.

## 9. Sources and maintenance

Current method definitions and intermediate historical observations are in Section 1; raw artifacts and local derived summaries for the five current result groups are in Section 4.2. After the root ledger is updated, synchronize it to `paper/iclr2027/anonymous_moe_paper_results.md`; the main text, figures, tables, and external paper maintenance source use the same current data version. Public-model references and their independent sampling are in Section 7; the five current WikiText raw JSON files are in Section 11. The 9/7 baseline report, 9/13–15 WikiText records, and old custom variants retain their historical identities and do not supply numeric values for the new 9/21 endpoint table.

## 10. Status and incomplete items

1. Current quality, load, input/router geometry, and source-association results for the five Nemotron groups were checked against the 9/21 raw results package; the five complete WikiText JSON files were also located, with Normalized completed on 9/20 03:10:01 PDT and the other four groups completed on 9/21 12:01–12:16 PDT. There is no WikiText source-file gap.
2. There is no definition evidence for OSRI/OSI. The Validation evaluation-batch aggregation lacks complete five-method fields; training batches or 65K windows are not renamed to replace it.
3. Independent reference mean-estimation error, observation autocorrelation, multiple seeds, and generalization tests on non-overlapping training corpora remain incomplete. In-sample explained variance does not replace these quantities.
4. Before updating results, verify the method, checkpoint, data manifest, target count, actual Top-2 assignments, raw/unit input protocol, and layer aggregation; keep different protocols recorded separately.

## 11. WikiText-2 test perplexity

This section records completed WikiText-2 test results for current GGLR and the four baselines under one scoring protocol. All use the step 63,579 checkpoint; Nemotron text is not read for WikiText scoring, and training is not rerun.

### 11.1 Data and scoring protocol

| Item | Actual execution protocol |
|---|---|
| Dataset | Hugging Face `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, the complete test with 4,358 lines of Wikipedia text |
| Original text | Blank lines retained; all lines joined in original order with two newlines; 1,294,336 characters, tokenized exactly once as one span |
| Tokenizer asset and construction | DeepSeek-V3-0324 files; explicit `LlamaTokenizerFast.from_pretrained`, consistent with training and the original validation; actual Transformers 5.12.1, `LlamaTokenizer`, and Metaspace pre-tokenizer; not AutoTokenizer's native ByteLevel construction |
| Special tokens | Call `add_special_tokens=True`; the actual first token ID is 31, with no BOS inserted. The input contains 318,524 tokens, and the first token is not scored because it has no preceding context |
| Window | context 4,096, stride 2,048, 155 windows; overlapping tokens provide context only and are not scored twice |
| Target count | First window 4,095; final short-window input 3,132, with 1,084 scored; total 318,523 shifted next-token targets, with no duplication or omission and no discarded tail |
| Scoring | Original BF16 model and actual routing/expert computation; only LM fused NLL is used, with no auxiliary loss; sum NLL over all windows by valid target count, divide by total target count, and exponentiate to obtain PPL; window PPLs are not averaged |
| Frozen state | Disable gradients and routing-state updates, and do not run the optimizer; every persistent buffer is elementwise identical before and after |
| Execution | The current Normalized raw JSON completed on 2026-09-20 03:10:01 PDT; GGLR, Original, Online, and Aux completed respectively at 2026-09-21 12:01:57, 12:02:17, 12:02:59, and 12:16:50 PDT. All five are complete tests; see Section 11.3 for sources. Execution times on 9/13–15 belong to old runs |
| Scope | Five step 63,579 checkpoints under the same tokenizer and window protocol; not native DeepSeek-tokenizer PPL from another paper and not a deduplicated-corpus generalization guarantee |

### 11.2 Complete results

| Main role | Mean NLL | NLL sum | PPL | Window count | Shifted targets | Persistent buffer count | Eval seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auxiliary-loss baseline | 2.4089765523121884 | 767314.4383721352 | 11.122571947393345 | 155 | 318523 | 80 | 20.149467549053952 |
| Sign Original | 2.4115547292334454 | 768135.6470196247 | 11.151284903328728 | 155 | 318523 | 96 | 16.662824874045327 |
| Sign Normalized | 2.4139992061274365 | 768914.2691333294 | 11.17857730584649 | 155 | 318523 | 96 | 93.49601597711444 |
| Online K-means | 2.456656949733729 | 782501.7416000366 | 11.665747100220303 | 155 | 318523 | 112 | 17.044507273007184 |
| GGLR | 2.4059711716225927 | 766357.155498743 | 11.089194565436522 | 155 | 318523 | 128 | 92.1552071638871 |

All five current JSON files record `complete_test=true`, 155 windows, and 318,523 targets; model keys have no missing or extra entries, and `changed_persistent_buffers=[]`. This pass directly checked each NLL sum divided by target count and its exponent against Mean NLL/PPL; old-run per-window log checks or exit-code records are not treated as new evidence for the current run. Timing describes the corresponding inference only and is not used for efficiency ranking. GGLR is 11.0892 to four decimal places, lower than the four baselines; no multi-seed uncertainty or geometric-causality conclusion is made.

### 11.3 Current sources and historical-input correction

The five current raw results are in `external/paper_artifacts/anonymous-moe-terminal-validation-20260921/data/wikitext/`, with basenames `anonymous-moe-gglr-scaling-ablation-v1-<key>-terminal-wikitext.json`; keys are respectively `aux`, `raw`, `norm`, `online-kmeans`, and `gglr`. Read fields are `method`, `checkpoint`, `step`, `protocol`, `mean_nll`, `nll_sum`, `perplexity`, `complete_test`, `windows`, `shifted_targets`, restore state, and frozen-buffer checks. All five were read directly; PPL values in plotting configurations do not replace the raw results.

Same-named remote JSON files for GGLR, raw, aux, and online-kmeans are also in the validation root from Section 4.2. The local raw JSON for Normalized is located, and its checkpoint field points to `<external-data-root>/anonymous-moe-open-source-d004-formal-v1/eval_assets/checkpoints/anonymous-moe-gglr-scaling-ablation-v1-norm-1p7b-reproduction-formal-seed42/step-63579`. This raw JSON proves that the measurement completed; this pass does not infer file-migration reasons from the current remote directory listing and does not require a rerun.

The independent scoring entry is `flame/flame/anonymous_moe_wikitext_ppl_runtime.py`. The tokenizer-correction process, five groups of old-run NLL/PPL and exit records, and old GGLR result JSON remain in historical records outside the public package and do not replace the new results in this section.

This pass reuses all existing JSON files and does not rerun inference. Tokenizer investigation during the original preparation and incorrect ByteLevel diagnostic scores remain in the historical report; the current table uses only raw results recording the training-matched construction, 318,523 targets, and complete test. References for public data and sliding-window scoring: [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext), [Hugging Face perplexity documentation](https://huggingface.co/docs/transformers/perplexity). Public PPL values under different tokenizers or context settings are not directly comparable.
