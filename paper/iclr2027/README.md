# Paper artifacts and reproduction map

This directory holds the bundled figures, compact result tables, and plotting scripts for GGLR. Run the commands from the repository root.

## Figure and table inputs

Follow the [CPU setup and redraw commands](../../README.md#redraw-figures) for the revised figures and table summaries. The [compact-data manifest](repro_data/manifest.json) lists the figure inputs and preview assets.

- **Revised result figures** use the [revised JSON](repro_data/paper_tables_current.json) to write eight PNG/PDF pairs in `outputs/figures/`.
- **Population t-SNE** uses [metrics](repro_data/tsne/metrics.json) and cached coordinates to write five controlled and two public-model panels in two PNG/PDF pairs, plus `population_color_ranks.csv`, in `paper/iclr2027/outputs/tsne/`.
- **Downstream accuracy** uses the [aggregation config](../../validation/downstream/table.yaml) and bundled scores to print 40 table cells to stdout.
- **B200 efficiency** uses bundled timing logs to print a summary of steps 51–100 to stdout.

The earlier figure command reads the [historical ledger](anonymous_moe_paper_results.md) and writes three PNG/PDF pairs. Set `OUTPUT_DIR` to your destination and run:

```bash
python paper/iclr2027/figures/plot_results.py \
  --ledger paper/iclr2027/anonymous_moe_paper_results.md \
  --output-dir OUTPUT_DIR
```

## Figure previews

The measured previews and corresponding redraws use the same recorded values. Some redraws use different layouts.

* [GGLR routing method schematic](figures/gglr_method.png) illustrates geometry-guided selection and updates to the learned router weights.
* [Seed-42 eight-method endpoint comparison](figures/quality_global.png) plots validation loss and global MaxViO at step 63,579.
* [Seed-42 structural ablations](figures/ablation.png) reports ablation checkpoints evaluated at step 63,579.
* [Controlled-run geometry diagnostics](figures/geometry.png) summarizes measurements from 8,192 sampled tokens.
* [Training efficiency timing](figures/efficiency.png) records steps 51–100 of single runs on four B200 GPUs at seed 43, where GGLR reached 156,265 tokens/s/GPU and Original LFB reached 161,975 tokens/s/GPU.

Cached t-SNE projections are stored in the repository as coordinate files and can be redrawn through [Figure and table inputs](#figure-and-table-inputs). Controlled-run and public-model projections cover distinct layers and serve as visual illustrations. See [Earlier and revised results](#earlier-and-revised-results) for repeat-seed coverage and archived table provenance.

## Earlier and revised results

The two `paper_tables_current` files contain measurements from different comparison sets.

* [Revised eight-method table JSON](repro_data/paper_tables_current.json) supplies the default measurements for the current figure script.
* [Historical five-method reference CSV](repro_data/paper_tables_current.csv) stores an earlier five-method reference table.
* [Historical three-figure results ledger](anonymous_moe_paper_results.md) supplies the input read by the legacy three-figure command.

The eight-method endpoint comparison covers training seed 42 at step 63,579. Recorded multi-seed comparisons across training seeds 42–44 cover GGLR, Original LFB, and gain-normalized LFB.

* Six Frozen Nemotron validation configs for seeds 43 and 44 across those three methods live in [the H100 validation config directory](../../flame/configs/anonymous_moe_open_source_d004_h100_validation/) and point to matched external checkpoints.
* Formal repeat-training configs for seed 43 exist for Original LFB and gain-normalized LFB in [the formal v1 training recipe directory](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/).

Validation configs specify how to score a matched checkpoint.

## Formal training recipes

The revised endpoint compares the eight methods below. The recipes select the trainer and model along with their persistent run settings. Use them with the [training launcher and paths configuration](../../README.md#train-gglr).

| Method | Seed-42 recipe |
| --- | --- |
| GGLR | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/01_direct_sigmoid_normalized_lambda050_formal.yaml) |
| LFB with gain normalization | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/02_sign_bias_sigmoid_normalized_formal.yaml) |
| Online K-means | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/03_online_kmeans_paper_formal.yaml) |
| Auxiliary-loss balancing | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/04_aux_loss_paper_aligned_formal.yaml) |
| Original Loss-Free Balancing | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/05_sign_bias_original_formal.yaml) |
| Global-batch LBL | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/06_global_batch_lbl_formal.yaml) |
| Original LFB with SimBal | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/07_original_lfb_simbal_formal.yaml) |
| AC with previous-layer MAD | [YAML](../../flame/configs/anonymous_moe_open_source_d004_formal_v1_runs/08_adaptive_clustering_formal.yaml) |

## Checkpoint and capture workflows

Frozen Nemotron, [WikiText-2](../../README.md#wikitext-2-perplexity), and downstream scoring use the matching checkpoints and tokenizer. Raw geometry recomputation also uses the datasets and captures specified in its analysis configuration. See the [main README](../../README.md) for each command, its prerequisites, and its recorded verification scope.
