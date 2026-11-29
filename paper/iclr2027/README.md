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

- [Method schematic](figures/gglr_method.png)
- [Eight-method comparison](figures/quality_global.png)
- [Ablation preview](figures/ablation.png)
- [Geometry](figures/geometry.png) and [efficiency](figures/efficiency.png)

## Earlier and revised results

- The [historical ledger](anonymous_moe_paper_results.md) and [CSV](repro_data/paper_tables_current.csv) preserve the earlier five-method comparison. The earlier figure command reads the Markdown ledger.
- The [revised JSON](repro_data/paper_tables_current.json) is the default input to `plot_results.py`. It adds three endpoint methods and includes seed repeats, ablations, sensitivity, efficiency, load profiles, and geometry.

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
