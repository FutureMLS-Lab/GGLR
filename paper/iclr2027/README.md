# ICLR 2027 result and plotting notes

This directory is the public result-mapping portion of the reproduction
package. It contains the result ledger, compact figure inputs, figure producers,
and selected rendered figures.

## Files in this package

| Path | Use |
|---|---|
| `anonymous_moe_paper_results.md` | Result definitions, measured values, input protocols, provenance boundaries, and result-to-command mapping. |
| `figures/plot_results.py` | Render the revised result figures from bundled compact data, or redraw three earlier figures from the ledger. |
| `figures/plot_population_tsne_latest_completed.py` | Render controlled and public-model t-SNE panels from bundled metadata and coordinate caches. |
| `repro_data/manifest.json` | Compact real-output data manifest and per-figure input mapping. |
| `repro_data/paper_tables_current.csv` / `.json` | De-identified measured five-method table values and revised figure inputs in the JSON. |
| `repro_data/tsne/` | De-identified controlled/public coordinates, routes, DB metrics and color ranks. |

The paper source and compiled PDF remain separate research artifacts. Do not
add author-identifying material, private run metadata, service identities, or
external absolute paths to this directory.

## Reading and result-to-command mapping

Read this README and `anonymous_moe_paper_results.md` before using the
producers. The ledger is the public source for the five method labels, table
values, metric definitions, and external-input boundaries. It is not a claim
that the external checkpoints, data, tokenizer, or result archives are
included here.

Run the revised compact-data commands from the package root, as shown in the
[main README](../../README.md#redraw-measured-figures-and-summarize-results).

```bash
python3 paper/iclr2027/figures/plot_results.py
python3 paper/iclr2027/figures/plot_population_tsne_latest_completed.py
```

The first command uses `paper/iclr2027/repro_data/paper_tables_current.json`
for the endpoint quality and load comparisons, seed repeats, ablations,
sensitivity, efficiency, load profiles, and geometry figures. The second uses
`paper/iclr2027/repro_data/tsne/metrics.json` and its associated coordinate
caches for controlled and public-model t-SNE. The GGLR method overview is a
schematic.

For the earlier three-figure redraw from the Markdown ledger (quality/load,
load profiles, and raw-input geometry), pass `--ledger` explicitly.

```bash
python3 paper/iclr2027/figures/plot_results.py \
  --ledger paper/iclr2027/anonymous_moe_paper_results.md \
  --output-dir OUTPUT_DIR
```

The five validation launchers under `flame/scripts/` select their matching
metric-suite YAML and write raw validation output to the operator's external
output root. Those outputs supply the loss, PPL, global load, layer, geometry,
and source-association rows described in the ledger.

The [WikiText-2 commands in the main README](../../README.md#wikitext-2-perplexity)
use the bundled `flame/configs/wikitext/prepare.yaml` and the evaluation YAMLs in
the same directory for GGLR, Original LFB and normalized LFB at seeds 42–44.
The paper preparation YAML disables added special tokens. Local CPU preparation
matched the paper's 318,523 shifted targets. Scoring needs the matching external
tokenizer and checkpoint and the token cache created during preparation.
Checkpoint perplexity evaluation remains unrun.

No author-identifying paper source, compiled PDF, submission archive, private
run metadata, service identity, or external absolute path is part of this
directory. The package does not submit materials or alter any external service.
