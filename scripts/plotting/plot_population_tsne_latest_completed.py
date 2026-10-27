"""Redraw the paper's controlled and public t-SNE figures from cached coordinates.

Run: python scripts/plotting/plot_population_tsne_latest_completed.py CONFIG.json
Copy plot_population_tsne.example.json and set metrics/output_dir; optionally
set public_metrics, cache_root and public_cache_root. Configuration paths are
relative to its file; absolute paths also work. Null public_metrics omits the
public-model figure. Null cache roots use each metrics file's parent directory.
Each metrics JSON contains rows with key, projection_cache and
metrics.original.slot0_davies_bouldin. Supported keys are CONTROLLED_KEYS and
PUBLIC_KEYS below. Each projection_cache NPZ provides coordinates (N by 2)
and actual_top2 or recorded_routes (N by at least 1); the first route labels
the scatter. Relative projection_cache paths use the applicable cache root.
The metadata supplies original-space DB values; no projection or DB metric
is recomputed by this renderer.
Scatter/axis handling is adapted from the existing seven-panel renderer;
serif typography and compact legends follow academic-writing plot templates.
"""

import argparse
import colorsys
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
import numpy as np


OUT = Path(__file__).resolve().parent
SEED = 20260814
CONTROLLED_KEYS = (
    "gglr",
    "loss_free_balancing",
    "lfb_gain_normalization",
    "auxiliary_loss_balancing",
    "online_kmeans",
)
PUBLIC_KEYS = ("deepseek", "minimax")
DISPLAY_NAMES = {
    "gglr": "GGLR",
    "loss_free_balancing": "Loss-Free Balancing",
    "lfb_gain_normalization": "LFB + gain normalization",
    "auxiliary_loss_balancing": "Auxiliary-loss balancing",
    "online_kmeans": "Online K-means",
    "deepseek": "DeepSeek-V4-Flash",
    "minimax": "MiniMax-M2.7",
}

# One model-independent categorical palette. The first ten ranks use tab10;
# subsequent ranks alternate hue and lightness rather than adjacent turbo hues.
PALETTE = np.asarray(list(matplotlib.colormaps["tab10"].colors) + [
    colorsys.hls_to_rgb((0.13 + i * 0.618033988749895) % 1,
                       (0.44, 0.57, 0.49, 0.63)[i % 4], 0.66)
    for i in range(246)
])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#79828b",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def load_panels(metrics_path, cache_root, keys):
    rows = json.loads(metrics_path.read_text())["rows"]
    rows_by_key = {row["key"]: row for row in rows}
    base = cache_root or metrics_path.parent
    panels = []
    mapping = []
    for key in keys:
        row = rows_by_key.get(key)
        if row is None:
            continue
        title = DISPLAY_NAMES.get(key, row.get("label", key))
        if key in CONTROLLED_KEYS:
            title = f"({chr(97 + CONTROLLED_KEYS.index(key))}) {title}"
        cache_path = Path(row["projection_cache"])
        if not cache_path.is_absolute():
            cache_path = base / cache_path
        with np.load(cache_path) as data:
            xy = data["coordinates"]
            route_key = "actual_top2" if "actual_top2" in data.files else "recorded_routes"
            labels = data[route_key][:, 0]
        expert_ids, counts = np.unique(labels, return_counts=True)
        ordering = np.lexsort((expert_ids, -counts))
        rank_by_id = {int(expert_ids[k]): rank for rank, k in enumerate(ordering)}
        ranks = np.array([rank_by_id[int(e)] for e in labels])
        panels.append(dict(title=title, xy=xy, ranks=ranks, groups=len(expert_ids),
                           db=row["metrics"]["original"]["slot0_davies_bouldin"]))
        for rank, k in enumerate(ordering):
            mapping.append((title, rank + 1, int(expert_ids[k]), int(counts[k]),
                            to_hex(PALETTE[rank])))
        print(f"{title}: {len(xy)} points, {len(expert_ids)} labels, "
              f"DB={panels[-1]['db']:.4f}, ranked counts={counts[ordering[:3]].tolist()}")
    return panels, mapping


def draw_panel(fig, panel, left, bottom, width, point_size, show_groups=False):
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([left, bottom, width, width * fw / fh])
    xy = panel["xy"]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    center = (lo + hi) / 2
    half_span = float(np.max(hi - lo)) * 0.60
    ax.set(xlim=(center[0] - half_span, center[0] + half_span),
           ylim=(center[1] - half_span, center[1] + half_span),
           aspect="equal", xticks=[], yticks=[])
    ax.spines[["top", "right"]].set_visible(False)
    order = np.random.default_rng(SEED).permutation(len(xy))
    ax.scatter(*xy[order].T, c=PALETTE[panel["ranks"][order]],
               s=point_size, alpha=0.78, linewidths=0, rasterized=True)
    ax.set_title(panel["title"], fontsize=11, pad=7,
                 fontweight="bold" if panel["title"] == "(a) GGLR" else "normal")
    ax.text(0.97, 0.97, f"DB = {panel['db']:.4f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
    if show_groups:
        ax.text(0.02, 0.02, f"{panel['groups']} displayed expert labels",
                transform=ax.transAxes, fontsize=9, color="#36424d",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))


def rank_legend(fig):
    handles = [Line2D([], [], marker="o", linestyle="none", color=PALETTE[i],
                      markersize=4, label=str(i + 1)) for i in range(8)]
    fig.legend(handles=handles, ncol=8, loc="lower center", bbox_to_anchor=(0.5, 0.002),
               title="Expert rank by plotted token count (most first; first 8 colors shown)",
               title_fontsize=9, fontsize=9, frameon=False,
               handletextpad=0.35, columnspacing=1.1, borderaxespad=0)


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Render cached paper t-SNE figures.")
    parser.add_argument("config", type=Path, help="Persistent JSON plotting configuration.")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    metrics_path = (config_path.parent / config["metrics"]).resolve()
    cache_root = config.get("cache_root")
    public_metrics = config.get("public_metrics")
    public_cache_root = config.get("public_cache_root")

    OUT = (config_path.parent / config["output_dir"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    controlled, mapping = load_panels(
        metrics_path,
        (config_path.parent / cache_root).resolve() if cache_root else None,
        CONTROLLED_KEYS,
    )
    fig = plt.figure(figsize=(7.2, 5.0))
    positions = [(0.04, 0.555), (0.37, 0.555), (0.70, 0.555),
                 (0.205, 0.11), (0.535, 0.11)]
    for panel, (left, bottom) in zip(controlled, positions):
        draw_panel(fig, panel, left, bottom, 0.26, 0.9)
    rank_legend(fig)
    save(fig, "controlled_population_tsne")

    if public_metrics:
        public, public_mapping = load_panels(
            (config_path.parent / public_metrics).resolve(),
            (config_path.parent / public_cache_root).resolve() if public_cache_root else None,
            PUBLIC_KEYS,
        )
        fig = plt.figure(figsize=(7.2, 3.85))
        for panel, left in zip(public, (0.055, 0.545)):
            draw_panel(fig, panel, left, 0.13, 0.40, 1.8, show_groups=True)
        rank_legend(fig)
        save(fig, "public_population_tsne")
        mapping.extend(public_mapping)

    with (OUT / "population_color_ranks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "display_rank", "original_expert_id", "plotted_tokens", "color"])
        writer.writerows(mapping)


if __name__ == "__main__":
    main()
