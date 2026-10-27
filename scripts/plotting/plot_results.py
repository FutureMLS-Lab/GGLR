"""Render the selected-method paper figures from its existing results ledger.

Run: python scripts/plotting/plot_results.py PATH_TO_CONFIG.json
Copy plot_results.example.json and set ledger/output_dir. Paths are relative
to the configuration file; absolute external input paths also work.
The ledger must contain all five ROLES under these Markdown headings:
  ### 2.1 Paper display names: Paper display name
  ## 4. Main validation results: Loss, Global MaxVio, 65K MARD P95,
    65K MaxVio P95
  ### 4.1 Worst-layer values and missing fields: Worst-layer MaxVio (layer)
    (each cell is a numeric value followed by its layer in parentheses)
  ### 5.1 Raw Hidden State fixed sample: Raw-input mean separation,
    Router-row similarity (N/A is supported)
Balance columns contain fractions, not already converted percentages.
No model loading, statistical recomputation, or training. Display transforms
are limited to percentages and axis limits. Figure PDFs/PNGs are derived.
Style/plot primitives adapted from academic-writing's style.py and the
01_bar_horizontal.py template.
Historical plotting scripts use a different method set and are not imported.
"""

import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np


OUT = Path(__file__).resolve().parent
ROLES = ["Auxiliary-loss baseline", "Sign Original", "Sign Normalized", "Online K-means", "GGLR"]
# Public labels are read from the ledger's naming map, not internal run keys.
# Consistent method colors; two LFB configurations share a blue family.
COLORS = np.array(["#B3A0C5", "#9DBBDD", "#537DAA", "#D5AE70", "#177E80"])

# Retain the existing paper font and the templates' light grid/serif styling.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#555555",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def table(section, text):
    """Read the first Markdown table after a named ledger heading."""
    block = text.split(section, 1)[1]
    lines = re.search(r"(?m)^\|.+(?:\n\|.+)*", block).group().splitlines()
    cells = [[v.strip().replace("**", "") for v in line.strip("|").split("|")] for line in lines]
    return {row[0]: dict(zip(cells[0][1:], row[1:])) for row in cells[2:]}


def values(rows, column):
    return np.array([float(rows[role][column].rstrip("%")) if rows[role][column] != "N/A"
                     else np.nan for role in ROLES])


NAMES = MAIN = LAYERS = RAW = None


def load_tables(ledger):
    """Load only the ledger sections consumed by the paper figures."""
    text = ledger.read_text()
    public_names = table("### 2.1 Paper display names", text)
    return (
        [public_names[role]["Paper display name"] for role in ROLES],
        table("## 4. Main validation results", text),
        table("### 4.1 Worst-layer values and missing fields", text),
        table("### 5.1 Raw Hidden State fixed sample", text),
    )


def padded_limits(data):
    """Use 10% of the finite data range as symmetric display padding."""
    low, high = float(np.nanmin(data)), float(np.nanmax(data))
    margin = 0.10 * (high - low)
    return max(0.0, low - margin), high + margin


def horizontal_bars(ax, data, *, cropped=False, maximize=False,
                    value_format=".2f", suffixes=None):
    """Draw the shared five-method horizontal-bar encoding."""
    finite = np.isfinite(data)
    best = np.nanmax(data) if maximize else np.nanmin(data)
    winners = finite & (data == best)
    if cropped:
        low, high = padded_limits(data)
    else:
        low, high = 0.0, float(np.nanmax(data)) * 1.27
    widths = np.where(finite, data - low, 0.0)
    ax.barh(np.arange(5)[finite], widths[finite], left=low, height=0.58,
            color=COLORS[finite], edgecolor="white", linewidth=0.45, zorder=3)
    ax.set_xlim(low, high)
    ax.set_ylim(4.55, -0.55)
    ax.set_yticks(np.arange(5), NAMES)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.grid(axis="x", color="#DDE1E5", linewidth=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    span = high - low
    suffixes = suffixes or [""] * len(data)
    for i in np.flatnonzero(finite):
        value = data[i]
        label = f"{value:{value_format}}{suffixes[i]}"
        inside = value > low + 0.72 * span
        offset = (-0.018 if inside else 0.018) * span
        ax.text(value + offset, i, label, va="center",
                ha="right" if inside else "left", fontsize=8.3,
                color="white" if inside and i in (2, 4) else "#273744",
                fontweight="bold" if winners[i] else "normal")
    if np.any(~finite):
        for i in np.flatnonzero(~finite):
            ax.text(low + 0.04 * span, i, "N/A", va="center", ha="left",
                    fontsize=8.3, color="#666666")
    if cropped:
        ax.axvline(low, color="#777777", linewidth=0.7, zorder=4)
    return low, high


def save(fig, axes, stem):
    fig.canvas.draw()
    row_edges = [axes[0].transData.transform((0, y))[1] for y in (3.61, 4.39)]
    y0, y1 = sorted(fig.transFigure.inverted().transform((0, y))[1] for y in row_edges)
    fig.add_artist(Rectangle((0.008, y0), 0.984, y1 - y0,
                             transform=fig.transFigure, fill=False,
                             edgecolor="#177E80", linewidth=0.8,
                             clip_on=False, zorder=10))
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Rendered {stem}.pdf and {stem}.png")


def quality_load():
    loss, overload = values(MAIN, "Loss"), values(MAIN, "Global MaxVio") * 100
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.27, top=0.82, wspace=0.18)
    panels = [(loss, "(a) Validation loss", ".4f", "%.3f"),
              (overload, "(b) Global MaxVio", ".2f", "%.0f")]
    for ax, (data, title, value_format, tick_format) in zip(axes, panels):
        low, high = horizontal_bars(ax, data, cropped=True, value_format=value_format)
        ax.xaxis.set_major_formatter(FormatStrFormatter(tick_format))
        unit = "%" if "MaxVio" in title else "loss"
        ax.set_xlabel(f"{unit}; axis starts at {low:.3f}" if unit == "loss"
                      else f"%; axis starts at {low:.1f}%", fontsize=8.5)
        ax.set_title(title + "  (lower is better)", loc="left", pad=9, fontsize=10)
        print("quality_load", title, data.tolist(), "limits", ax.get_xlim())
    fig.text(0.22, 0.025, "Box: GGLR; bold: best. Axes use 10% range padding; cropped bars do not encode ratios.", fontsize=8,
             color="#555555")
    save(fig, axes, "selected_quality_load")


def load_profiles():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.27, top=0.79, wspace=0.27)
    layer_cells = [LAYERS[role]["Worst-layer MaxVio (layer)"] for role in ROLES]
    worst = np.array([float(c.split("(")[0]) for c in layer_cells]) * 100
    layers = [c.split("(")[1].rstrip(")") for c in layer_cells]
    panels = [(values(MAIN, "65K MARD P95") * 100, "(a) 65K-window MARD p95", []),
              (values(MAIN, "65K MaxVio P95") * 100, "(b) 65K-window MaxVio p95", []),
              (worst, "(c) Worst-layer MaxVio", [f"  [L{layer}]" for layer in layers])]
    for k, (ax, (data, title, xlabel)) in enumerate(zip(axes, panels)):
        horizontal_bars(ax, data, value_format=".2f", suffixes=xlabel)
        ax.set_title(title, loc="left", pad=13)
        ax.set_xlabel("%  (lower is better)", fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        print("load_profiles", title, data.tolist())
    fig.text(0.22, 0.015, "Box: GGLR; bold: best.", fontsize=8, color="#555555")
    save(fig, axes, "selected_load_profiles")


def geometry_metrics():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.27, top=0.78, wspace=0.23)
    panels = [(values(RAW, "Raw-input mean separation"), "(a) Raw-input mean separation", "Cosine distance", "Higher: more separated"),
              (values(RAW, "Router-row similarity"), "(b) Learned router-row cosine", "Mean cosine", "Lower: more separated")]
    for panel_index, (ax, (data, title, xlabel, direction)) in enumerate(zip(axes, panels)):
        low, high = horizontal_bars(ax, data, cropped=True,
                                    maximize=panel_index == 0, value_format=".4f")
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_title(title, loc="left", pad=17, fontsize=10)
        ax.text(0.0, 1.045, direction, transform=ax.transAxes, fontsize=7.4, color="#555555")
        ax.set_xlabel(f"{xlabel}; axis starts at {low:.3f}", fontsize=8.5)
        print("geometry_metrics", xlabel, data.tolist())
    fig.text(0.22, 0.02, "Box: GGLR; bold: best. Axes use 10% range padding; cropped bars do not encode ratios.", fontsize=8,
             color="#555555")
    save(fig, axes, "selected_geometry_metrics")


def main():
    global OUT, NAMES, MAIN, LAYERS, RAW
    parser = argparse.ArgumentParser(description="Render the paper's selected result figures.")
    parser.add_argument("config", type=Path, help="Persistent JSON plotting configuration.")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    OUT = (config_path.parent / config["output_dir"]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = (config_path.parent / config["ledger"]).resolve()
    NAMES, MAIN, LAYERS, RAW = load_tables(ledger)
    quality_load()
    load_profiles()
    geometry_metrics()


if __name__ == "__main__":
    main()
