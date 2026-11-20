"""Render paper figures from the bundled measured summaries without a model."""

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


PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER.parents[1] / "outputs/figures"
ROLES = ["Auxiliary-loss baseline", "Sign Original", "Sign Normalized", "Online K-means", "GGLR"]
COLORS = np.array(["#B3A0C5", "#9DBBDD", "#537DAA", "#D5AE70", "#177E80"])
CONTROLLED_COLORS = dict(zip(("auxiliary_loss_balancing", "loss_free_balancing",
                              "lfb_gain_normalization", "online_kmeans", "gglr"), COLORS))
METHOD_COLORS = {**CONTROLLED_COLORS, "global_batch_lbl": "#8D9093",
                 "simbal": "#C68773", "activation_compensation": "#8B779E"}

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


def save(fig, axes, stem, highlight=None):
    if highlight is not None:
        fig.canvas.draw()
        row_edges = [axes[0].transData.transform((0, highlight + offset))[1]
                     for offset in (-0.39, 0.39)]
        y0, y1 = sorted(fig.transFigure.inverted().transform((0, y))[1] for y in row_edges)
        fig.add_artist(Rectangle((0.008, y0), 0.984, y1 - y0,
                                 transform=fig.transFigure, fill=False,
                                 edgecolor="#177E80", linewidth=0.8,
                                 clip_on=False, zorder=10))
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05,
                metadata={"CreationDate": None})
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
    save(fig, axes, "selected_quality_load", highlight=4)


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
    save(fig, axes, "selected_load_profiles", highlight=4)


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
    save(fig, axes, "selected_geometry_metrics", highlight=4)


def dot_comparison(rows, panels, stem, caption):
    """Use the horizontal position of each point to encode a measured value."""
    height = 1.75 + 0.32 * len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    fig.subplots_adjust(left=0.31, right=0.98, bottom=max(0.20, 0.62 / height),
                        top=0.87, wspace=0.26)
    labels = [row["label"] for row in rows]
    colors = [METHOD_COLORS.get(row.get("key"), METHOD_COLORS["gglr"]) for row in rows]
    positions = np.arange(len(rows))
    for ax, (field, title, unit, value_format, maximize) in zip(axes, panels):
        data = np.array([row[field] for row in rows])
        low, high = min(data), max(data)
        span = high - low
        best = high if maximize else low
        ax.scatter(data, positions, c=colors, s=32, zorder=3)
        ax.set(xlim=(low - 0.12 * span, high + 0.12 * span), xlabel=unit,
               yticks=positions, yticklabels=labels, ylim=(len(rows) - 0.55, -0.45))
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DDE1E5", linewidth=0.5)
        for value, position in zip(data, positions):
            offset = -7 if value > (high + low) / 2 else 7
            ax.annotate(format(value, value_format), (value, position),
                        xytext=(offset, 0), textcoords="offset points", va="center",
                        ha="right" if offset < 0 else "left", fontsize=8.5,
                        fontweight="bold" if value == best else "normal")
    fig.text(0.31, 0.024, caption, fontsize=8.5, color="#555555")
    save(fig, axes, stem, highlight=labels.index("GGLR"))


def robustness(rows, labels):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.98, bottom=0.24, top=0.86, wspace=0.26)
    method_keys = ("loss_free_balancing", "lfb_gain_normalization", "gglr")
    seeds = sorted({row["seed"] for row in rows})
    for ax, field, title in zip(axes, ("validation_loss", "wikitext_perplexity"),
                                ("Validation loss", "WikiText-2 perplexity")):
        values_by_seed = {(row["key"], row["seed"]): row[field] for row in rows}
        for i, key in enumerate(method_keys):
            values_at_seeds = [values_by_seed[key, seed] for seed in seeds]
            for seed, marker, value, offset in zip(seeds, ("o", "s", "^"),
                                                   values_at_seeds, (-0.26, -0.13, 0)):
                ax.scatter(value, i + offset, marker=marker, s=29, color=METHOD_COLORS[key],
                           edgecolor="#334155", linewidth=0.35, zorder=3,
                           label=f"Seed {seed}" if i == 0 else None)
            ax.errorbar(np.mean(values_at_seeds), i + 0.20, xerr=np.std(values_at_seeds, ddof=1),
                        marker="D", color="#242424", linestyle="none", capsize=2.5,
                        markersize=4, label="Mean ± sample SD" if i == 0 else None)
        ax.set_title(title, loc="left")
        ax.set(xlabel="Lower is better", yticks=range(len(method_keys)),
               yticklabels=[labels[key] for key in method_keys], ylim=(2.45, -0.45))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DDE1E5", linewidth=0.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=4, fontsize=8.5)
    save(fig, axes, "robustness")


def sensitivity(rows, defaults):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fig.subplots_adjust(left=0.11, right=0.89, bottom=0.24, top=0.85, wspace=0.86)
    loss_color, load_color = "#177E80", "#765B96"
    reference = next(row for row in rows if row["group"] == "default")
    for left, (group, title) in zip(axes, (("mixing", "Mixing coefficient"),
                                           ("retention", "EMA retention"))):
        subset = [row for row in rows if row["group"] == group]
        subset.append({**reference, "coefficient": defaults[group]})
        subset.sort(key=lambda row: row["coefficient"])
        coefficients = [row["coefficient"] for row in subset]
        left.plot(coefficients, [row["validation_loss"] for row in subset], color=loss_color,
                  marker="o", markersize=4)
        left.margins(y=0.15)
        right = left.twinx()
        right.plot(coefficients, [row["global_maxvio_mean"] for row in subset], color=load_color,
                   linestyle="--", marker="s", markerfacecolor="white", markersize=4)
        left.axvline(defaults[group], color="#555555", linestyle=":", linewidth=0.8)
        left.set_title(title, loc="left")
        left.set(xticks=coefficients, xticklabels=[str(value) for value in coefficients])
        left.set_ylabel("Validation loss", color=loss_color)
        right.set_ylabel("Global MaxVio (fraction)", color=load_color)
        left.tick_params(axis="y", labelcolor=loss_color)
        right.tick_params(axis="y", labelcolor=load_color)
        for ax in (left, right):
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.spines["top"].set_visible(False)
    fig.text(0.11, 0.04, "Dotted line marks the default. Both metrics use separate scales.",
             fontsize=8.5, color="#555555")
    save(fig, axes, "sensitivity")


def plot_compact_results():
    global NAMES, MAIN, LAYERS, RAW
    source = json.loads((PAPER / "repro_data/paper_tables_current.json").read_text())
    controlled = source["rows"]
    labels = {row["key"]: row["label"] for row in controlled}
    labels["loss_free_balancing"] = "Original LFB"
    NAMES = [labels[row["key"]] for row in controlled]
    MAIN = {
        role: {"65K MARD P95": str(row["tail_65536_mard_p95_mean"]),
               "65K MaxVio P95": str(row["tail_65536_maxvio_p95_mean"])}
        for role, row in zip(ROLES, controlled)
    }
    LAYERS = {role: {"Worst-layer MaxVio (layer)": f"{row['worst_maxvio']}({row['worst_maxvio_layer']})"}
              for role, row in zip(ROLES, controlled)}
    RAW = {
        role: {"Raw-input mean separation": str(row["input_separation_mean"]),
               "Router-row similarity": ("N/A" if row["router_row_cosine_mean"] is None
                                         else str(row["router_row_cosine_mean"]))}
        for role, row in zip(ROLES, controlled)
    }
    load_profiles()
    geometry_metrics()

    figures = source["revised_figures"]
    controlled = [{**row, "label": labels[row["key"]]} for row in controlled]
    endpoint = controlled[:-1] + figures["endpoint_additional_methods"] + controlled[-1:]
    caption = f"Seed {figures['endpoint_seed']} at step {figures['checkpoint_step']:,}. Lower is better."
    loss = ("validation_loss", "Validation loss", "Loss", ".4f", False)
    overload = ("global_maxvio_mean", "Global MaxVio", "MaxVio (fraction)", ".3f", False)
    local = ("tail_65536_maxvio_p95_mean", "Local 65K p95 MaxVio", "MaxVio (fraction)", ".3f", False)
    dot_comparison(endpoint, (loss, overload), "quality_global", caption)
    dot_comparison(endpoint, (overload, local), "quality_local", caption)
    robustness(figures["robustness"], labels)
    ablation = figures["ablation"]
    dot_comparison([row for row in ablation if row["group"] in ("default", "component")],
                   ((loss[0], loss[1], loss[2], ".6f", loss[4]), overload), "ablation", caption)
    sensitivity(ablation, figures["sensitivity_defaults"])
    efficiency = figures["b200_efficiency"]
    first, last = efficiency["logged_steps"]
    dot_comparison(
        [{**row, "label": labels[row["key"]]} for row in efficiency["rows"]],
        (("tokens_per_second_per_gpu", "Mean throughput", "Tokens/s/GPU", ",.0f", True),
         ("seconds_per_step", "Mean step time", "Seconds/step", ".3f", False)),
        "efficiency", f"{efficiency['gpus']} B200 GPUs. Measured steps {first}–{last}, seed {efficiency['seed']}.",
    )


def main():
    global OUT, NAMES, MAIN, LAYERS, RAW
    parser = argparse.ArgumentParser(description="Render the paper's selected result figures.")
    parser.add_argument("--ledger", type=Path,
                        help="Draw the three legacy figures from a Markdown ledger.")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Directory for derived PDF and PNG figures.")
    args = parser.parse_args()

    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.ledger is None:
        plot_compact_results()
    else:
        NAMES, MAIN, LAYERS, RAW = load_tables(args.ledger.resolve())
        quality_load()
        load_profiles()
        geometry_metrics()


if __name__ == "__main__":
    main()
