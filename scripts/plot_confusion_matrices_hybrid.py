"""Confusion-matrix figures for the best hybrid configuration.

Reads the per-seed matrices written by confusion_matrices_hybrid.py and renders
the same small-multiples treatment used for the three-model comparison, plus a
single pooled panel for use as a standalone figure.

Outputs into results/hybrid_gate/confusion_matrices/figures/:
    fig_cm_per_seed_hybrid.pdf / .png     10 splits, small multiples
    fig_cm_pooled_hybrid.pdf / .png       counts summed over the 10 splits
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
CM_DIR = ROOT / "results" / "hybrid_gate" / "confusion_matrices"
OUT_DIR = CM_DIR / "figures"

CLASSES = ["Peloid", "Ooid", "Intraclast", "Broken ooid"]
SHORT = ["Pel", "Ooi", "Int", "Bro"]
TITLE = ("Hierarchical stage-1 gate + ITA, flat non-peloid subtree + ITA")

BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
             "#256abf", "#1c5cab", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("facies_blue", BLUE_RAMP)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_FLIP = 0.55

IEEE_FULL_WIDTH = 7.16

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "savefig.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def load_matrices():
    idx = {c: i for i, c in enumerate(CLASSES)}
    mats = {}
    with open(CM_DIR / "long_format.csv", newline="") as f:
        for row in csv.DictReader(f):
            m = mats.setdefault(int(row["seed"]),
                                np.zeros((len(CLASSES), len(CLASSES)), dtype=int))
            m[idx[row["true_label"]], idx[row["pred_label"]]] = int(row["count"])
    return mats


def load_pooled():
    idx = {c: i for i, c in enumerate(CLASSES)}
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    with open(CM_DIR / "cm_hybrid_pooled.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            for j, c in enumerate(CLASSES):
                m[idx[row[0]], j] = int(row[1 + j])
    return m


def draw_panel(ax, cm, title, tick_size, count_size, show_ylabels, show_xlabels,
               show_recall=False):
    support = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, support, out=np.zeros(cm.shape), where=support > 0)

    edges = np.arange(len(CLASSES) + 1) - 0.5
    ax.pcolormesh(edges, edges, norm, cmap=CMAP, vmin=0.0, vmax=1.0)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            label = str(cm[i, j])
            if show_recall:
                label = f"{cm[i, j]}\n{norm[i, j]*100:.1f}%"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=count_size, linespacing=1.25,
                    color=SURFACE if norm[i, j] > INK_FLIP else INK)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(SHORT if show_xlabels else [], fontsize=tick_size, color=INK_SECONDARY)
    ax.set_yticklabels(SHORT if show_ylabels else [], fontsize=tick_size, color=INK_SECONDARY)
    ax.tick_params(length=0, pad=1.5)

    ax.set_xticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    total = cm.sum()
    ba = np.mean([norm[i, i] for i in range(len(CLASSES)) if support[i, 0] > 0])
    if title:
        ax.set_title(f"{title}\nBA {ba:.3f} · OA {np.trace(cm)/total:.3f}",
                     fontsize=tick_size, color=INK, pad=3, linespacing=1.3)


def add_colorbar(fig, ax_or_axes, label_size, shrink=0.6):
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=ax_or_axes, fraction=0.02, pad=0.02, shrink=shrink)
    cbar.set_label("Fraction of true class (recall)", fontsize=label_size, color=INK_SECONDARY)
    cbar.ax.tick_params(labelsize=label_size, length=2, color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    for t in cbar.ax.get_yticklabels():
        t.set_color(INK_SECONDARY)
    return cbar


def save(fig, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.pdf / .png")


def figure_per_seed(mats, seeds):
    ncols, nrows = 5, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(IEEE_FULL_WIDTH, 3.8))
    for k, seed in enumerate(seeds):
        r, c = divmod(k, ncols)
        draw_panel(axes[r, c], mats[seed], f"Split {seed}",
                   tick_size=6, count_size=5.5,
                   show_ylabels=(c == 0), show_xlabels=(r == nrows - 1))
    fig.suptitle(f"{TITLE} — per-split confusion matrices "
                 f"(rows: true, columns: predicted; n = 529 per split)",
                 fontsize=8, color=INK, y=0.995)
    fig.supxlabel("Predicted", fontsize=7, color=INK_SECONDARY, y=0.005)
    fig.supylabel("True", fontsize=7, color=INK_SECONDARY, x=0.005)
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.97), h_pad=2.4, w_pad=0.8)
    add_colorbar(fig, axes.ravel().tolist(), label_size=6, shrink=0.85)
    save(fig, "fig_cm_per_seed_hybrid")


def figure_pooled(pooled, n_splits):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    draw_panel(ax, pooled, "", tick_size=8, count_size=7,
               show_ylabels=True, show_xlabels=True, show_recall=True)
    support = pooled.sum(axis=1, keepdims=True)
    norm = np.divide(pooled, support, out=np.zeros(pooled.shape), where=support > 0)
    ba = np.mean([norm[i, i] for i in range(len(CLASSES))])
    ax.set_title(f"{TITLE}\nPooled over {n_splits} splits · "
                 f"BA {ba:.3f} · OA {np.trace(pooled)/pooled.sum():.3f}",
                 fontsize=7.5, color=INK, pad=6, linespacing=1.4)
    ax.set_xlabel("Predicted", fontsize=7.5, color=INK_SECONDARY, labelpad=3)
    ax.set_ylabel("True", fontsize=7.5, color=INK_SECONDARY, labelpad=3)
    fig.tight_layout()
    add_colorbar(fig, ax, label_size=6, shrink=0.8)
    save(fig, "fig_cm_pooled_hybrid")


def main():
    mats = load_matrices()
    seeds = sorted(mats)
    figure_per_seed(mats, seeds)
    figure_pooled(load_pooled(), len(seeds))


if __name__ == "__main__":
    main()
