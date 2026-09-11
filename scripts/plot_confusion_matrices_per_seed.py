"""Confusion-matrix figures for the 10-split repeated comparison (UBMK paper).

Reads the per-(seed, model) matrices written by confusion_matrices_per_seed.py
and renders one small-multiples grid per model, plus a combined sheet.

Cells are shaded by row-normalised value (recall) so the four classes stay
comparable despite 460 vs 6 support; the printed number is the raw count.

Outputs (PDF for LaTeX + PNG preview) into
results/repeated_comparison/confusion_matrices/figures/:
    fig_cm_per_seed_flat.pdf / .png
    fig_cm_per_seed_hier_no_tta.pdf / .png
    fig_cm_per_seed_hier_tta.pdf / .png
    fig_cm_per_seed_all_models.pdf / .png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RESULTS = Path(__file__).resolve().parent.parent / "results" / "repeated_comparison"
CM_DIR = RESULTS / "confusion_matrices"
OUT_DIR = CM_DIR / "figures"

CLASSES = ["Peloid", "Ooid", "Intraclast", "Broken ooid"]
SHORT = ["Pel", "Ooi", "Int", "Bro"]
MODELS = ["flat", "hier_no_tta", "hier_tta"]
MODEL_TITLES = {
    "flat": "Flat ResNet-18 baseline",
    "hier_no_tta": "Hierarchical (no ITA)",
    "hier_tta": "Hierarchical + ITA",
}

# Sequential blue ramp, steps 100 -> 700, light to dark. Magnitude is one hue.
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
             "#256abf", "#1c5cab", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("facies_blue", BLUE_RAMP)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
# Above this row-normalised value the fill is dark enough that the count needs
# to flip to the light ink to stay legible.
INK_FLIP = 0.55

IEEE_FULL_WIDTH = 7.16  # inches, two-column A4 IEEEtran text width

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
    """(model, seed) -> 4x4 int array, rows = true, cols = pred."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    mats = {}
    with open(CM_DIR / "long_format.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["model"], int(row["seed"]))
            m = mats.setdefault(key, np.zeros((len(CLASSES), len(CLASSES)), dtype=int))
            m[idx[row["true_label"]], idx[row["pred_label"]]] = int(row["count"])
    return mats


def draw_panel(ax, cm, title, tick_size, count_size, show_ylabels, show_xlabels):
    support = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, support, out=np.zeros(cm.shape), where=support > 0)

    # pcolormesh, not imshow: each cell stays a real vector rectangle in the PDF,
    # so print output cannot be smoothed by the viewer.
    edges = np.arange(len(CLASSES) + 1) - 0.5
    ax.pcolormesh(edges, edges, norm, cmap=CMAP, vmin=0.0, vmax=1.0)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=count_size,
                    color=SURFACE if norm[i, j] > INK_FLIP else INK)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(SHORT if show_xlabels else [], fontsize=tick_size, color=INK_SECONDARY)
    ax.set_yticklabels(SHORT if show_ylabels else [], fontsize=tick_size, color=INK_SECONDARY)
    ax.tick_params(length=0, pad=1.5)

    # 2px surface gap between cells, recessive frame.
    ax.set_xticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    total = cm.sum()
    correct = np.trace(cm)
    ba = np.mean([norm[i, i] for i in range(len(CLASSES)) if support[i, 0] > 0])
    ax.set_title(f"{title}\nBA {ba:.3f} · OA {correct / total:.3f}",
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


def figure_per_model(mats, model, seeds):
    ncols, nrows = 5, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(IEEE_FULL_WIDTH, 3.8))
    for k, seed in enumerate(seeds):
        r, c = divmod(k, ncols)
        draw_panel(axes[r, c], mats[(model, seed)], f"Split {seed}",
                   tick_size=6, count_size=5.5,
                   show_ylabels=(c == 0), show_xlabels=(r == nrows - 1))
    fig.suptitle(f"{MODEL_TITLES[model]} — per-split confusion matrices "
                 f"(rows: true, columns: predicted; n = 529 per split)",
                 fontsize=8, color=INK, y=0.995)
    fig.supxlabel("Predicted", fontsize=7, color=INK_SECONDARY, y=0.005)
    fig.supylabel("True", fontsize=7, color=INK_SECONDARY, x=0.005)
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.97), h_pad=2.4, w_pad=0.8)
    add_colorbar(fig, axes.ravel().tolist(), label_size=6, shrink=0.85)
    save(fig, f"fig_cm_per_seed_{model}")


def figure_all_models(mats, seeds):
    fig, axes = plt.subplots(len(MODELS), len(seeds),
                             figsize=(IEEE_FULL_WIDTH, 3.0))
    for r, model in enumerate(MODELS):
        for c, seed in enumerate(seeds):
            draw_panel(axes[r, c], mats[(model, seed)],
                       f"Split {seed}" if r == 0 else "",
                       tick_size=4.5, count_size=3.8,
                       show_ylabels=(c == 0), show_xlabels=(r == len(MODELS) - 1))
        axes[r, 0].set_ylabel(MODEL_TITLES[model], fontsize=5.5, color=INK,
                              labelpad=12, rotation=90, va="center")
    fig.suptitle("Per-split confusion matrices, all three models "
                 "(rows: true, columns: predicted; n = 529 per split)",
                 fontsize=7.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97), h_pad=0.5, w_pad=0.4)
    add_colorbar(fig, axes.ravel().tolist(), label_size=5, shrink=0.9)
    save(fig, "fig_cm_per_seed_all_models")


def main():
    mats = load_matrices()
    seeds = sorted({s for _, s in mats})
    for model in MODELS:
        figure_per_model(mats, model, seeds)
    figure_all_models(mats, seeds)


if __name__ == "__main__":
    main()
