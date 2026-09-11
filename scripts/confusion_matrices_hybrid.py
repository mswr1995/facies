"""Per-seed confusion matrices for the best hybrid configuration.

Best configuration (10 repeated splits, highest mean BA):
    hierarchical stage-1 head + ITA  ->  Peloid / Non-peloid gate
    flat ResNet-18 non-peloid logits + ITA  ->  Ooid / Broken ooid / Intraclast

Predictions are recomposed from the cached per-grain scores in
results/hybrid_gate/raw_scores.json, so no model is re-run here.

Outputs (mirroring confusion_matrices_per_seed.py) into
results/hybrid_gate/confusion_matrices/:
    long_format.csv             one row per (seed, true, pred)
    cm_hybrid_seed<NN>.csv      one wide 4x4 matrix per split
    cm_hybrid_pooled.csv        counts summed over all 10 splits
    per_seed_matrices.txt       human-readable dump
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "hybrid_gate" / "raw_scores.json"
OUT_DIR = ROOT / "results" / "hybrid_gate" / "confusion_matrices"

# display order, matching confusion_matrices_per_seed.py
CLASSES = ["Peloid", "Ooid", "Intraclast", "Broken ooid"]
# global 4-class index order used by the models
GLOBAL = ["Peloid", "Ooid", "Broken ooid", "Intraclast"]
GLOBAL_TO_DISPLAY = [CLASSES.index(c) for c in GLOBAL]


def hybrid_predictions(d):
    """Hierarchical ITA gate + flat ITA non-peloid subtree, in global indices."""
    gate_is_peloid = np.asarray(d["hier_s1_tta"]) > 0          # stage-1 logit
    flat_probs = np.asarray(d["flat_logits_tta"])              # ITA-averaged softmax
    subtree = np.array([1, 2, 3])[flat_probs[:, 1:].argmax(axis=1)]
    return np.where(gate_is_peloid, 0, subtree)


def to_display_matrix(true_global, pred_global):
    """4x4 counts in CLASSES display order, rows = true, cols = pred."""
    m = np.zeros((4, 4), dtype=int)
    for t, p in zip(true_global, pred_global):
        m[GLOBAL_TO_DISPLAY[t], GLOBAL_TO_DISPLAY[p]] += 1
    return m


def write_wide(path, matrix):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + CLASSES + ["support", "recall"])
        for i, t in enumerate(CLASSES):
            line = matrix[i].tolist()
            support = sum(line)
            recall = line[i] / support if support else 0.0
            w.writerow([t] + line + [support, f"{recall:.6f}"])


def render_text(matrix, header):
    support = matrix.sum(axis=1)
    total = matrix.sum()
    ba = np.mean([matrix[i, i] / support[i] for i in range(4) if support[i]])
    out = [f"=== {header}   OA={np.trace(matrix)/total:.4f}  BA={ba:.4f}"]
    head = "".join(f"{c[:11]:>13}" for c in CLASSES)
    label = "true\\pred"
    out.append(f"{label:<13}{head}{'support':>9}{'recall':>9}")
    for i, t in enumerate(CLASSES):
        cells = "".join(f"{n:>13}" for n in matrix[i])
        rec = matrix[i, i] / support[i] if support[i] else 0.0
        out.append(f"{t:<13}{cells}{support[i]:>9}{rec:>9.4f}")
    out.append("")
    return out


def main():
    raw = json.load(open(RAW))
    seeds = sorted(int(k) for k in raw)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    long_rows, text = [], []
    pooled = np.zeros((4, 4), dtype=int)

    for seed in seeds:
        d = raw[str(seed)]
        true_global = np.asarray(d["true"])
        pred_global = hybrid_predictions(d)
        matrix = to_display_matrix(true_global, pred_global)
        pooled += matrix

        write_wide(OUT_DIR / f"cm_hybrid_seed{seed:02d}.csv", matrix)
        for i, t in enumerate(CLASSES):
            for j, p in enumerate(CLASSES):
                long_rows.append({"seed": seed, "model": "hybrid",
                                  "true_label": t, "pred_label": p,
                                  "count": int(matrix[i, j])})
        text += render_text(matrix, f"hybrid  seed {seed}")

    write_wide(OUT_DIR / "cm_hybrid_pooled.csv", pooled)
    text += render_text(pooled, f"hybrid  POOLED over {len(seeds)} splits")

    with open(OUT_DIR / "long_format.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "true_label",
                                          "pred_label", "count"])
        w.writeheader()
        w.writerows(long_rows)

    (OUT_DIR / "per_seed_matrices.txt").write_text("\n".join(text))
    print("\n".join(text))
    print(f"wrote {len(seeds)} per-split matrices + pooled matrix to {OUT_DIR}")


if __name__ == "__main__":
    main()
