"""Per-model, per-seed confusion matrices from the 10-split repeated comparison.

Reads results/repeated_comparison/per_instance_test_predictions_10_splits.csv
and writes, for each of the 3 models and each of the 10 seeds, a 4x4 confusion
matrix (rows = true label, cols = predicted label) in fixed class order.

Outputs
-------
results/repeated_comparison/confusion_matrices/
    long_format.csv                 all 30 matrices, one row per (seed, model, true, pred)
    cm_<model>_seed<NN>.csv         one wide 4x4 matrix per file
    per_seed_matrices.txt           human-readable dump
"""

import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "repeated_comparison"
PRED_CSV = RESULTS / "per_instance_test_predictions_10_splits.csv"
OUT_DIR = RESULTS / "confusion_matrices"

CLASSES = ["Peloid", "Ooid", "Intraclast", "Broken ooid"]
MODELS = {
    "flat": "flat_pred_label",
    "hier_no_tta": "hier_no_tta_pred_label",
    "hier_tta": "hier_tta_pred_label",
}


def build_matrices(rows):
    """counts[(seed, model)][(true, pred)] -> int"""
    counts = {}
    for row in rows:
        seed = int(row["seed"])
        true = row["true_label"]
        for model, col in MODELS.items():
            key = (seed, model)
            counts.setdefault(key, Counter())[(true, row[col])] += 1
    return counts


def main():
    with open(PRED_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    observed = {r["true_label"] for r in rows}
    unknown = observed - set(CLASSES)
    if unknown:
        raise ValueError(f"unexpected true labels: {sorted(unknown)}")

    counts = build_matrices(rows)
    seeds = sorted({int(r["seed"]) for r in rows})
    OUT_DIR.mkdir(exist_ok=True)

    long_rows = []
    text = []

    for model in MODELS:
        for seed in seeds:
            cm = counts[(seed, model)]
            matrix = [[cm.get((t, p), 0) for p in CLASSES] for t in CLASSES]

            wide = OUT_DIR / f"cm_{model}_seed{seed:02d}.csv"
            with open(wide, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["true\\pred"] + CLASSES + ["support", "recall"])
                for t, line in zip(CLASSES, matrix):
                    support = sum(line)
                    recall = line[CLASSES.index(t)] / support if support else 0.0
                    w.writerow([t] + line + [support, f"{recall:.6f}"])

            for t, line in zip(CLASSES, matrix):
                for p, n in zip(CLASSES, line):
                    long_rows.append(
                        {"seed": seed, "model": model, "true_label": t,
                         "pred_label": p, "count": n}
                    )

            support = [sum(line) for line in matrix]
            correct = sum(matrix[i][i] for i in range(len(CLASSES)))
            total = sum(support)
            ba = sum(matrix[i][i] / support[i] for i in range(len(CLASSES))
                     if support[i]) / len(CLASSES)
            text.append(f"=== {model}  seed {seed}   OA={correct/total:.4f}  BA={ba:.4f}")
            head = "".join(f"{c[:11]:>13}" for c in CLASSES)
            label = "true\\pred"
            text.append(f"{label:<13}{head}{'support':>9}{'recall':>9}")
            for i, t in enumerate(CLASSES):
                cells = "".join(f"{n:>13}" for n in matrix[i])
                rec = matrix[i][i] / support[i] if support[i] else 0.0
                text.append(f"{t:<13}{cells}{support[i]:>9}{rec:>9.4f}")
            text.append("")

    with open(OUT_DIR / "long_format.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "true_label", "pred_label", "count"])
        w.writeheader()
        w.writerows(long_rows)

    (OUT_DIR / "per_seed_matrices.txt").write_text("\n".join(text))
    print("\n".join(text))
    print(f"wrote {len(MODELS) * len(seeds)} matrices to {OUT_DIR}")


if __name__ == "__main__":
    main()
