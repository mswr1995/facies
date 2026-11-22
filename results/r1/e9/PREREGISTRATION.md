# E9 confirmation — pre-registration (written 2026-11-22, before any E9 run)

**Why:** the new main model was chosen after seeing test results on splits seed_000–009 (E3, E3h, E4, E5, E8).
Same risk as the August hybrid gate (discovery +3.8 pp, replication +1.6 pp, not significant).
E9 re-tests the choice on 10 splits no-one has looked at.

**Splits:** `data/repeated_splits/seed_020` … `seed_029`, created 2026-11-22 with
`scripts/create_repeated_splits.py --num_splits 10 --seed_start 20` (same stratified 60/20/20 procedure).
Seeds 010–019 not used: they served the August hybrid-gate replication.

**Models (fixed now, no changes after seeing results):**

| Name | Patches | Architecture | Recipe | Script |
|---|---|---|---|---|
| NEW (main) | fitall (whole grain, bbox×1.1, resized 96) | hierarchical, 3 heads | weighted BCE, joint 50 ep, AdamW 1e-4, ReduceLROnPlateau, shuffle | `hier_weighted.py --patches_dir data/processed/patches_fitall` |
| FLAT-NEW | fitall | flat 4-class | weighted CE, same recipe | `flat_variants.py --variant wce --patches_dir data/processed/patches_fitall` |
| PAPER | old 96 px centroid patches | hierarchical | paper recipe (focal, 15× oversampling, 4-phase curriculum) | `hier_train.py --schedule paper` |
| FLAT-PAPER | old patches | flat 4-class | plain CE (paper baseline) | `flat_variants.py --variant ce` |

Evaluation: test set, TTA (6 views), thresholds 0.5 / argmax, checkpoint by validation BA. Seed = split number.

**Primary hypothesis (H1):** NEW > PAPER in test BA. Paired Wilcoxon, two-sided, α = 0.05.
Discovery estimate (seeds 0–9): 83.7 vs 76.2 (E8 hier_wce fitall vs E3 hierarchical).

**Secondary (reported whatever the outcome, no correction claimed):**
- H2: NEW vs FLAT-NEW — expected no difference (discovery −0.2, p = 0.85).
- H3: NEW vs FLAT-PAPER.
- Per-class recall mean ± SD; peloid→intraclast error count.

**Decision rule:** if H1 holds, NEW is the main model of the revision and E9 numbers go into the main table.
If H1 fails, report it as such; the revision does not claim an improvement over the paper's model.
Seeds 0–9 and 20–29 are not pooled for the primary test.
