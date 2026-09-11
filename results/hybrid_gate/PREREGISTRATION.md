# Pre-registration — replication of the hybrid gate result

Written 2026-08-16, **before** seeds 010–019 were trained. Nothing in this file
may be edited after the replication data is scored; corrections go in a dated
section at the bottom.

## Why

The hybrid configuration `D2_hiergate_tta_flatsub_tta` was chosen by scoring
eight candidate configurations on the test splits of seeds 000–009. That is
selection on test. Re-selecting on validation does not repair it: both trainers
pick their checkpoint by best val BA, so validation is already fitted, and the
configuration that *is* the selection metric (`B_hier_no_tta`) wins there by a
spurious ~10 pp (val 83.95, test 74.11).

Splitting validation in two was considered and rejected: each half holds only
3 broken ooids, so checkpoint selection would be dominated by noise.

Since the configuration is now fixed, no selection remains to be done. What is
missing is out-of-sample confirmation, which is what this replication provides.

## Design

Ten new stratified splits, seeds 010–019, produced by the unchanged
`scripts/create_repeated_splits.py` (60/20/20 train/val/test). Both models are
trained exactly as for seeds 000–009 — `scripts/flat_baseline.py` and
`scripts/exp_combined.py`, same hyperparameters, same 50-epoch budgets, same
val-BA checkpoint selection. Nothing about the protocol changes.

The configuration under test is fixed in advance and is not re-derived:

    gate     hierarchical model, Stage-1 head, ITA over 6 orientations, s1 > 0
    subtree  flat model, ITA over 6 orientations, argmax over the 3 non-peloid
             logits, peloid logit discarded

## Hypotheses

**Primary (confirmatory).** On the 10 new splits, `D2_hiergate_tta_flatsub_tta`
has higher test balanced accuracy than `B2_hier_tta`, the configuration in the
current manuscripts.

    test        two-sided paired Wilcoxon signed-rank over the 10 splits
    alpha       0.05, no multiplicity correction (one planned comparison)
    effect      difference in mean BA, with wins/10 reported alongside

Point estimate to beat, from seeds 000–009: +3.81 pp, 9/10 splits, raw p = 0.018.

**Secondary (descriptive, not corrected).** D2 vs `A2_flat_tta`; broken-ooid
recall for D2 vs B2; per-class recalls; the val→test gap for each configuration.

## Stated in advance

- The result is whatever the primary test says, including a null. A negative
  replication is reported as a negative replication and the hybrid does not go
  into the manuscripts.
- No configuration other than D2 and the two parents may be promoted to a claim
  on the basis of these splits. Other configurations will be scored (they cost
  nothing, the logits are dumped anyway) and are exploratory only.
- Seeds 000–009 remain the discovery set. Their +3.81 pp is not evidence for the
  hypothesis; it is the reason the hypothesis exists.
- Absolute values remain optimistic on both sets: splits are annotation-level,
  so grains from one micrograph land in both train and test. The replication
  tests whether the *difference* holds, not whether the absolutes are real. An
  image-level or thin-section-level split is still unrun and is a separate
  question.

## Analysis script

`scripts/replicate_hybrid.py`, invoked after training completes. It reads only
the new seeds, applies the fixed configuration, and runs the primary test.

---

# Outcome — 2026-08-16, after training seeds 010–019

**Primary test: NOT CONFIRMED.**

    D2_hiergate_tta_flatsub_tta vs B2_hier_tta
    +1.61 pp, wins 6/10, p = 0.176      (alpha 0.05)
    discovery estimate had been +3.81 pp, 9/10, p = 0.018

The effect more than halved and the win rate fell from 9/10 to 6/10. This is the
expected signature of selecting the best of eight configurations on test. The
hybrid does not enter either manuscript as a headline result, exactly as this
document committed in advance.

Test BA on the replication set, all configurations (discovery in brackets):

| config | replication | discovery |
|---|---|---|
| A_flat | 75.04 ± 3.75 | 72.83 |
| A2_flat_tta | 76.70 ± 4.34 | 74.25 |
| B_hier_no_tta | 76.76 ± 6.55 | 74.11 |
| B2_hier_tta | 80.00 ± 5.65 | 75.51 |
| C_flatgate_hiersub_tta | 74.21 ± 4.32 | 71.58 |
| C2_flatgate_tta_hiersub_tta | 75.15 ± 4.88 | 71.27 |
| D_hiergate_tta_flatsub | 80.48 ± 4.42 | 77.29 |
| D2_hiergate_tta_flatsub_tta | 81.61 ± 5.19 | 79.32 |
| E2_oraclegate_flatsub_tta (ceiling) | 88.39 ± 4.01 | 86.43 |

Every configuration scores 2–4 pp higher on the replication splits than on the
discovery splits, so the two sets are not interchangeable in absolute terms;
only the paired within-set deltas are.

## What did replicate

- **The suggestion as stated remains worse.** C vs B2: −5.79 pp, 2/10, p = 0.010
  on the new splits, against −3.93 pp, 1/10, p = 0.010 on the old. Consistent in
  direction, size and significance. Against the plain flat baseline it is again a
  wash (−0.83 pp, 3/10, p = 0.30).
- **The gate is still the bottleneck.** Oracle ceiling 88.39 vs 81.61 for the
  best real configuration — the gate costs 6.78 pp, against 7.11 pp on the
  discovery set.
- **D2 still beats both flat baselines**, exploratory and uncorrected:
  vs A2_flat_tta +4.91 pp, 8/10, p = 0.020; vs A_flat +6.57 pp, 8/10, p = 0.010.
- D2 remains the numerically highest real configuration on the replication set
  (81.61 vs 80.00 for B2). The direction never reversed; it is the magnitude and
  the significance that failed.

## What must not be claimed

Pooling all 20 splits gives +2.71 pp, 15/20, p = 0.007. **This is not a valid
confirmatory result** and is recorded only so nobody recomputes it later and
believes they have found something: the discovery half is the set D2 was chosen
on, so pooling re-imports the selection bias the replication was run to escape.
The pre-registered answer is the replication answer, p = 0.176.

A fair test of the residual +1.61 pp would need a further, larger replication —
roughly 40+ splits to detect an effect that size — or a different evaluation
protocol altogether.
