# FaciesNet — Where the work stands

Last updated: 2026-08-16 (hybrid numbers re-scored after a scoring fix — see
"Correction" below)

## Two separate outputs, do not mix them up

| | Conference paper | Journal article |
|---|---|---|
| Venue | **UBMK** (IEEE format) | Earth Science Informatics, Springer (was Computers & Geosciences) |
| Source | `ubmk.tex`, inside the root `.zip` | `article/245112075_v2.tex` (cas-dc class) |
| Built PDF | `Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images.pdf` (root) | compile from tex |
| Status | **submitted and approved** | final version of the draft |

Both have the same three authors: Muradi, Gallois, Mutlu. Do not edit
`article/245112075.tex` — old version, reference only.

`CLAUDE.md` still lists four pending items (Arnaud's magnification and microscope
model, the §5.4 geological interpretation, scale bars, supplementary materials).
Confirm whether those closed before treating the article as finished.

## The model that both papers describe

Hierarchical ResNet-18: shared backbone (512-d) + three independent binary MLP
heads. All three heads run on every image; the cascade exists only in the
`if/else` of `get_predictions()` (`src/models/hierarchical_model.py:170`). That
detail matters — it is what let the later experiments recombine decisions
without retraining anything.

Stage-wise Focal Loss (α = 0.25 / 0.50 / 0.75, γ = 2.0), 15× broken-ooid
oversampling, four-phase staged curriculum (10/15/15/10 epochs), inference-time
augmentation over six orientations. Trainer: `scripts/exp_combined.py`.
Checkpoint: `checkpoints/exp_combined/best_model.pth`.

## Results exist at three levels — quote the right one

**1. Single split (seed 42)** — the headline in both papers.
Full model 83.5% BA / 92.1% OA. Flat baseline 86.9% BA / 95.5% OA.
Broken-ooid recall 16.7% → 66.7% → 83.3% across the ablation.

**2. Ten repeated stratified splits** — `results/repeated_comparison/`.
Flat 72.83% ± 7.96, hierarchical + ITA 75.51% ± 6.00 BA. Seed 42 was a
favourable draw for the flat baseline; its broken-ooid recall ranges 16.7–100%
across splits. Already written into the UBMK discussion (`ubmk.tex:168`) as the
caveat on the flat model's apparent advantage.

Note on ± values: the paper uses sample std (ddof=1); the newer scripts print
population std (ddof=0), so the same data reads as ±6.00 or ±5.69. Same numbers,
different convention.

**3. Hybrid gate study (Aug 2026)** — `results/hybrid_gate/`. **Not in either
paper yet.**

## The hybrid gate study, in short

Started from a reviewer suggestion (A. Mutlu): use the flat model for the
peloid / non-peloid decision and send non-peloids to the hierarchical model.

Tested on all 10 splits by reloading the 20 existing checkpoints, dumping every
grain's stage-1/2/3 logits and flat logits to
`results/hybrid_gate/raw_scores.json`, then recomposing gate × subtree offline.
No retraining. Configs A and B reproduce the published 72.83 / 75.51 exactly,
which validates the pipeline.

| config | BA | Pel | Ooid | Brok | Intra |
|---|---|---|---|---|---|
| flat | 72.83 ± 7.55 | 96.6 | 81.4 | 56.7 | 56.7 |
| flat + ITA | 74.25 ± 6.66 | 97.2 | 81.4 | 65.0 | 53.3 |
| hierarchical + ITA (current papers) | 75.51 ± 5.69 | 90.4 | 83.6 | 53.3 | 74.8 |
| flat gate + hierarchical subtree (as suggested) | 71.58 ± 7.07 | 96.6 | 82.4 | 51.7 | 55.7 |
| **hierarchical gate + flat subtree** | **79.32 ± 4.37** | 90.4 | 84.5 | 70.0 | 72.4 |
| hierarchical gate + trained 3-class specialist | 78.66 ± 6.40 | 90.4 | 83.6 | 65.0 | 75.7 |
| oracle gate + flat subtree (ceiling) | 86.43 ± 3.96 | 100 | 89.5 | 70.0 | 86.2 |

The oracle row uses the true label for the stage-1 decision. It is a diagnostic
ceiling, not a model, and must never be reported as a result.

Findings:

- **The suggestion as stated makes things worse** — 9/10 splits lost against the
  current model, −3.93 pp, p = 0.010. Against the plain flat baseline it is a
  wash (−1.25 pp, 5/10, p = 0.57), so it is worse than the hierarchical model
  but not distinguishable from the flat one. The flat model's high peloid recall
  comes from over-predicting the majority class, so as a gate it discards 17% of
  non-peloids against the hierarchical gate's 8%, and nothing downstream can
  recover them.
- **Reversed, it works** — hierarchical gate + flat subtree beats the current
  model on 9/10 splits (+3.81 pp, p = 0.018), the flat baseline on 9/10
  (+6.49 pp, p = 0.004), and flat + ITA on 9/10 (+5.07 pp, p = 0.004).
  Broken-ooid recall 53% → 70%.
- **A purpose-built 3-class specialist was trained and did not help** —
  78.66 vs 79.32, 5/10 splits, p = 0.98. Only 205 non-peloid training grains
  (17 broken ooids), so the dedicated model buys nothing over reusing the flat
  model's existing non-peloid logits, and is less stable across splits.
- **The gate is the bottleneck, not the subtree.** 85% of the best hybrid's
  errors are stage-1 gate errors (584 errors over 10 splits: 498 gate, 86
  subtree). A perfect gate would reach 86.43, so the gate costs 7.1 pp. Its cost
  falls entirely on Peloid (+9.6 pp of headroom) and Intraclast (+13.8); for
  broken ooid the gate loses nothing at all and the pipeline is already at its
  ceiling. Any further effort belongs at stage 1.

## Why the flat subtree wins — the part that contradicts the papers

Isolating the two subtrees on an oracle gate, so both classify the identical set
of true non-peloids (3-class BA): hierarchical stages 2/3 76.43 ± 7.26, flat
non-peloid logits 81.90 ± 5.29, flat winning 9/10 splits.

Per class, among the 635 non-peloids that survive the real gate:

| class | hier stages 2/3 | flat logits |
|---|---|---|
| Ooid | 88.6 | 89.6 |
| Intraclast | **87.7** | 84.9 |
| Broken ooid | 53.3 | **70.0** |

The gap is entirely broken ooid, the class at the deepest node of the cascade.
Stages 2/3 see only ~205 training grains (17 broken ooids); the flat head trains
on all 1,585 with the peloid class acting as a contrast class, and needs one
argmax where the cascade needs two sequential binaries.

So the hierarchy's minority-class benefit lives at stage 1 — keeping rare grains
out of the 87% peloid bucket — not in the tree below it. The ablation gains the
papers attribute to hierarchy (broken-ooid recall 16.7 → 66.7 → 83.3) came from
oversampling and the curriculum, which are training interventions, not topology;
the flat baseline has none of them (`scripts/flat_baseline.py:3`, `:102` — plain
CrossEntropy, no focal loss, no oversampling). Topology was never isolated. This
is a stronger story than the current framing, but it needs a revision, not a
footnote.

## Correction applied 2026-08-16

Two scoring defects, both fixed in `scripts/hybrid_gate_experiment.py`; nothing
was retrained, only re-scored from `raw_scores.json`.

1. `hier_tree()` forces class 0 wherever `s1 > 0`, so passing it to `compose()`
   let the hierarchical gate leak back in whenever the gate was supposed to come
   from elsewhere. The oracle config was therefore charged for grains its own
   stage-1 head had rejected (77.92, understated → 82.32), and configs C/C2 were
   affected too (70.58 → 71.58, 70.26 → 71.27). New `hier_subtree(s2, s3)`
   bypasses stage 1; use it for any non-hierarchical gate.
2. The oracle used non-ITA flat logits while D2 used ITA, so the ceiling was not
   comparable to the config it bounded: 84.29 → **86.43**, and the gate's cost is
   7.1 pp rather than 5.0. Renamed `E2_oraclegate_flatsub_tta`.

A/A2/B/B2/D/D2 are unchanged, so every headline number and every conclusion
above survives. `scripts/score_specialist_hybrid.py` and
`scripts/confusion_matrices_hybrid.py` were checked and are unaffected.

## Replication verdict — the hybrid did NOT confirm

Pre-registered in `results/hybrid_gate/PREREGISTRATION.md`, then tested on 10
fresh splits (seeds 010–019, `results/repeated_comparison_rep/`, both models
retrained from scratch under the identical protocol).

    D2_hiergate_tta_flatsub_tta vs B2_hier_tta
    +1.61 pp, wins 6/10, p = 0.176      NOT CONFIRMED at alpha 0.05
    discovery estimate had been +3.81 pp, 9/10, p = 0.018

The effect halved, the win rate fell 9/10 → 6/10. Winner's curse from picking the
best of eight configurations on test. **The hybrid does not go into either
manuscript as a result.** Do not quote 79.32 as an improvement over the published
model.

What did survive the replication:

- Mutlu's suggestion as stated is still worse: C vs B2 −5.79 pp, 2/10, p = 0.010
  (was −3.93 pp, 1/10, p = 0.010). Same direction, same size, still significant.
- The gate is still the bottleneck: oracle ceiling 88.39 vs 81.61 best real
  configuration, so the gate costs 6.78 pp (was 7.11).
- D2 still beats both flat baselines (+4.91 pp vs flat + ITA, 8/10, p = 0.020) —
  exploratory, uncorrected.
- D2 is still numerically top of the real configurations (81.61 vs 80.00). The
  direction never flipped; the magnitude and significance did.

Pooling all 20 splits gives +2.71 pp, p = 0.007. **That number is invalid** — the
discovery half is where D2 was selected, so pooling re-imports the bias. Recorded
here only so it is not rediscovered and believed.

## The selection problem — how it was found

D2 was chosen by scoring all configurations on the **test** split. That is
selection on test, and it has not been repaired.

The obvious repair was tried on 2026-08-16 and does not work.
`scripts/select_config_on_val.py` re-runs the choice on the validation splits
(`--split val` on the dump script, no retraining). Validation picks
`B_hier_no_tta`, which then scores 74.11 on test. Val→test gaps explain why:

| config | val | test | gap |
|---|---|---|---|
| B_hier_no_tta | 83.95 | 74.11 | −9.84 |
| A_flat | 77.16 | 72.83 | −4.33 |
| D_hiergate_tta_flatsub | 81.07 | 77.29 | −3.77 |
| C_flatgate_hiersub_tta | 75.26 | 71.58 | −3.68 |
| B2_hier_tta | 79.18 | 75.51 | −3.67 |
| A2_flat_tta | 76.76 | 74.25 | −2.51 |
| D2_hiergate_tta_flatsub_tta | 81.64 | 79.32 | −2.32 |

Everything loses 2–4 pp from val to test; one config loses ten. That config is
the plain hierarchical rule without ITA — precisely the quantity both trainers
use to pick the checkpoint (`exp_combined.py`, `flat_baseline.py:122` save the
best val-BA epoch, computed without ITA). The weights were already fitted to
that number, so val overstates it and it wins a contest it should lose.
**Validation is burnt as a selection set for these checkpoints.**

Consequences:

- The +3.81 pp for D2 remains a valid paired comparison on identical splits, but
  it was selected post hoc. Raw p = 0.018; Bonferroni over the 4 planned configs
  p = 0.070; over all 8, p = 0.141. Suggestive, not established.
- Two properties survive independently of the selection: D2 has the smallest
  val→test gap (2.32) and the tightest test spread (±4.37) of any config tested.
- A clean number needs a three-way inner split — train / checkpoint-selection /
  config-selection, test untouched — which means retraining 10 seeds × 2 models.
  Not run. This is the blocker on publishing the hybrid as a result.

## Caveat that applies to every number above

Splits are annotation-level, so grains from the same micrograph appear in both
train and test. All absolute figures — the papers' included — are optimistic in
the same direction. The comparisons are paired on identical splits, so the
deltas hold even though the absolutes do not. An image-level or thin-section-level
split has not been run.

## File map for the new work

```
scripts/
  hybrid_gate_experiment.py        dump per-grain scores, score gate × subtree combos
  train_nonpeloid_specialist.py    train 3-class non-peloid models (2 strategies × 10 seeds)
  score_specialist_hybrid.py       compose specialist with the gate, paired stats
  confusion_matrices_hybrid.py     per-split + pooled matrices for the best config
  plot_confusion_matrices_hybrid.py  figures, matching the existing CM style
  select_config_on_val.py          choose the config on val, report test; global
                                   and fully nested per-seed variants
                                   -> results/hybrid_gate/selection.json
  plot_pipelines.py                one tree diagram per model, each with its own
                                   results strip -> figs/fig_pipeline_{hierarchical,
                                   flat,hybrid}.{pdf,png}  (built for A. Mutlu,
                                   who asked for the pipeline as a tree)

results/hybrid_gate/
  raw_scores.json                  per-grain logits, both models, 10 splits
  specialist_scores.json           3-class specialist probabilities
  summary.json, specialist_summary.json
  confusion_matrices/              cm_hybrid_seed00..09.csv, cm_hybrid_pooled.csv,
                                   long_format.csv, per_seed_matrices.txt
  confusion_matrices/figures/      fig_cm_pooled_hybrid.pdf, fig_cm_per_seed_hybrid.pdf

checkpoints/nonpeloid_specialist/seed_000..009/{balanced,weighted}.pth
```

Pooled confusion matrix for the best config (10 splits, n = 5,290, BA 0.793 /
OA 0.890): broken-ooid errors are now entirely one-directional — all 18 misses
go to Ooid, none to Peloid or Intraclast. The largest remaining error block is
Peloid → Intraclast (256 cells, 5.6% of peloids), the same confusion §5.4 of the
article discusses.

## Open items

1. Decide whether the hybrid result goes into the journal article, a revision,
   or a separate paper — it is not in either current manuscript.
2. Reply to A. Mutlu on the gate finding (Turkish draft written, not yet sent).
   He asked for the pipeline as a tree on 16 Aug; the three
   `figs/fig_pipeline_*.png` answer that — one per model, so the two parents can
   be read on their own before the hybrid.
3. Confirm the four `CLAUDE.md` pending items are closed.
4. Nothing from this study is committed — `scripts/`, `results/hybrid_gate/`,
   `checkpoints/nonpeloid_specialist/`, and the earlier
   `results/repeated_comparison/confusion_matrices/` are all untracked.
5. If stage 1 is worth pursuing, that is where the remaining 7.1 points are.
