# Experiment inventory (audit 2026-12-01)

This file is the source table for thesis Ch. 4–5. Each row lists where the number comes from and whether the thesis uses it.

**Split check.** `data/processed/*_split.json` has `random_seed` 42. Its test-label order matches `results/exp9_tta_results.json` exactly (529 grains). So all phase-B runs used the **seed-42 split**. `checkpoints/new_split_v2` was deleted; it pointed to this split.

**Use** column:
- **text** — in the body of the thesis
- **ek** — appendix only
- **not** — mentioned at most, no number
- **drop** — broken run, not reported

## Phase A — Pilot (SAM + handcrafted features + XGBoost), `../faciesnet/`

| Experiment | Protocol | BA | Source | Use | Note |
|---|---|---|---|---|---|
| Focal-loss XGBoost ensemble, 65 features | image-level split, 9 test images, 491 SAM segments | 80,9 | `FINDINGS.md` l.17, 75–106 | text | ooid precision 48,7 %, intraclast precision 24,7 % |
| Hierarchical XGBoost cascade | same | 46,0 | `FINDINGS.md` l.64–68 | text (short) | Stage-1 errors propagate. **The first sign that the gate is the bottleneck, already in the pilot.** |
| Geological + deep features | same | 73,5 | `FINDINGS.md` l.94 | ek | worse than geological features alone |
| "98,3 % BA" claim | ? | 98,3 | `FINDINGS.md` l.5, 34 | **drop** | Not credible; probably leakage. Never quote it. |

The pilot's units are SAM segments, not expert grains, so its numbers are not comparable with phases B–D. Say this in the text.

## Phase B — Exploration, seed-42 split, single run each

The test set was looked at repeatedly, so every number here is exploratory.

| # | Experiment | Script | Ooid | Broken | Intraclast | Peloid | BA* | Source | Use |
|---|---|---|---|---|---|---|---|---|---|
| B0 | Flat ResNet-18, CE | `flat_baseline.py` | 88,1 | 100 | 61,9 | 97,6 | 86,9 | `results/flat_baseline_results.json` | text |
| B1 | Hierarchical ResNet-18, default (no oversampling, no curriculum) | `train_new_split.py` | 78,6 | 83,3 | 57,1 | 98,3 | 79,3 | `results/final_evaluation.json` | text |
| B2 | + validation-tuned thresholds (exp1) | `exp1_threshold_tuning.py` | 78,6 | 83,3 | 57,1 | 98,3 | 79,3 | `results/exp1_threshold_tuning.json` | text: tuning changed nothing (t2 = 0,6, t3 = 0,3) |
| B3 | Strong augmentation (exp2) | `exp2_*` | 88,1 | 16,7 | 42,9 | 96,7 | 61,1 | `COMPARISON_TABLE.md` (counts only; results file empty, checkpoint lost) | text, flagged "from counts" |
| B4 | Class weights (exp3) | `exp3_*` | 83,3 | 83,3 | 61,9 | 96,3 | 81,2 | same as B3 | text, flagged |
| B5 | EfficientNet-B0 + SE/spatial attention (exp4) | `exp4_*` | 83,3 | 33,3 | 23,8 | 95,4 | 59,0 | `results/exp4_efficientnet.json` | text |
| B6 | XGBoost meta-ensemble of B1, B3, B4, B5 (exp5) | `exp5_*` | 78,6 | 66,7 | 52,4 | 96,5 | 73,5 | `results/exp5_ensemble.json` | text. Validation BA 99,9 because the meta-learner was trained on validation, so only test counts. |
| B7 | Confidence routing between B1, B3, B4 (exp6) | `exp6_confidence_routing.py` | 0 | 0 | 0 | 5,2 | 1,3 | `results/exp6_confidence_routing.json` | **drop.** A class-index mismatch made peloids "intraclast" (328/460). |
| B8 | 4-phase staged training (exp7) | `exp7_staged_training.py` | 83,3 | 83,3 | 47,6 | 97,2 | 77,9 | `COMPARISON_TABLE.md` | text, flagged |
| B8′ | Same, retrained (`exp7_fresh`), ± TTA (exp9) | `exp9_tta.py` | 78,6 / 88,1 | 16,7 / 0 | 61,9 / 57,1 | 96,1 / 97,0 | 63,3 / 60,5 | `results/exp9_tta_results.json` | text. Same recipe, second run: broken ooid 5/6 → 1/6. **Direct evidence of run-to-run variance.** |
| B9 | Staged + 15× oversampling (exp8) | `exp8_heavy_oversample.py` | 88,1 | 83,3 | 76,2 | 97,8 | 86,4 | `COMPARISON_TABLE.md` | text, flagged |
| B10 | SupCon pretraining + fine-tuning (exp10) | `exp10_supcon_pretrain.py` | 90,5 | 66,7 | 76,2 | 94,8 | 82,0 | `COMPARISON_TABLE.md` | text, flagged |
| B11 | **Combined: staged + 15× + stage-wise focal + TTA (UBMK model)** | `exp_combined.py` | — | 83,3 | 71,4 | — | **83,5** | UBMK paper, `checkpoints/exp_combined` | text. The model is the UBMK paper's; use the paper's ablation (16,7 → 66,7 → 83,3). |
| B12 | 7 classes (incl. ostracod, bivalve, quartz), flat, ± TTA | `exp_all_classes_tta.py` | | | | | 69,6 / 69,6 | `results/all_classes_tta_results.json` (538 test grains) | ek |
| B13 | 7 classes, hierarchical, ± TTA | `exp_all_classes_hierarchical_tta.py` | | | | | 68,5 / 64,9 | `results/all_classes_hierarchical_tta_results.json` | ek. **Not** comparable with 4-class macro-F1 (the UBMK error). |
| B15 | `checkpoints/improved` | ? | | | | | 99,0 | origin unknown | **drop** (test leakage, see re-evaluation) |
| B14 | 5-fold CV (`train.py`, `cv_splits/`) | `train.py` | ? | | | | ? | no results file | **not**. Early setup, abandoned. |

\* BA computed from per-class recall (mean of the four recalls). Rows "flagged" come from count tables only; their checkpoint is lost.

### B re-evaluation (2026-12-01)

All surviving checkpoints were run through one script: `scripts/thesis_phase_b_eval.py`, output `results/thesis/phase_b_seed42.json`. Settings: CPU, seed-42 test set (529 grains), thresholds 0,5 / argmax, without and with 6-view TTA.

The checkpoint names map to the rows above as follows:
- `exp7_staged` → B8 (`exp7_staged_training.py`)
- `exp7_fresh` → B8′
- `exp8_fresh` → B9 (`exp8_heavy_oversample.py`)
- `exp_combined` → B11

| Checkpoint | TTA | BA | OA | Macro-F1 | Peloid | Ooid | Broken | Intraclast | Matches earlier source? |
|---|---|---|---|---|---|---|---|---|---|
| flat_baseline (B0) | no | 86,9 | 95,5 | 82,9 | 97,6 | 88,1 | 100 | 61,9 | yes (`flat_baseline_results.json`) |
| flat_baseline | yes | 85,3 | 96,4 | 83,5 | 98,3 | 92,9 | 83,3 | 66,7 | — |
| exp7_staged (B8) | no | 78,2 | 93,8 | 78,8 | 96,1 | 88,1 | 66,7 | 61,9 | **no:** `COMPARISON_TABLE` row gives 77,9 with other counts |
| exp7_staged | yes | 84,6 | 96,2 | 85,2 | 97,8 | 100 | 83,3 | 57,1 | — |
| exp7_fresh (B8′) | no | 63,3 | 92,4 | 62,4 | 96,1 | 78,6 | 16,7 | 61,9 | yes (`exp9_tta_results.json`) |
| exp7_fresh | yes | 60,5 | 93,6 | 57,7 | 97,0 | 88,1 | 0 | 57,1 | yes |
| exp8_fresh (B9) | no | 77,7 | 95,7 | 82,7 | 98,7 | 83,3 | 66,7 | 61,9 | **no:** `COMPARISON_TABLE` gives 86,4, so that came from a different, lost run |
| exp8_fresh | yes | 80,0 | 96,2 | 84,1 | 98,7 | 88,1 | 66,7 | 66,7 | — |
| exp_combined (B11, UBMK) | no | 79,3 | 90,7 | 69,0 | 93,5 | 73,8 | 83,3 | 66,7 | — |
| exp_combined | yes | **83,5** | **92,1** | 74,1 | 93,7 | 85,7 | 83,3 | 71,4 | yes (UBMK / CLAUDE.md: 83,5 / 92,1 / macro-F1 74,1) |
| improved | yes | 99,0 | 96,4 | 92,1 | 95,9 | 100 | 100 | 100 | **drop** (see below) |

**Decision for Ch. 5.2:**
- Where a checkpoint survives (B0, B8, B8′, B9, B11), use the re-evaluated numbers.
- B3–B6 and B10 have no checkpoint. They stay flagged as "from count tables".
- B8 and B9 show that the same recipe gives different numbers on different runs. Present that as part of the finding, not as noise to hide.

**`checkpoints/improved` is dropped.** The checkpoint says epoch 3 with validation BA 81,2. But on the seed-42 splits it scores train 89,3, val 91,9 and test 99,0. A test score above the train score means it was trained on a split that contained these test grains. No script or commit explains where it came from (file dated 2026-04-18). It is never reported.

## Phase C — Confirmation over 10 repeated splits

| # | Experiment | Splits | Main result | Source | Use |
|---|---|---|---|---|---|
| C1 | Flat CE vs hierarchical (B11 recipe) + TTA | seed 000–009 | 72,8 ± 8,0 vs 75,5 ± 6,0 | `results/repeated_comparison/` | text. The seed-42 flat advantage (86,9) disappears. |
| C2 | Hybrid gate: 8 gate × subtree combinations (discovery) | 000–009 | best: hier gate + flat subtree 79,3 (p = 0,018); oracle ceiling 86,4 | `results/hybrid_gate/summary.json` | text, labelled discovery |
| C3 | Hybrid gate, pre-registered replication | 010–019 | +1,61 pp, 6/10, p = 0,176, **not confirmed** | `results/hybrid_gate/replication.json`, `PREREGISTRATION.md` | text + Ek-C |
| C4 | Non-peloid specialist (3 classes) | 000–009 | 78,7, no gain | `results/hybrid_gate/specialist_summary.json` | text (short) |
| C5 | E0: MPS reproducibility, seed 42 | seed 42 | hier 84,4 / 83,5 (two runs, no TTA); flat 79,2 (paper 86,9) | `results/r1/e0/` | text: run variance ±2 BA, flat seed-42 not reproducible |
| C6 | E2: tuned thresholds | 000–009 | 76,2 → 79,0, p = 0,049; unstable; seed 42: 83,5 → 75,5 | IEEE Table "thresholds", `results/r1/e2` | text |
| C7 | E3: flat CE, wCE, focal, CE+OS, focal+OS, SMOTE; hierarchical wCE | 000–009 | wCE 80,5; hier-wCE 80,7; paper recipe 76,2 | IEEE Table "baselines", `results/r1/e3` | text |
| C8 | E4: oversampling K = 1…30, natural and fixed epoch length | 000–009 | no trend (73,9–79,2) | IEEE Table "oversampling", `results/r1/e4` | text |
| C9 | E5: curriculum, joint training, leave-one-phase-out | 000–009 | joint 78,2 vs 74,6, 8/10, p = 0,064 | IEEE Table "curriculum", `results/r1/e5` | text |
| C10 | E6: Grad-CAM | seed 42 / final | no consistent pattern | `results/r1/e6` | text |
| C11 | E8: whole-grain vs centroid patches | 000–009 | +3,0–3,4 BA (p = 0,027 / 0,037) | IEEE Table "patches", `results/r1/e8` | text |

## Phase D — Final evaluation, pre-registered (E9)

| # | Experiment | Splits | Result | Source | Use |
|---|---|---|---|---|---|
| D1 | Final model vs paper recipe vs flat models | 020–029 (unseen) | **80,3 ± 5,7** vs 75,0 ± 6,3 (p = 0,002); flat wCE 79,8 (p = 0,62) | `results/r1/e9/`, `PREREGISTRATION.md`, IEEE Table "final" | text |
| D2 | Confusion matrix, PR/AP, broken-ooid spread | 020–029 | P→I 32 per split; AP 1,00 / 0,93 / 0,66 / 0,64 | IEEE | text |
| D3 | Error analysis by resolution and size; Grad-CAM; misclassified examples | 020–029 | P→I 2,0 % at 0,28 px/µm vs 44,5 % at 1,54 px/µm | IEEE Table "errors", `results/r1/final/` | text |

## Lessons the thesis text can draw from this inventory

1. The same recipe on the same split can move from 5/6 to 1/6 broken ooids (B8 vs B8′; also C5). Single runs on 6 test grains cannot rank methods.
2. The pilot cascade (46 %) and the hybrid gate (C2–C4) both point to stage 1, the peloid gate, as the bottleneck.
3. Two pre-registered tests (C3, D1): one failed and one held. Showing both is the strongest evidence that the evaluation is honest.
4. Ideas that looked good once and did not survive repeated splits: oversampling factor, focal loss, curriculum, tuned thresholds, the flat-baseline advantage.
5. Results that survived: class weighting, whole-grain cropping, and hierarchy ≈ flat.
