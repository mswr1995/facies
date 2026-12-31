# Experiment inventory (audit 2026-12-01)

Historical research records and source locations. A–D and B0–B15 are archive identifiers only. See [the thesis plan](TEZ_PLANI.md) for scope and [AGENTS.md](AGENTS.md) for writing guidance. Check the original records before quoting a number.

**Split check.** The seed-42 split files in `data/processed/` match the test-label order in `results/exp9_tta_results.json` (529 grains). This check alone does not establish the split used by every archived run.

## Phase A — Ön çalışma (SAM, Random Forest ve XGBoost)

Kaynaklar komşu proje klasöründedir ('../faciesnet/'). Tezde ön çalışma, ana deneylerde neden uzman çizimlerinin kullanıldığını açıklar. Şekil 5.1 nitel bir karşılaştırmadır.

- **Random Forest ve SAM.** 03_sam_balanced_classifier.ipynb dosyasındaki kayıtlar, sınıflandırıcının uzman çizimlerinden çıkarılan 54 öznitelikle eğitildiğini gösterir. 04_sam_integration.ipynb dosyasında bu model, SAM (ViT-B) ile belirlenen bölgelere uygulanmıştır. Şekil 5.1'in orta paneli, GN10-ES0086 görüntüsünde alanı 300 pikselden küçük maskeler elendikten sonra kalan sınırları gösterir (hücre 16). Bu panel sınıflandırma öncesine aittir.
- **XGBoost.** Ayrı deneylere ilişkin notlar FINDINGS.md dosyasında, uygulama src/xgb_classifier.py dosyasındadır. Notlarda geçen dokuz mikrograftaki 491 örneğin SAM maskeleri olduğu doğrulanamamıştır. Mevcut data/processed/coco/test_set.json dosyasında üç mikrografa ait 578 uzman etiketi vardır. Bu kayıtlar aynı deneye bağlanamadığından tezde XGBoost denemelerine kısaca değinilmiş, sayısal sonuçlara ve eğitim ayarlarına yer verilmemiştir.

## Phase B — Exploration, seed-42 split, single run each

The test set was looked at repeatedly, so every number here is exploratory.

| # | Experiment | Script | Ooid | Broken | Intraclast | Peloid | BA* | Source | Record notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | Flat ResNet-18, CE | `flat_baseline.py` | 88,1 | 100 | 61,9 | 97,6 | 86,9 | `results/flat_baseline_results.json` |  |
| B1 | Hierarchical ResNet-18, default (no oversampling, no curriculum) | `train_new_split.py` | 78,6 | 83,3 | 57,1 | 98,3 | 79,3 | `results/final_evaluation.json` |  |
| B2 | + validation-tuned thresholds (exp1) | `exp1_threshold_tuning.py` | 78,6 | 83,3 | 57,1 | 98,3 | 79,3 | `results/exp1_threshold_tuning.json` | tuning changed nothing (t2 = 0,6, t3 = 0,3) |
| B3 | Strong augmentation (exp2) | `exp2_*` | 88,1 | 16,7 | 42,9 | 96,7 | 61,1 | `COMPARISON_TABLE.md` (counts only; results file empty, checkpoint lost) |  |
| B4 | Class weights (exp3) | `exp3_*` | 83,3 | 83,3 | 61,9 | 96,3 | 81,2 | same as B3 |  |
| B5 | EfficientNet-B0 + SE/spatial attention (exp4) | `exp4_*` | 83,3 | 33,3 | 23,8 | 95,4 | 59,0 | `results/exp4_efficientnet.json` |  |
| B6 | XGBoost meta-ensemble of B1, B3, B4, B5 (exp5) | `exp5_*` | 78,6 | 66,7 | 52,4 | 96,5 | 73,5 | `results/exp5_ensemble.json` | Validation BA 99,9 because the meta-learner was trained on validation, so only test counts. |
| B7 | Confidence routing between B1, B3, B4 (exp6) | `exp6_confidence_routing.py` | 0 | 0 | 0 | 5,2 | 1,3 | `results/exp6_confidence_routing.json` | **Invalid.** A class-index mismatch made peloids "intraclast" (328/460). |
| B8 | 4-phase staged training (exp7) | `exp7_staged_training.py` | 83,3 | 83,3 | 47,6 | 97,2 | 77,9 | `COMPARISON_TABLE.md` |  |
| B8′ | Same, retrained (`exp7_fresh`), ± TTA (exp9) | `exp9_tta.py` | 78,6 / 88,1 | 16,7 / 0 | 61,9 / 57,1 | 96,1 / 97,0 | 63,3 / 60,5 | `results/exp9_tta_results.json` | Second run, 1/6 without TTA. See re-evaluation below. |
| B9 | Staged + 15× oversampling (exp8) | `exp8_heavy_oversample.py` | 88,1 | 83,3 | 76,2 | 97,8 | 86,4 | `COMPARISON_TABLE.md` |  |
| B10 | SupCon pretraining + fine-tuning (exp10) | `exp10_supcon_pretrain.py` | 90,5 | 66,7 | 76,2 | 94,8 | 82,0 | `COMPARISON_TABLE.md` |  |
| B11 | **Combined: staged + 15× + stage-wise focal + TTA (UBMK model)** | `exp_combined.py` | — | 83,3 | 71,4 | — | **83,5** | UBMK paper, `checkpoints/exp_combined` | UBMK reports the ablation (16,7 → 66,7 → 83,3). |
| B12 | 7 classes (incl. ostracod, bivalve, quartz), flat, ± TTA | `exp_all_classes_tta.py` |  |  |  |  | 69,6 / 69,6 | `results/all_classes_tta_results.json` (538 test grains) |  |
| B13 | 7 classes, hierarchical, ± TTA | `exp_all_classes_hierarchical_tta.py` |  |  |  |  | 68,5 / 64,9 | `results/all_classes_hierarchical_tta_results.json` | **Not** comparable with 4-class macro-F1 (the UBMK error). |
| B15 | `checkpoints/improved` | ? |  |  |  |  | 99,0 | origin unknown | excluded (unverified training split, see re-evaluation) |
| B14 | 5-fold CV (`train.py`, `cv_splits/`) | `train.py` | ? |  |  |  | ? | no results file | Early setup, abandoned. |

\* BA computed from per-class recall (mean of the four recalls). Some original results are available only as count tables. See re-evaluation below.

### B re-evaluation (2026-12-01)

All surviving checkpoints were run through one script: `scripts/thesis_phase_b_eval.py`, output `results/thesis/phase_b_seed42.json`. Settings: CPU, seed-42 test set (529 grains), thresholds 0,5 / argmax, without and with 6-view TTA.

The checkpoint names map to the rows above as follows:
- `exp7_staged` → B8 (`exp7_staged_training.py`)
- `exp7_fresh` → B8′
- `exp8_fresh` → B9 (`exp8_heavy_oversample.py`)
- `exp_combined` → B11

| Checkpoint | TTA | BA | OA | Macro-F1 | Peloid | Ooid | Broken | Intraclast | Matches earlier source? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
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
| improved | yes | 99,0 | 96,4 | 92,1 | 95,9 | 100 | 100 | 100 | **Excluded** (see below) |

**Provenance.** B8 and B9 disagree with the older count tables. The surviving checkpoints above are separately identified re-evaluations. B8 and B8′ without TTA give 4/6 and 1/6 broken ooids respectively. B3–B6 and B10 lack surviving checkpoints. Script defaults do not verify historical run settings.

**Excluded checkpoint.** `checkpoints/improved` records epoch 3 and validation BA 81,2. Re-evaluation on seed 42 gives train 89,3, validation 91,9 and test 99,0. Its training split is unverified. These scores alone do not prove leakage.

## Phase C — Development comparisons and related checks

| # | Experiment | Splits | Main result | Source |
|---|---|---|---|---|
| C1 | Flat CE vs hierarchical (B11 recipe) + TTA | seed 000–009 | 72,8 ± 8,0 vs 75,5 ± 6,0 | `results/repeated_comparison/` |
| C2 | Hybrid gate: 8 gate × subtree combinations (discovery) | 000–009 | best: hier gate + flat subtree 79,3 (p = 0,018); oracle ceiling 86,4 | `results/hybrid_gate/summary.json` |
| C3 | Hybrid gate, pre-registered replication | 010–019 | +1,61 pp, 6/10, p = 0,176, **not confirmed** | `results/hybrid_gate/replication.json`, `PREREGISTRATION.md` |
| C4 | Non-peloid specialist (3 classes) | 000–009 | 78,7, no gain | `results/hybrid_gate/specialist_summary.json` |
| C5 | E0: MPS reproducibility, seed 42 | seed 42 | hier 84,4 / 83,5 (two runs, no TTA); flat 79,2 (paper 86,9) | `results/r1/e0/` |
| C6 | E2: tuned thresholds | 000–009 | 76,2 → 79,0, p = 0,049; unstable; seed 42: 83,5 → 75,5 | IEEE Table "thresholds", `results/r1/e2` |
| C7 | E3: flat CE, wCE, focal, CE+OS, focal+OS, SMOTE; hierarchical wCE | 000–009 | wCE 80,5; hier-wCE 80,7; paper recipe 76,2 | IEEE Table "baselines", `results/r1/e3` |
| C8 | E4: oversampling K = 1…30, natural and fixed epoch length | 000–009 | no trend (73,9–79,2) | IEEE Table "oversampling", `results/r1/e4` |
| C9 | E5: curriculum, joint training, leave-one-phase-out | 000–009 | joint 78,2 vs 74,6, 8/10, p = 0,064 | IEEE Table "curriculum", `results/r1/e5` |
| C10 | E6: Grad-CAM | seed 42 / final | no consistent pattern | `results/r1/e6` |
| C11 | E8: whole-grain vs centroid patches | 000–009 | +3,0–3,4 BA (p = 0,027 / 0,037) | IEEE Table "patches", `results/r1/e8` |

## Phase D — Final evaluation, pre-registered (E9)

| # | Experiment | Splits | Result | Source |
|---|---|---|---|---|
| D1 | Final model vs paper recipe vs flat models | 020–029 (unseen) | **80,3 ± 5,7** vs 75,0 ± 6,3 (p = 0,002); flat wCE 79,8 (p = 0,62) | `results/r1/e9/`, `PREREGISTRATION.md`, IEEE Table "final" |
| D2 | Confusion matrix, PR/AP, broken-ooid spread | 020–029 | P→I 32 per split; AP 1,00 / 0,93 / 0,66 / 0,64 | IEEE |
| D3 | Error analysis by resolution and size; Grad-CAM; misclassified examples | 020–029 | P→I 2,0 % at 0,28 px/µm vs 44,5 % at 1,54 px/µm | IEEE Table "errors", `results/r1/final/` |
