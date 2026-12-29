# FaciesNet — Project Context for Claude

## Thesis work

For work on the Turkish thesis, including its generators, read [Thesis/AGENTS.md](Thesis/AGENTS.md) and [Thesis/TEZ_PLANI.md](Thesis/TEZ_PLANI.md). These supersede older thesis notes and saved project memory. The journal workflow, pilot description, training settings and results below are historical article context only. Do not apply them to the thesis.

## What this project is

Scientific paper submission (Computers & Geosciences → moved to **Earth Science Informatics**, Springer) on automated carbonate microfacies grain classification using hierarchical deep learning. First author: Musawer Muradi (Kocaeli University, CS dept). Co-authors: Arnaud Gallois (geology, data/annotation) and Alev Mutlu (CS, review).

## Active working file — Overleaf is the master

The journal draft lives on **Overleaf**: https://www.overleaf.com/project/69ef729ba73e337cbbcb8f83 (main file `245112075_v2.tex`, bib `references.bib`). Co-authors edit there. The old local `article/` folder was deleted (2026-10-15).

- **No permanent local copy.** When local work is needed, the user downloads the project zip (Overleaf menu → Download → Source) into `mode___title/`. Treat it as a read-only snapshot; it goes stale as soon as co-authors edit.
- **All edits go into Overleaf as tracked suggestions** (editor mode "Reviewing"), so Alev and Arnaud can accept/reject. Never accept/reject others' suggestions or resolve their comments.
- **Pending suggestions are compiled into the PDF and included in the downloaded zip** as if accepted — a local diff cannot tell pending from accepted text.
- File uploads (figures) cannot be tracked; they only appear in Overleaf History.

LaTeX class: `cas-dc` (Elsevier CAS double-column). Overleaf compiles with pdflatex. Locally `pdflatex` is not installed — use `tectonic` (XeTeX; a curly apostrophe triggers a missing-glyph warning that pdflatex does not).  
Current state (2026-10-15): **0 errors, 3 non-critical warnings** (hyperref empty anchor, float specifier, BibTeX empty pages on `loshchilov2019adamw`).

### v3 (`245112075_v3.tex`, created 2026-10-19)

Separate Overleaf file implementing Alev's request ("present the best scores, then a new subsection 'Ablation experiments' with the other results"). Built from the downloaded v2 text, so it contains **all pending suggestions of v2 as accepted** (Arnaud's 39 + ours); its Overleaf history starts at upload. v2 is still the main document.

- Results reordered: 4.1 Performance of the Full Model (new opening paragraph incl. per-class precision 98.6/73.5/55.6/44.1), 4.2 Ablation Experiments, 4.3 Comparison with Baselines (10 repeated splits moved here from §5.2).
- Also in v3: abstract opening restored; Fig. 1 with scale bars (`figs/1{a,b,c}_scale.png`, 500 µm / 50 µm; script `scripts/generate_fig1_panels.py`); new title copied from v2; signpost-sentence deletions.
- Fixed in **both v2 and v3** (tracked): unescaped `%` in contribution 4; Stage 3 = P(Intact) and α=0.75 applies to intact ooids (verified by re-running the checkpoint: only p1>0.5 peloid / p2<0.5 intraclast / p3>0.5 intact reproduces the paper's confusion matrix); "calibrated to local imbalance" → "set separately for each head"; Wilson CIs corrected (6/6: 61–100%, 5/6: 44–97%); architecture figure Stage 2 arrows were swapped → `figs/architecture_corrected.pdf` (source `scripts/architecture_corrected.tex`); training-curve figure moved to Methods (figure order); Fig. 1 (a,b) no longer stretched; Phase 3 states backbone keeps training; TTA equation averages logits.
- Review page with all changes/problems: https://claude.ai/artifact/UiNnBPzxaLEVTDdhh3buLw
- Still open: P5–P8 (claims stronger than evidence; peloid→intraclast explanation cites wrong cause), abstract ~340 words, Springer template/declarations unverified. Leakage limitation stays commented out (user decision). Conclusion TTA/intraclast sentence kept (user decision).

## Paper structure (6 sections)

1. Introduction — XGBoost pilot mentioned, aims/contributions stated
2. Related Work — neutral tone, no "our approach" language
3. Materials & Methods — geological setting, grain definitions, dataset, architecture, training
4. Results — ablation table + confusion matrix + PR curves
5. Discussion — role of each component, flat baseline caveat, t-SNE, Peloid–Intraclast confusion (§5.4 has placeholder — waiting on Arnaud), limitations
6. Conclusion

## Dataset

- **2,642 grains** from **18 PPL micrographs** of **9 thin sections** (Mupe Member, Purbeck Limestone Group, late Jurassic–early Cretaceous, Dorset, UK)
- Annotated in LabelMe by Arnaud Gallois (single annotator)
- Raw images + JSON annotations: `data/raw/`
- Processed patches (96×96 px, masked): `data/processed/patches/`
- Metadata: `data/processed/grain_metadata.json`
- Split files: `data/processed/train_split.json`, `val_split.json`, `test_split.json`

### Class distribution

| Class       | Count | %    |
|-------------|-------|------|
| Peloid      | 2,300 | 87.1 |
| Ooid        | 210   | 7.9  |
| Intraclast  | 103   | 3.9  |
| Broken ooid | 29    | 1.1  |
| **Total**   | **2,642** | |
| Excluded (ostracod/bivalve/quartz) | 45 | — |

Split: 60/20/20 stratified random, seed 42. Test set = 529 grains (Peloid 460, Ooid 42, Intraclast 21, Broken ooid 6).

## Model

**Hierarchical ResNet-18** — shared backbone (512-dim features) + 3 independent binary MLP heads:

| Stage | Decision | α (Focal Loss) |
|-------|----------|----------------|
| 1 | Peloid vs Non-Peloid | 0.25 |
| 2 | Ooid-like vs Intraclast | 0.50 |
| 3 | Intact vs Broken Ooid | 0.75 |

All heads: γ=2.0. MLP per head: Linear(512→128) → ReLU → Dropout(0.3) → Linear(128→1).

**Training:** 4-phase staged curriculum, 50 epochs total:
- Phase 1 (ep 1–10): frozen backbone, all heads
- Phase 2 (ep 11–25): backbone + Head 1
- Phase 3 (ep 26–40): Heads 2+3 only (best checkpoint selected here)
- Phase 4 (ep 41–50): full fine-tune

**Oversampling:** 15× for broken ooids per batch.  
**Inference-time augmentation (ITA):** 6 geometric orientations, predictions averaged.  
**Checkpoint:** `checkpoints/exp_combined/best_model.pth`

## Key results (test set, 529 grains)

| Model | BA | OA |
|-------|----|----|
| Flat ResNet-18 baseline | 86.9% | 95.5% |
| **Full hierarchical model** | **83.5%** | **92.1%** |

Flat baseline advantage is unreliable (6 broken ooid test instances). Hierarchical model intraclast recall: 71.4% vs 61.9%.

Ablation broken ooid recall: base 16.7% → +oversampling 66.7% → +curriculum 83.3%.

## Figures

| File | Figure | Content |
|------|--------|---------|
| `figs/fig1_pipeline.pdf` | Fig 1 | Pipeline: raw micrograph → annotation overlay → masked patches |
| `figs/fig2_sample_patches.pdf` | Fig 2 | 4×3 grain patch grid, A/B/C/D row labels |
| `figs/fig3_training_curve.pdf` | Fig 3 | Val BA across 50 epochs, 4-phase regions |
| `figs/fig4_pr_curves.pdf` | Fig 4 | Per-class PR curves (2×2 grid) |
| `figs/fig5_tsne.pdf` | Fig 5 | t-SNE of 512-dim backbone features |
| `figs/fig6_misclassifications.pdf` | Fig 6 | Peloid↔Intraclast confusion examples |

Scripts to regenerate: `scripts/generate_figures.py` (needs model checkpoint), `scripts/generate_pipeline_figure.py` (no model needed).

## Prior pilot study (SAM + XGBoost)

Published: `muradi2024faciesnet` — Kocaeli Üniversitesi Fen Bilimleri Dergisi (Turkish), same 3 authors.

Pipeline: SAM zero-shot segmentation → 65 hand-crafted features (12 morphological + 40 LBP/GLCM texture + 13 colorimetric) → Focal Loss XGBoost ensemble (5 models, soft voting, α=0.25, γ=2.0).

Results: 80.9% BA, ooid precision 48.7%, intraclast precision 24.7%. Failure of hand-crafted features to capture diagenetic texture motivated the deep learning shift.

Code: `/Users/mswr/dev/faciesnet/` — key files: `src/sam_integration.py`, `src/xgb_classifier.py`, `src/hybrid_classifier.py`, `FINDINGS.md`.

Mentioned in: Introduction (§1) as "an initial approach" — no self-citation. `kirillov2023sam` (SAM) added to `references.bib`. Do NOT cite the Turkish paper.

## References

`references.bib` (on Overleaf) — key entries added this revision:
- `dunham1962`, `embry1971`, `bathurst1971` — carbonate classification classics
- `gallois2016` — Arnaud's PhD thesis (data source)
- `gallois2018` — Arnaud's Facies journal paper (data source)

## Pending items (as of 2026-10-15)

1. **Alev** — restore a short abstract opening (problem + dataset: 2,642 grains, 18 micrographs, Mupe Member, 87.1% vs 1.1%). Alev's edits removed the first abstract paragraph; abstract now starts "The network architecture follows…". User texted Alev.
2. **Alev** — Springer Declarations for Earth Science Informatics: Funding, Competing interests, Ethics. (Data availability already added.)
3. **Arnaud's 39 pending tracked suggestions from 4 June** in the main tex — never accepted/rejected. Someone must review them.
4. **Our 17 tracked suggestions (15 Oct)** await co-author accept/reject: `\citep` fix on Bathurst/Flügel, 10-repeated-splits paragraph, fixed-threshold limitation, Folk 1959 + 3 new citations (+bib), Fig. 2 with 50 μm scale bars (`figs/fig2_sample_patches.png`), Data availability, wording/spelling fixes.
5. Supplementary materials — 18 micrographs with LabelMe + model overlays (needs model inference run).

Scale bars: done for Fig. 2 (50 μm, from `scripts/generate_figures.py`).

## UBMK conference paper (submitted, finished — do not edit)

Source: `Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images/ubmk.tex`. Same model and same seed-42 results as the journal. Its only new result (10 repeated splits: flat 72.83 ± 7.96 vs hierarchical + TTA 75.51 ± 6.00 BA) has been ported to the journal.

**Do not reuse from UBMK — these are errors:**
- Macro-F1 "flat 58.95 vs hierarchical 60.49" — both come from 7-class `results/all_classes_*` runs, not the 4-class models. True seed-42 4-class macro-F1: flat 82.93, hierarchical 74.11.
- Confusion matrix figure (`figs/confusion_matrix_reviewed_no_title.png`) and text "33 peloids → intraclast, 4 intraclast → peloid" — figure covers 546 grains / 4 broken ooids (different split). Journal's 18/3 matches the final 529-grain model.

## Review materials

- `mode___title (1)_Arnaud_comments.pdf` — Arnaud's annotated PDF (17 pages)
- `Text to add from Arnaud.docx` — Arnaud's geological content (grain definitions, geological setting, sample table)

Both have been incorporated into v2.tex. No longer on disk; recover from git with `git show c583dd5:"article/review/<file>"`. Paper figures last committed under `article/figs/` (HEAD); current versions are on Overleaf.

## Language rules

- No AI-sounding phrasing (no "it is worth noting", "in conclusion", "leveraging")
- No "our approach" / "we propose" in Related Work — neutral descriptions only
- Grain size units in μm (not mm) for microscopic grains
- Single annotator = Arnaud Gallois (A.G.)
