# Thesis plan (draft 2, 2026-12-01)

KOÜ FBE master's thesis, written in Turkish with the `kouftez` template in this folder. It is written in local git and moved to Overleaf later.

- **Advisor:** Alev Mutlu. **Second advisor:** Arnaud Gallois.
- **Final numbers:** the IEEE Access R1 manuscript (`MusawerIeeeAccess_R1/`). It is frozen and will not change, so no chapter waits on the review.
- **Personal publication:** UBMK only (`muradi2026ubmk`). The pilot study is not published, so it appears as the thesis's own work, without a citation.

## 1. Guiding idea: one research path, not three papers

The thesis presents *all* the experiments as one steady research path. They are organised by evidence level, not by paper:

| Phase | Protocol | Role | Experiments |
|---|---|---|---|
| **A. Pilot** | image-level split | define the problem | SAM segmentation, 65 handcrafted features, focal-loss XGBoost ensemble → 80.9 % BA |
| **B. Exploration** | single split | generate hypotheses | flat CNN baseline; augmentation (exp2); class weighting (exp3); EfficientNet (exp4); ensemble (exp5); confidence routing (exp6); staged training (exp7); heavy oversampling (exp8); TTA (exp9); SupCon pretraining (exp10); thresholds (exp1); 7-class extension; combined hierarchical model (= UBMK, 83.5 % BA) |
| **C. Confirmation** | 10 repeated splits, paired Wilcoxon | test the hypotheses | flat vs hierarchical (72.8 vs 75.5); hybrid gate; R1 E2–E9: thresholds, imbalance baselines, SMOTE, oversampling factor K, curriculum ablation, whole-grain patches, class-weighted BCE |
| **D. Final evaluation** | 10 *unseen* splits, run once | final result | final model 80.3 ± 5.7 % BA; confusion matrix, PR curves, Grad-CAM, resolution and size error analysis |

The hybrid gate study used its own pre-registered set of 10 fresh splits. In phase C it is reported as discovery, then pre-registered replication, which failed.

**Main message:** on a small, imbalanced petrographic dataset, effects seen on one split often vanish over repeated splits. What lasts is the class-weighted loss and cropping around the whole grain. The hierarchy keeps its value for interpretation, not for accuracy. Research done this way, from exploration to confirmation to one held-out evaluation, is what makes the thesis more solid than each paper alone.

**Healthy-research rules used throughout the text:**
- Phase B numbers are always called *exploratory, single split*. They are never compared directly with phase D numbers.
- Every phase-B finding is either re-tested in phase C, or marked "not re-tested".
- Negative and failed results are reported plainly: focal loss, curriculum, oversampling factor, the hybrid gate replication, EfficientNet, the ensemble.
- Selection on the test set is named wherever it happened: the hybrid discovery and the exploratory runs.

## 2. Chapter outline

Page targets are rough, about 100–120 pages in total.

### Front matter (`onkisim/`)
Önsöz (preface), abbreviations and symbols, Özet and Abstract (≤ 250 words each, ≤ 5 keywords, no formulas or italics). The front matter is written last.

### 1. GİRİŞ (Introduction) — about 6 p.
1.1 Carbonate petrography and grain identification; micritisation

1.2 Why it is hard: morphological similarity, little data, 87.1 % vs 1.1 % imbalance

1.3 Aim of the thesis and research questions:
- RQ1 Can all four grain types be recognised, including the rarest?
- RQ2 Which design choices (architecture, loss, sampling, schedule, cropping, thresholds) actually matter?
- RQ3 Where do the remaining errors come from?

1.4 Contributions

1.5 Publication from the thesis (UBMK)

1.6 Organisation of the thesis

### 2. GENEL BİLGİLER (Background theory) — about 22 p.
2.1 Carbonate petrography:
- thin sections, PPL
- grain types: peloid, ooid, intraclast, broken ooid, plus the excluded grains
- micritisation
- the Folk, Dunham and Embry–Klovan classifications

2.2 Machine learning basics: supervised learning, train/validation/test, overfitting, gradient-boosted trees (for the pilot)

2.3 Image segmentation and handcrafted features: SAM, LBP, GLCM, morphological and colour features (for the pilot)

2.4 CNNs: convolution, ResNet, EfficientNet, transfer learning

2.5 Loss functions: CE, BCE, class-weighted, focal, supervised contrastive (SupCon)

2.6 Class-imbalance methods: re-weighting, oversampling, SMOTE, thresholds and logit adjustment, curriculum learning, ensembles

2.7 Hierarchical classification

2.8 TTA

2.9 Grad-CAM

2.10 Evaluation:
- confusion matrix, BA, OA, precision/recall, macro-F1, PR/AP
- Wilson CI
- paired Wilcoxon test, multiple comparisons
- repeated splits, pre-registration

### 3. LİTERATÜR TARAMASI (Literature review) — about 12 p.
The outline is provisional; headings will settle while writing. Remote sensing dropped everywhere (advisor, 2026-12-01).
Based on IEEE `_background.tex` + `literature_r1.md`, expanded.

3.1 Automated carbonate and rock petrography

3.2 Deep learning on geological imagery and the small-data problem

3.3 Hierarchical classification

3.4 Class imbalance in deep learning

3.5 Reproducibility and evaluation in small datasets: single split vs repeated splits

3.6 Summary table and the gap this thesis fills

### 4. MALZEME VE YÖNTEM (Materials and methods) — about 25 p.
4.1 Geological setting and samples: Mupe Member, 9 thin sections, 18 micrographs, sample table from Arnaud's docx

4.2 Annotation and dataset: LabelMe, single expert, class distribution, resolutions 0.28–1.54 px/µm

4.3 Patch extraction: masking; centroid vs whole grain

4.4 Evaluation protocols for phases A–D: seed-42 split, 10 development splits, 10 hybrid-replication splits, 10 final splits; checkpoint selection on validation

4.5 Pilot pipeline: SAM, features, XGBoost

4.6 Flat CNN models: ResNet-18, EfficientNet

4.7 Hierarchical model: three-stage decomposition, heads, architecture figure

4.8 Training strategies:
- class-weighted BCE/CE
- focal loss
- batch oversampling (K)
- the four-phase curriculum
- SupCon pretraining
- augmentation variants

4.9 Inference: TTA, thresholds (fixed, tuned), confidence routing, ensemble, hybrid gate combinations

4.10 SMOTE baseline; 7-class extension

4.11 Grad-CAM and error analysis setup

4.12 Implementation: PyTorch, M4/MPS non-determinism, hyperparameters

4.13 Metrics and statistical tests

### 5. BULGULAR VE TARTIŞMA (Results and discussion) — about 35 p.
5.1 Phase A: pilot results, and why handcrafted features fall short

5.2 Phase B: exploratory single-split experiments
- One summary table of all the exp runs plus the combined model (UBMK 83.5 %)
- The hypotheses they suggested

5.3 Phase C: confirmation over 10 splits
- 5.3.1 Flat vs hierarchical
- 5.3.2 Imbalance baselines (CE, wCE, focal, oversampling, SMOTE)
- 5.3.3 Oversampling factor K
- 5.3.4 Curriculum ablation
- 5.3.5 Decision thresholds
- 5.3.6 Whole-grain vs centroid patches
- 5.3.7 Hybrid gate: discovery, replication, and why stage 1 is the bottleneck

5.4 Phase D: the final model on unseen splits (main table, confusion matrix, PR curves); broken-ooid uncertainty

5.5 Error analysis: resolution, grain size, Grad-CAM, misclassified examples

5.6 Discussion
- 5.6.1 Which phase-B findings held and which did not: a table of hypothesis → verdict
- 5.6.2 Hierarchical vs flat
- 5.6.3 The peloid–intraclast confusion and its geological interpretation
- 5.6.4 Comparison with published studies

5.7 Limitations

### 6. SONUÇLAR VE ÖNERİLER (Conclusions and recommendations) — about 5 p.
Answers to RQ1–3, plus the six future steps:
- other formations
- a common physical scale
- more broken ooids
- synthetic grains
- automatic segmentation
- logit adjustment

### Appendices (`ekler/`)
- **Ek-A** Per-split results for all 10-split experiments
- **Ek-B** Hyperparameter and augmentation tables
- **Ek-C** Hybrid gate pre-registration and the full configuration table
- **Ek-D** The 18 micrographs with annotation overlays

## 3. Rules for numbers

- Aligned with the IEEE final (checked 2026-12-01). No t-SNE (not in IEEE). Use the name TTA, and mention the IEEE wording "inference-time augmentation" once.

- **Scope = the article, not the review.** The thesis follows the content of the IEEE article. Material written only to answer reviewers (remote sensing, R1.x response wording) stays out.

- Phase D and R1 numbers come only from `MusawerIeeeAccess_R1/` or `results/r1/`.
- Phase B and C numbers come from `results/` files and are checked in the audit (step 1 below).
- **Never reuse these UBMK errors:**
  - the macro-F1 "58.95 vs 60.49" (from 7-class runs)
  - the 546-grain confusion-matrix figure
- The hybrid gate's 79.32 appears only as a discovery-phase number, next to the failed replication (+1.61 pp, p = 0.176).
- Use a decimal comma throughout (80,3 %). Tables and figures are generated with commas.
- Standard deviation uses ddof = 1, as in the IEEE paper. Note this where older scripts used ddof = 0.

## 4. Terminology (keep English ML terms; do not over-translate)

| Use in the text | Not this |
|---|---|
| CNN, ResNet, EfficientNet | evrişimli sinir ağları |
| segmentasyon (SAM), hand-crafted öznitelik | görüntü bölütleme, el yapımı öznitelik |
| patch, whole-grain / centroid patch | yama, tüm-tane / merkez yaması |
| flat model / hiyerarşik model | düz model |
| oversampling, curriculum learning | aşırı örnekleme, müfredat öğrenme |
| Test-Time Augmentation (TTA) | çıkarım zamanı veri artırma |
| focal loss, class-weighted loss | odak kaybı, sınıf ağırlıklı kayıp |
| hybrid gate | hibrit kapı |
| repeated split, exploratory, inference, annotation, threshold | tekrarlı bölme, keşif, çıkarım, etiketleme, eşik |
| balanced accuracy (BA), overall accuracy (OA), macro-F1 | dengeli doğruluk, genel doğruluk |

These stay Turkish:
- Common words: derin öğrenme, veri seti, kayıp fonksiyonu, sınıf dengesizliği, hiyerarşik.
- Geology: peloid, ooid, intraklast, kırık ooid, mikritleşme, ince kesit.

On first use, add the English term or abbreviation in parentheses. Every abbreviation goes into the abbreviations list.

## 5. Work order

1. **Experiment audit.** For every experiment in phases A–C, record:
   - script, split, checkpoint and results file
   - BA and per-class recall
   - the verdict: in the text, in the appendix, or dropped as a broken run

   Specific checks:
   - which split `new_split_v2` was, and whether it is the same as seed 42
   - whether exp10 (SupCon) and the attention modules ever produced results
   - exp6 shows 3.6 % accuracy, so it is probably a broken run
   - the pilot numbers in `../faciesnet/FINDINGS.md`

   Output: `Thesis/DENEY_ENVANTERI.md`, the source table for 5.1–5.3.
2. **Setup.**
   - Fill in `tez.tex`: English title for now, advisor and second advisor in the jury lines.
   - Merge the bib: IEEE + UBMK + pilot + textbooks.
   - Run the tectonic compile check.
   - `git add Thesis/`.
3. **Ch. 4** Malzeme ve Yöntem.
4. **Ch. 5** Bulgular ve Tartışma (numbers are final, so no waiting).
5. **Ch. 2** Genel Bilgiler and **Ch. 3** Literatür Taraması.
6. Turkish figures: regenerate the plots with TR labels and decimal commas.
7. **Ch. 1** Giriş and **Ch. 6** Sonuçlar.
8. Özet/Abstract, Önsöz, abbreviations, appendices, CV.
9. Final check: Turkish title, similarity report, KOÜ format, every number traced to a file.

Per chapter: Claude drafts the Turkish text from the sources, Musawer edits, and then the draft goes to Alev and Arnaud. Arnaud reviews the geology parts (2.1, 4.1, 5.6.3).

## 6. Still open

- **Turkish title:** decided later. The English title currently follows IEEE.
- **Copyright:** check the UBMK proceedings publisher's policy on reusing its text and figures in a thesis.
