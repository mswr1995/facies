# Revision change list (our part)

What to change, where, and with what. Not the full revision; short draft text where it helps.
Numbers marked **[E9]** come from the pre-registered confirmation on fresh splits 20–29 (done 2026-11-23, `results/r1/summary/e9.json`): NEW 80.3 ± 5.7 BA vs PAPER 75.0 ± 6.3 (10/10 splits, p = 0.002); FLAT-NEW 79.8 ± 5.6 (p = 0.63); FLAT-PAPER 71.0 ± 6.0. Macro-F1 does NOT improve (66.8 vs 65.8, p = 0.70; flat CE 73.2): the gain is recall on rare classes, paid for with peloids predicted as intraclasts (~32 per split, intraclast precision ~35%). Say this openly.

**Framing rule (user, 2026-11-23):** the manuscript describes this model as *the* model. Never write "new model", "improved model", "revised approach" or "compared with our previous version". Focal loss, oversampling and the curriculum appear only as alternatives we tested. The response letter is the one place that says what changed from the submitted version and why.
Other numbers come from the 10 repeated splits 0–9 (experiments E2–E8).

Style for all new text: plain words, short sentences, say what we did and what we found, no selling.

---

## 0. The main change in one paragraph

Old paper: hierarchy + focal loss + 15× oversampling + 4-phase curriculum + TTA, judged on one split (83.5% BA).
New paper: we repeated everything over 10 splits, as the reviewers asked. Most single-split effects did not hold.
The one change that clearly helped was cutting patches around the whole grain instead of a fixed 96 px window.
New main model = hierarchical ResNet-18, whole-grain patches, weighted loss, plain joint training, TTA.
It is simpler and scores 80.3 ± 5.7% BA vs 75.0 ± 6.3% for the old recipe on ten fresh splits chosen before the run (better on all 10, p = 0.002) **[E9]**.

---

## 1. Title, abstract, keywords

| Where | Now | Change to | Why |
|---|---|---|---|
| Title | "Hierarchical Deep Learning for … Under Severe Class Imbalance" | Keep. Optional: "…: Patch Design and Repeated-Split Evaluation" | Alev decides |
| Keywords | "… Focal Loss" | replace Focal Loss with "Balanced accuracy, Grad-CAM" | focal loss no longer in main model |
| Abstract | lists focal loss, oversampling, curriculum as the method; 83.5% on one split; 16.7→83.3 broken ooid; 75.51 vs 72.83 | rewrite fully (draft below) | R1.2, R1.4, R2.2 |

Draft abstract (≈200 words):

> Classifying carbonate grains in thin-section images is hard because grain types look alike and the rare types are very rare. We study four grain types (peloid, ooid, intraclast, broken ooid) in 2,642 grains from 18 micrographs of the Mupe Member (Purbeck Limestone Group, Dorset, UK), where peloids make up 87.1% and broken ooids 1.1% of the data. We use a ResNet-18 with three binary heads that follow the geological grain taxonomy, and we evaluate every design choice over ten repeated stratified splits with paired tests. Three findings stand out. First, cutting each patch around the whole grain, instead of a fixed window around its centre, raised balanced accuracy by about 3 points, mainly through better ooid and broken-ooid recall. Second, several popular imbalance remedies (focal loss, the oversampling factor, a staged training curriculum) gave no measurable gain over a class-weighted loss with plain training. Third, the hierarchical model performed on par with a flat classifier trained the same way, while making its errors easier to trace to a single decision. On ten further splits held back until the design was fixed, the model reached 80.3 ± 5.7% balanced accuracy, against 75.0 ± 6.3% for the same network trained with focal loss, oversampling and a staged curriculum (better on all ten splits). Macro-F1 did not improve, because higher recall on the rare classes came with more peloids labelled as intraclasts. Broken-ooid recall remains uncertain (60 ± 27%) because only 29 broken ooids exist. The main remaining error is large peloids predicted as intraclasts.

---

## 2. Introduction (`_intro.tex`)

| Where | Now | Change to | Why |
|---|---|---|---|
| L18 aims | "investigates whether a hierarchy-aware framework can improve minority-class recovery" | "…and which design choices actually matter when tested over repeated splits" | new story |
| L20–21 aims list | aim 2: "demonstrate … which components are necessary" | aim 2: "test each component over ten repeated splits, with paired tests, instead of one split" | R1.2, R2.2 |
| L24–31 contributions | 5 items (dataset, hierarchy, stage-wise focal, curriculum, ablation "oversampling is critical, 16.7→83.3") | 4 items, below | R2.2, R1.10 novelty boundary |

New contributions:
1. Dataset (keep as is).
2. Whole-grain patches: show that fixed centroid crops cut off 90% of intraclasts and 62% of ooids, and that whole-grain crops fix this and raise BA.
3. Repeated-split test of common imbalance remedies (weighted loss, focal loss, oversampling factor, SMOTE, curriculum, threshold tuning) on this data, flat and hierarchical.
4. Error analysis: Grad-CAM and grain size show where the remaining peloid–intraclast errors come from.

Add one sentence on novelty: "Hierarchical heads, focal loss and oversampling are not new; what we add is a careful test of whether they help on a small, extremely imbalanced petrographic dataset." (R1.10)

---

## 3. Related work (`_background.tex`)

| Where | Change | Why |
|---|---|---|
| L3 | stray `}` (plan note) — fix | housekeeping |
| §"Loss functions…" (L32+) | add 1 short paragraph: long-tail survey (Zhang 2023), Buda 2018 (oversampling), class-balanced loss (Cui 2019), LDAM (Cao 2019), decoupling (Kang 2020), logit adjustment (Menon 2021). Key line: "Kang et al. found that how the classifier is trained can matter more than the representation, which matches what we see." | R1.10 |
| §hierarchy (L26–28) | add Bertinetto 2020: hierarchies mainly change *which* mistakes are made, not how many | R1.10 |
| §geology (L6–9) | add Kim 2025 (Earth Sci. Inform., minerals CNN) + Arnaud's geology refs | R1.10 |
| new short paragraph (or in Discussion) | remote sensing: Sen & Keles 2022 (cascaded hierarchy, error build-up kept it below the flat model, same as ours), Bai 2022 (calibrated focal loss), Bhat 2021 (curriculum). Do **not** cite the two sonar papers | R1.6 |
| bib | merge `references_r1_additions.bib`; remove duplicate Ho 2023 (`ho2023` vs `ho2023hierarchical`) | housekeeping |

---

## 4. Methods (`_method.tex`)

| Where | Now | Change to | Why |
|---|---|---|---|
| L93 patch extraction | "96×96 patch centred on the centroid" | New subsection "Patch extraction": square box around the grain outline + 10% margin, masked, resized to 96×96. Say why: fixed 96 px windows cut off large grains (share per class). Old patches kept only for the comparison. | main change |
| Fig. 1(c), Fig. 2 | old patches | regenerate with whole-grain patches | — |
| L95 split | "seed 42 … held out completely during all model development and component selection" | Replace with protocol: 10 repeated stratified 60/20/20 splits for all experiments; a second set of 10 fresh splits used once, only to confirm the final model; checkpoints chosen by validation BA; test used once per model. Drop "held out completely during all model development" — not true for seed 42. | R1.2, honesty |
| L128 | "Stage 3 head … does not receive gradient from peloids" | keep, but as design motivation only (no claim it helps) | R2.2 |
| L154–207 Training strategy | focal α per head, 15× oversampling, 4-phase curriculum, Fig. 3 | Main recipe: weighted binary cross-entropy per head (weights = inverse class frequency from the training split), all heads trained together, 50 epochs, AdamW 1e-4, LR halved on plateau. Move focal / oversampling / curriculum to a short "Alternatives we tested" subsection, described accurately (below). Remove Fig. 3 (training curve) or move to supplement. | new model, R1.5, R1.7 |
| L179 oversampling mechanics | "each broken ooid appears 15 times per epoch … 50% peloid/50% non-peloid" | Correct description: each batch of 32 = 16 peloids, 8 intraclasts, 8 ooid-like grains; broken ooids are repeated K times inside the ooid-like pool; epoch length follows from the pool sizes, so it grows with K (12 batches at K=1, 27 at K=15, 43 at K=30). Note this also oversamples intraclasts (25% of each batch vs 3.9% of data). | R1.5 |
| L222 hardware | "Google Colab, NVIDIA GPU" | "Apple M4, PyTorch MPS. MPS training is not bit-for-bit repeatable, so we report means over splits." | correctness |
| L224 augmentations | "brightness/contrast" | add hue/saturation jitter (it is in the code) | correctness |
| L224 thresholds | fixed 0.5 | add: thresholds also tuned on validation as a check (Section 4.x) | R1.3 |
| new, Grad-CAM | — | 2–3 lines: Grad-CAM at layer3 (6×6) for the head that made the decision | R1.8 |
| L233 metrics | Wilson CI only | add: mean ± SD over splits, paired Wilcoxon signed-rank tests, macro-F1 | R1.2, R1.4 |

---

## 5. Results (`_results.tex`) — reorganised, one subsection per reviewer point

| New subsection | Content | Source | Reviewer |
|---|---|---|---|
| 4.1 Final model | Table: BA, OA, macro-F1, per-class recall, mean ± SD over the 10 fresh splits; pooled confusion matrix; PR curves | **[E9]** | R1.2 |
| 4.2 Whole-grain vs centroid patches | flat and hierarchical, old vs fit96 vs fitall: 80.5→84.2/83.9 (flat), 80.7→82.8/83.7 (hier). State honestly: validation gains were smaller (+0.1 to +3.0). | E8 | — |
| 4.3 Baselines | flat CE, weighted CE, focal, CE+oversampling, focal+oversampling, SMOTE (on frozen features), hierarchical; mean ± SD, p-values | E3, E3h, **[E9]** | R1.4 |
| 4.4 Oversampling factor | 1, 5, 10, 15, 20, 30×, at fixed epoch length: BA 74.6–77.8, no trend; train–val gap 5–11 at every factor | E4 | R1.5 |
| 4.5 Curriculum phases | paper / joint / without P1…P4: joint 78.2 vs paper 74.6 (8/10, p=0.064); without P3 no change; best checkpoint lands in a different phase per split | E5 | R1.7 |
| 4.6 Thresholds | tuned on validation: +2.8 BA on average (7/10, p=0.049) but chosen thresholds vary a lot; on the original seed-42 model tuning lowered test BA (83.5→75.5) | E2 | R1.3 |
| 4.7 Broken ooids | recall mean ± SD and range for every model; nothing is reliable with 29 grains | E3, E8, **[E9]** | R1.2, R2.2 |
| 4.8 Grad-CAM + error analysis | figure; peloid error rate by size; truncation counts | E6 (+ redo on new model) | R1.8, R1.9 |

Remove: old Table "ablation" as main evidence (16.7 / 66.7 / 83.3). Keep the seed-42 row only as a note ("on the original split the old model scored 83.5%; over repeated splits the same recipe averages 76.2 ± 4.8%").
Remove: "75.51 vs 72.83" paragraph (L70) — replaced by 4.3.

---

## 6. Discussion (`_dis.tex`)

| Where | Now | Change to | Why |
|---|---|---|---|
| §5.1 "Role of each component" L7–13 | oversampling largest effect; curriculum improves balance; TTA explained | Rewrite: "What mattered and what did not". Patch design helped; class weighting helped vs plain CE; oversampling factor, focal loss, curriculum: no measurable effect here. Explain plainly why single-split ablations misled us (1 grain = 16.7 points). | R2.2, R1.5, R1.7 |
| §5.2 flat vs hierarchy L17–19 | "hierarchy has higher mean BA"; gradient isolation "is more effective" | Hierarchy ≈ flat when trained the same way (p > 0.2). Keep gradient isolation as the *reason we tried it*, delete "is more effective" (data says no: flat+oversampling 61.7 vs hierarchical 60.0 broken recall). Say what the hierarchy still gives: you can see which decision failed (most errors are at Stage 1/2). Cite Bertinetto 2020, Sen 2022. | R1.4, R2.2 |
| §5.3 t-SNE | from old model; "Stage 1 learns during Phase 2" | redo on new model or drop; remove Phase 2 wording | — |
| §5.4 peloid–intraclast L34–38 | "reflects geological ambiguity of micritisation"; "consistent with training design (15× oversampling, α=0.5)" | Rewrite with evidence: errors concentrate in large peloids (error rate 0% <4,000 px, 61% >8,000 px); not caused by cropping (whole-grain patches did not reduce them); micritisation may play a role but needs Arnaud's scores (R1.9). Delete the oversampling/α sentence. Fig. 6 caption: delete "In each case, advanced micritisation has obscured…" (not shown). | R1.8, R1.9 |
| new §, remote sensing | — | 1 paragraph (see §3) | R1.6 |
| Table 6 comparison | "This study: hierarchical + staged training + TTA, 83.5/92.1" | new model, **[E9]** mean ± SD | — |
| Limitations L73 | dataset scope | keep; expand with Arnaud (cross-formation is the next step) | R1.1, R2.1 |
| Limitations L75 broken ooids | 6 test grains, CI | add: over 20 splits broken-ooid recall is 60 ± 27% (E9; range by split in summary); no model is reliable on this class | R1.2, R2.2 |
| Limitations L77 peloid trade-off | about curriculum | delete (curriculum gone) | — |
| Limitations L79 thresholds | "should be evaluated in future work" | delete (done in 4.6) | R1.3 |
| Limitations new | — | random grain-level splits: grains from the same micrograph can be in train and test; results describe this formation | (keep short; user decision: no extra experiment) |
| Limitations new | — | masks come from expert polygons; a real system would need automatic segmentation | honesty |

---

## 7. Conclusion (`_conclusion.tex`)

| Where | Now | Change to | Why |
|---|---|---|---|
| L5 | method = hierarchy + per-node loss + oversampling + staged training + TTA | 1–2 sentences: what we tested, how (10 splits), what the final model is | — |
| L7 | "oversampling has the largest single effect … curriculum … no class below 71%" | the three findings (patches help; most imbalance tricks do not; hierarchy ≈ flat but easier to read) | R2.2 |
| L9 | 83.5 / 5 of 6 broken ooids / "demonstrate the potential of hierarchy-aware learning" | **[E9]** numbers; "suggest", not "demonstrate"; credit patch design and class weighting, not the hierarchy | R2.2 |
| L11 | combination of hierarchy + oversampling + staged optimisation transfers | soften; transfer of the *evaluation practice* and patch design | — |
| L13 future work | general | concrete roadmap (R1.11, with Arnaud): (1) test on another formation and microscope; (2) more broken ooids — targeted annotation; (3) geology-constrained synthetic grains (SynSection); (4) automatic segmentation instead of hand polygons; (5) threshold/logit adjustment (Menon 2021) calibrated per formation | R1.11 |

---

## 8. Figures and tables to redo

| Item | Action |
|---|---|
| Fig. 1(c), Fig. 2 patches | whole-grain patches |
| Fig. 3 training curve | remove (or supplement) |
| Fig. 4 PR curves | new model, pooled over [E9] splits |
| Fig. 5 t-SNE | new model or remove |
| Fig. 6 misclassifications | new model; caption without micritisation claim |
| New fig. | Grad-CAM (E6, redo on new model) |
| New fig. (optional) | patch comparison: centroid crop vs whole-grain crop for 3 large grains |
| Tables | generated by script from `results/r1/` (no hand-typed numbers) |

---

## 9. Response letter — the hard part

Reviewer 2 praised exactly the claims we now drop ("ablation compellingly demonstrates … oversampling", "micritisation … adds strong domain credibility"). Answer openly, one paragraph at the top of the letter:

> "Following Reviewer 1's request for repeated-split evaluation (R1.2) and stronger baselines (R1.4), we re-ran all experiments over ten stratified splits with paired tests. Several effects seen on the original single split did not hold: the oversampling factor and the staged curriculum gave no measurable gain, and the hierarchical model matched, but did not beat, a class-weighted flat model. We have therefore revised the method and the claims. The revised model uses whole-grain patches and a simpler training recipe; it was fixed in advance and confirmed on ten new splits."

Then per item: concern / response / action / location (the IEEE template).

---

## 10. Waiting on others

| Item | Who |
|---|---|
| R1.1 / R2.1 cross-formation data or limitation text | Arnaud |
| R1.9 micritisation scores for misclassified grains | Arnaud |
| R1.11 geology part of the roadmap | Arnaud |
| R1.10 geology literature | Arnaud |
| magnification of the 1204×903 vs 1280×960 micrographs (same µm/px?) | Arnaud |
| framing / title / abstract approval | Alev |
