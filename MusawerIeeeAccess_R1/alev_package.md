# IEEE Access resubmission (Access-2026-56207): our part, for Alev's review

Musawer, 23 November 2026

Three parts:

1. What we found and what we want to change (one page)
2. Decisions we need from you
3. Draft replies to the reviewers for our points

Nothing has been changed in Overleaf yet. If you agree with the direction, we make the edits there as tracked suggestions so you can accept or reject each one. The full list of edits by section is in `revision_changes.md`.

---

## 1. Summary

### What the reviewers asked

Reviewer 1 asked us to test the paper's claims properly:

- results over repeated splits, not one (R1.2);
- tuned thresholds (R1.3);
- stronger baselines (R1.4);
- an oversampling-factor ablation (R1.5);
- a curriculum ablation by phase (R1.7);
- Grad-CAM on errors (R1.8).

Reviewer 2 asked us to tone down the broken-ooid claims (R2.2).

### What we did

We ran every experiment on 10 repeated stratified 60/20/20 splits instead of the single seed-42 split. Each comparison uses paired tests on the same splits. About 300 training runs in total, all on the same machine.

### What we found

**1. Most single-split effects did not hold.** On one split, one broken ooid is worth 16.7 points of recall, so the old ablation (16.7 → 66.7 → 83.3%) was moving one grain at a time. Over 10 splits:

- **Oversampling factor (1× to 30×):** no clear trend. BA ranges from 74.6 to 77.8, and overfitting looks the same at every factor.
- **Four-phase curriculum:** no better than training all heads together (78.2 vs 74.6, p = 0.06). The best checkpoint falls in a different phase on each split.
- **Focal loss:** worse than plain class weighting.

**2. The hierarchy alone does not beat a flat model.** With the paper's training recipe, the hierarchy (76.2 ± 4.8) loses to a flat ResNet-18 with a class-weighted loss (80.5 ± 4.7, p = 0.04). When both use the same weighted loss, they perform the same (80.7 vs 80.5). The hierarchy still has value, because we can see which decision went wrong, but it is not the source of the accuracy.

**3. Patch cropping mattered.**

- **The problem:** the paper cuts a fixed 96 × 96 px window around each grain's centre. Grains larger than the window are cut off. This affects 90% of intraclasts, 62% of ooids and 13% of peloids.
- **The fix:** cropping a square around the whole grain, plus a 10% margin, then resizing to 96 × 96.
- **The result:** about +2 to +3 BA. The gain is clear on test and smaller on validation, so we say "about +2" in the paper.

### The model we propose for the revision

- **Unchanged:** the same hierarchical ResNet-18 with three heads, and the same test-time augmentation.
- **Changed:**
  - whole-grain patches;
  - class-weighted binary cross-entropy for each head;
  - all heads trained together for 50 epochs.
- **Removed:** focal loss, 15× oversampling and the curriculum. They stay in the paper only as alternatives we tested.

### How we checked this choice was not luck

We chose the model after seeing results on splits 0–9. To make sure that choice was not luck, we created 10 new splits (20–29) that had not been used for anything. Before running anything on them, we wrote down the test and the decision rule and committed them to git.

Then we ran the proposed model, the paper's model and two flat models once each on these new splits:

| Model | Balanced accuracy | Macro-F1 | Broken-ooid recall |
|---|---|---|---|
| Proposed (hierarchical, whole-grain patches, weighted loss) | **80.3 ± 5.7** | 66.8 | 60 ± 27 |
| Flat, same patches and loss | 79.8 ± 5.6 | 68.8 | 63 ± 23 |
| Paper's model (focal, 15× oversampling, curriculum) | 75.0 ± 6.3 | 65.8 | 53 ± 23 |
| Paper's flat baseline (plain CE) | 71.0 ± 6.0 | 73.2 | 53 ± 25 |

- **Proposed vs paper's model:** +5.3 BA. The proposed model is better on all 10 splits (p = 0.002). The pre-registered test passed.
- **Proposed vs flat model trained the same way:** no difference (p = 0.63).
- **Weak point, which we will state openly:** macro-F1 does not improve. The model finds more of the rare grains but also calls about 32 peloids per split intraclasts. Only about 35% of its intraclast predictions are correct. The plain flat baseline has the best macro-F1 because it almost never predicts the rare classes.
- **Broken ooids:** no model is reliable on them (53–63% recall, ± 23–27). We only have 29 of them in total.

### What this means for the paper

The story changes from "hierarchy + focal loss + oversampling + curriculum solves extreme imbalance" to three findings:

1. Whole-grain patches help.
2. The popular imbalance remedies give no measurable gain on this data when tested over repeated splits.
3. The hierarchy matches a flat model and makes errors easier to trace.

The headline number goes from 83.5% (one split) to 80.3 ± 5.7% (ten untouched splits). The second number is more honest and much harder for a reviewer to attack.

The paper will describe this model simply as the model, with no "new" or "improved" wording. The response letter explains openly what changed and why.

---

## 2. Decisions we need from you

| # | Decision | Our suggestion |
|---|---|---|
| D1 | Agree to change the model and the story as above | Yes. The alternative is to keep claims that our own repeated-split results contradict, and the reviewers asked for exactly those tests. |
| D2 | Title | Keep the current title. It is still accurate. |
| D3 | Say in the abstract that macro-F1 did not improve | Yes. A reviewer will compute it from the confusion matrix anyway. |
| D4 | Reorganise Results into one subsection per reviewer point | Yes. It makes the letter easy to check. |
| D5 | Opening paragraph of the letter (below), which admits the claims Reviewer 2 praised no longer hold | Yes. Hiding it is riskier with only one resubmission allowed. |
| D6 | Grain-level random splits: grains from the same micrograph can appear in both train and test | State it as a limitation and run no extra experiment. All grains come from one formation. |

**Waiting on Arnaud:**

- R1.1 / R2.1: other formations, or the wording of the limitation.
- R1.9: micritisation scores for the misclassified grains.
- R1.11: the geology part of the future-work roadmap.
- R1.10: the geology literature.
- Whether the two image sizes (1204 × 903 and 1280 × 960) have the same µm per pixel.

---

## 3. Draft replies (our points)

Format follows the IEEE template: reviewer's concern, our response, our action. Section, table and figure locations will be filled in once the Overleaf edits are done. Items marked *[Arnaud]* are only placeholders.

### Opening paragraph (before the item-by-item answers)

> We thank both reviewers for their careful reading. Reviewer 1 asked us to repeat the experiments over several splits (R1.2), to compare against stronger baselines (R1.4) and to test the oversampling factor and the curriculum phases separately (R1.5, R1.7). We did this over ten repeated stratified splits with paired tests, and the results changed the paper. Several effects that we saw on the original single split did not hold: the oversampling factor and the staged curriculum gave no measurable gain, and focal loss was not better than a class-weighted loss. The hierarchical model matched a class-weighted flat model but did not beat it. One change did help clearly: cropping each patch around the whole grain instead of a fixed window around its centre, which had cut off most large grains.
>
> We therefore revised the training recipe and the claims. The model in the revised paper keeps the same hierarchical architecture but uses whole-grain patches and a class-weighted loss with plain joint training. We fixed this design before testing it on ten further splits that had not been used before, and it scored 80.3 ± 5.7% balanced accuracy, against 75.0 ± 6.3% for the submitted recipe (better on all ten splits, p = 0.002). We are aware that Reviewer 2 found the original ablation and the micritisation explanation convincing. With the larger evidence base, we no longer think they hold as stated, and we explain the changes in the answers to R2.2 and R1.8 below.

### Reviewer 1

**R1.1 — Generalisation, single succession.** *[Arnaud: other formations available? Otherwise an expanded limitation.]*

---

**R1.2 — Six broken ooids in test; report mean and standard deviation over repeated splits.**

*Response.* We agree that 6 test grains cannot support a recall estimate. All results in the revised paper are now reported as mean ± standard deviation over ten repeated stratified splits. The final model is reported on ten further splits that were not used during development. Broken-ooid recall is 60 ± 27% for the final model and 53–63% for every other model we tested, with split-level values from 17% to 100%. Our reading is that no model detects this class reliably with 29 examples in the whole dataset, and the paper now says so.

*Action.*
- New Table [X] gives per-class recall as mean ± SD for every model.
- Section [X] discusses broken ooids separately.
- All single-split broken-ooid percentages have been removed from the abstract, contributions and conclusion (see also R2.2).

---

**R1.3 — Fixed 0.5 thresholds; tune them on validation.**

*Response.*
- **What we did:** for each of the ten splits, we searched thresholds for the three heads on the validation set (grid 0.05–0.95) and applied them once to the test set.
- **Result:** tuning raised mean test BA by 2.7 points (78.9 vs 76.2; better on 7 of 10 splits; p = 0.049).
- **Why we still keep 0.5:**
  - The selected thresholds changed a lot from split to split: Stage 1 from 0.45 to 0.85, and Stage 3 from 0.45 to 0.95.
  - On the original split, tuned thresholds lowered test BA from 83.5 to 75.5.
  - With 20 intraclasts and 6 broken ooids in each validation set, the tuned values follow those few grains rather than a stable optimum.
  - We therefore keep 0.5 as the default and report tuning as a check.
- **Future work:** logit adjustment (Menon et al., 2021) as a more stable alternative.

*Action.* New Section [X] and Table [X] (thresholds per split and BA with and without tuning). The limitation "thresholds were not optimised" is removed. Logit adjustment is added to future work (R1.11).

---

**R1.4 — Missing imbalance-aware baselines (re-weighting, SMOTE, better losses).**

*Response.* We added six flat ResNet-18 baselines, all trained and evaluated on the same ten splits:

| Flat baseline | Mean BA (%) |
|---|---|
| Plain cross-entropy | 73.8 |
| Class-weighted cross-entropy | 80.5 |
| Focal loss | 71.1 |
| Cross-entropy + oversampling | 77.4 |
| Focal loss + oversampling | 75.4 |
| SMOTE on 512-d features | 72.8 |

The hierarchical model trained with the submitted recipe reached 76.2. A class-weighted flat model beat it (p = 0.04). The comparison is fairer with both models trained the same way: with class-weighted loss, flat and hierarchical are equal (80.5 vs 80.7).

So the gain comes from the training choices, not the hierarchy itself. This matches Kang et al. (2020), who found that how the classifier is balanced can matter more than the architecture. We now present the hierarchy for what it does give: each error can be traced to one binary decision. This is the framing of Bertinetto et al. (2020).

*Action.*
- New Table [X] with all baselines, mean ± SD and paired Wilcoxon p-values.
- Methods Section [X] describes each baseline.
- Discussion Section [X] rewritten.
- New references added: Cui 2019, Kang 2020, Bertinetto 2020, Zhang 2023.

---

**R1.5 — No ablation of the oversampling factor.**

*Response.*
- **Mechanics, corrected.** While doing this we found that our description was incomplete.
  - The sampler builds each batch of 32 from 16 peloids, 8 intraclasts and 8 ooid-like grains. Broken ooids are repeated K times inside the ooid-like pool.
  - So intraclasts are also strongly oversampled: 25% of each batch versus 3.9% of the data.
  - The number of batches per epoch grows with K: 12 at 1× and 27 at 15×.
- **Ablation.** We tested K = 1, 5, 10, 15, 20 and 30 on ten splits.
  - To separate the factor from epoch length, we ran each factor with both the natural epoch length and a fixed 27 batches per epoch.
  - With epoch length fixed, BA was 74.6–77.8% for all factors, with no trend. The best value, 30×, was not significant once several factors are compared.
  - The gap between training and validation BA was 5–11 points at every factor, so higher factors did not increase overfitting.
  - Our conclusion is that the factor does not matter on this data. This agrees with Buda et al. (2018), who found that oversampling does not cause overfitting in CNNs.
- **The final model** uses no oversampling, only class weights.

*Action.*
- Methods Section [X] now describes the sampler correctly.
- New Table [X] gives BA, broken-ooid recall and the train–validation gap for each factor.
- Oversampling is listed among the alternatives tested.

---

**R1.6 — Discuss extension to remote sensing (refs [1, 2]).**

*Response.* We agree that the comparison with remote sensing is useful and added a short paragraph. We read both suggested papers. They address image formation for synthetic aperture sonar (chirp scaling and range migration focusing), not classification, so we could not link them to the modules discussed here. Instead, the paragraph discusses remote-sensing classification work that uses the same three ideas:

- Sen and Keles (2022) built a two-level cascaded classifier on NWPU-RESISC45. Error build-up in the cascade kept it below the flat model, the same pattern we see.
- Bai et al. (2022) used a calibrated focal loss for imbalanced semantic labelling.
- Bhat et al. (2021) used curriculum training for remote-sensing classification.

*Action.* New paragraph in Section [X], with 3 references.

---

**R1.7 — Curriculum phases not ablated individually.**

*Response.* On ten splits, we compared the full four-phase schedule with joint training (all heads and the backbone from the start), and with four schedules that each drop one phase.

| Schedule | Mean BA (%) |
|---|---|
| Full four-phase schedule | 74.6 |
| Joint training | 78.2 (better on 8 of 10 splits, p = 0.06) |
| Without phase 1 | 79.3 |
| Without phase 2 | 75.3 |
| Without phase 3 | 74.3 |
| Without phase 4 | 77.7 |

No phase made a consistent positive contribution. The best checkpoint, chosen on validation, fell in a different phase from split to split. Our reading is that the curriculum adds complexity without a measurable benefit here, so the final model uses joint training. Note: training on the Apple GPU is not bit-for-bit repeatable, and runs with the same settings differ by about ±2 BA, which is why we only compare means over splits.

*Action.*
- New Table [X] (all schedules, mean ± SD, p-values, phase of the best checkpoint).
- The curriculum moves to "alternatives tested".
- Figure 3 (training curve over four phases) is removed.

---

**R1.8 — Feature visualisation limited to t-SNE; use Grad-CAM on misclassified grains.**

*Response.* We added Grad-CAM for the head that made each decision. Findings so far:

- **Size explains most errors.** Peloids predicted as intraclasts are large: median area 8,256 px, compared with 1,345 px for correctly classified peloids and 7,344 px for intraclasts.
- **Per-size error rate:** peloids under 4,000 px are almost never wrong; above 8,000 px the error rate is 61%.
- **Cropping is not the cause:** whole-grain patches did not reduce these errors.
- **What this means:** in this dataset, size is a strong cue for intraclast, and large peloids look like intraclasts to the model.

So we no longer present the peloid–intraclast confusion as mainly caused by micritisation (see R1.9 and R2.2).

*Action.*
- New Figure [X] (Grad-CAM, correct and misclassified examples for each class) and Section [X] (error analysis by grain size).
- The Figure 6 caption no longer states that micritisation caused each error.
- *Note for Alev:* Grad-CAM and the size analysis are currently on the seed-42 model. They will be redone on the final model before resubmission; the size result is expected to hold because the same errors persist.

**R1.9 — Error rate versus micritisation intensity.** *[Arnaud: severity scores for the misclassified grains and a matched sample of correct ones. We compute the error rate per score.]*

---

**R1.10 — Related work incomplete; novelty boundary unclear.**

*Response.* We added recent work on learning under class imbalance:

- the long-tail survey of Zhang et al. (2023);
- Buda et al. (2018);
- class-balanced loss (Cui et al., 2019);
- LDAM (Cao et al., 2019);
- decoupled training (Kang et al., 2020);
- logit adjustment (Menon et al., 2021).

We also added hierarchical classification (Bertinetto et al., 2020) and recent CNN work on geological images (Kim et al., 2025). *[Arnaud: carbonate-specific references.]*

We now state the novelty boundary directly. Hierarchical heads, focal loss and oversampling are existing methods. What this paper adds is:

- an expert-annotated carbonate grain dataset;
- a repeated-split test of whether these methods help on a small, extremely imbalanced petrographic dataset;
- the effect of patch design;
- an error analysis.

*Action.* Related Work Section [X] extended (8 new references, each checked by DOI). A novelty sentence added to the Introduction, and the contributions list rewritten.

**R1.11 — Future work too general.** *[Arnaud + us: concrete roadmap.]*

1. Test on another formation and microscope.
2. Targeted annotation of more broken ooids.
3. Geologically constrained synthetic grains.
4. Automatic segmentation instead of hand-drawn outlines.
5. Logit adjustment calibrated for each formation instead of fixed thresholds.

### Reviewer 2

**Points 1–3 (positive comments on the taxonomy, the ablation and the micritisation interpretation).**

*Response.*
- **Taxonomy:** we thank the reviewer. The taxonomy-based architecture is kept.
- **The ablation:** we have to be open about it. When we repeated it over ten splits for Reviewer 1, the single-split result that oversampling is essential did not hold. The oversampling factor had no measurable effect, and a class-weighted loss without oversampling performed as well.
- **Micritisation:** Grad-CAM and a grain-size analysis (R1.8) show that most peloid–intraclast errors are large peloids. Micritisation may still contribute *[Arnaud's scores, R1.9]*, but we no longer present it as the main cause.
- Both changes are explained in the opening paragraph above.

*Action.* Discussion Sections [X] and [X] rewritten.

---

**R2.1 — State more explicitly that cross-formation testing is needed.** *[Arnaud; same text as R1.1, answered separately.]*

---

**R2.2 — Temper broken-ooid claims (N = 6, wide confidence intervals).**

*Response.* We agree and went through every broken-ooid claim in the paper. The single-split figures (16.7 → 66.7 → 83.3% and "five of six") were each one grain apart. They are removed from the abstract, contributions and conclusion. Where the original split is still mentioned, it is given as counts with the Wilson interval. The paper now reports broken-ooid recall over ten splits (60 ± 27% for the final model) and says directly that no model we tested detects this class reliably. The claim that the hierarchy helps broken ooids by isolating gradients is removed. A flat model with oversampling reached the same broken-ooid recall (61.7% vs 60.0%).

*Action.* 14 places changed (abstract; Introduction contributions; Results; Discussion §5.1, §5.2 and Limitations; Conclusion). The list is in `claims_audit_r22.md`.

---

## What happens after your OK

1. **Tables.** Generate the final tables by script from the results files, with no hand-typed numbers.
2. **Figures.** Redo them for the final model: PR curves, Grad-CAM, misclassified examples, patch examples, and t-SNE (or drop it).
3. **Manuscript.** Edit in Overleaf as tracked suggestions, section by section.
4. **Letter.** Fill in the [X] locations with the final section, table and figure numbers.
5. **Merge.** Add Arnaud's parts, then you merge the letter and submit.
