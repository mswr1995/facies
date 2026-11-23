# Response to the reviewers: Access-2026-56207 (draft)

*Draft prepared by Musawer for Alev. It covers the points we worked on: R1.2–R1.8, R1.10, and Reviewer 2's comments 1–3 and R2.2. Points marked [Arnaud] are still to be written: R1.1, R1.9, R1.11, R2.1 and the geology references for R1.10. Section, table and figure numbers refer to the revised manuscript as it is now in Overleaf.*

---

Dear Editor, dear Reviewers,

We thank both reviewers for their careful reading and helpful comments.

Reviewer 1 asked us to:
- repeat the experiments on several data splits (R1.2);
- compare with stronger baselines (R1.4);
- test the oversampling factor (R1.5) and the curriculum phases (R1.7) separately.

We repeated all experiments on ten stratified splits and compared the models with paired Wilcoxon tests. These experiments changed some of our conclusions:
- Several effects that we had seen on the single split of the first submission did not appear consistently across the ten splits.
- The oversampling factor and the staged curriculum did not improve the results, and focal loss performed worse than a class-weighted loss.
- The hierarchical model performed as well as a flat model trained with a class-weighted loss, but not better.

One change improved the results across the splits: cropping each patch around the whole grain instead of a fixed window around its centre. The fixed window had cut off part of 90% of the intraclasts and 62% of the ooids.

We therefore revised the training method and the claims of the paper. The revised model keeps the hierarchical architecture but uses:
- whole-grain patches;
- a class-weighted loss;
- all heads trained together.

We fixed this design and then tested it once on ten further splits that had not been used before. It reached 80.3 ± 5.7% balanced accuracy, compared with 75.0 ± 6.3% for the training method of the submitted version, and was better on all ten splits (p = 0.002).

The headline number is lower than the 83.5% of the first submission, which came from one split. The new number is based on ten unseen test sets and is, in our view, the more reliable estimate. We also report that macro-F1 did not improve, because the higher recall of the rare classes came with more peloids predicted as intraclasts.

Reviewer 2 found the original ablation study and the micritisation explanation convincing. With the larger set of experiments, we no longer think these conclusions hold as they were stated, and we explain the changes in our answers below.

All changes are marked in the highlighted PDF.

---

## Reviewer 1

### R1.1 — Generalisation beyond a single succession

> *The generalization capability of the dataset is limited. The dataset is derived merely from 18 micrographs of one carbonate succession. Tests on thin sections from other formations, sample preparation workflows and imaging devices are absent, so the out of domain generalization of the model cannot be validated. It is suggested to add cross formation tests or thoroughly discuss this limitation.*

**Response.** [Arnaud]

One point from our side can be added. The micrographs in our dataset were taken at four different resolutions, from 0.28 to 1.54 pixels per µm, and most of the remaining errors come from the higher-resolution micrographs (Section IV-H). This shows, within our own data, how sensitive the model is to imaging conditions. It supports the reviewer's concern that tests with other preparations and imaging devices are needed.

**Action.**
- Limitations (Section V-F): new paragraph on image resolution.
- Conclusion (Section VI): testing on other formations, laboratories and microscopes is listed as the first next step.
- [Arnaud: expanded limitation text.]

---

### R1.2 — Six broken ooids in the test set; report mean and standard deviation over repeated splits

> *The statistical reliability for minority classes is insufficient. Only six broken ooid samples are available in the test set with a wide 95% Wilson confidence interval. A 100% recall result on a single test split lacks statistical stability. Repeated stratified split experiments are recommended to report the mean and standard deviation of metrics for this class.*

**Response.** We agree that six test grains are not enough to estimate recall for this class. In the revised paper, all results are reported as mean ± standard deviation over ten repeated stratified splits. The final model is evaluated on ten further splits that were not used during development.

On these splits:
- The final model's broken-ooid recall is 60.0 ± 27.4%, ranging from 16.7% to 100% between splits.
- The other models we tested reach 53–63% on average, with standard deviations of 23 to 27 points.

With only 29 broken ooids in the dataset, none of the models recognises this class reliably, and the revised paper says so directly.

**Action.**
- Section III-B describes the repeated-split protocol.
- Tables 2, 4 and 5 report per-class recall as mean ± SD; Tables 6 and 7 report broken-ooid recall.
- Broken ooids are discussed in a separate subsection (Section IV-G) and in the Limitations (Section V-F).
- The single-split broken-ooid percentages have been removed from the abstract, the contributions and the conclusion (see also R2.2).

---

### R1.3 — Fixed thresholds of 0.5; tune them on the validation set

> *Fixed thresholds are adopted for hierarchical routing. A unified fixed threshold of 0.5 is applied for all classification heads during inference, without threshold optimization on the validation set. Threshold tuning should be performed to balance recall performance between majority and minority classes.*

**Response.** For each of the ten splits, we searched the thresholds of the three heads on the validation set (0.05 to 0.95 in steps of 0.05) and applied the best combination once to the test set. On average, tuning increased balanced accuracy from 76.2% to 79.0%, with an improvement on 7 of the 10 splits (p = 0.049).

However, the tuned thresholds are not stable:
- They varied widely between splits: 0.45–0.85 for Stage 1, 0.30–0.80 for Stage 2 and 0.45–0.95 for Stage 3.
- On the seed-42 split, tuning lowered test balanced accuracy from 83.5% to 75.5%.
- Each validation set contains only about 20 intraclasts and 6 broken ooids, so the tuned thresholds depend heavily on these few grains.

For this reason we keep 0.5 as the default and report tuning as an additional analysis. As a more stable alternative for future work, we mention logit adjustment (Menon et al., 2021), which sets the decision rule from the class frequencies.

**Action.**
- New Section IV-F and Table 8 give the selected thresholds for each split and balanced accuracy with and without tuning.
- The limitation "fixed routing thresholds" has been removed.
- Logit adjustment has been added to the future-work steps (Section VI).

---

### R1.4 — Missing baselines for class imbalance (reweighting, SMOTE, improved loss functions)

> *Baseline comparisons are inadequate. Only the vanilla flat ResNet 18 and SAM+XGBoost are compared. Mainstream class imbalance mitigation approaches, such as reweighted flat CNN, SMOTE and improved loss function schemes, are missing as benchmarks, making it difficult to highlight the gains brought by the hierarchical architecture.*

**Response.** We added six flat ResNet-18 baselines, all trained and tested on the same ten splits. Mean balanced accuracy (Table 5):

| Flat ResNet-18 baseline | BA (%) |
|---|---|
| Cross-entropy | 73.8 |
| Class-weighted cross-entropy | 80.5 |
| Focal loss | 71.1 |
| Cross-entropy with oversampling | 77.4 |
| Focal loss with oversampling | 75.4 |
| SMOTE on the 512-dimensional features, followed by logistic regression | 72.8 |

The hierarchical model trained with the method of the submitted version reached 76.2%. The class-weighted flat model was better (p = 0.037).

We then trained the hierarchical model with the same class-weighted loss. It reached 80.7%, the same as the flat model. The difference between the models therefore comes from the training method, not from the hierarchy. The same holds for the final model: with whole-grain patches, the hierarchical and flat models reached 80.3% and 79.8% (p = 0.62, Table 2).

In the revised paper we present the hierarchy for what it does provide: each error can be traced to one of the three decisions. This is in line with Bertinetto et al. (2020), who found that class hierarchies change which mistakes a model makes rather than how many. We applied SMOTE to the network features rather than to image pixels, because interpolating between raw images does not produce meaningful grains.

**Action.**
- Baselines are described in Section III-D, with results in Table 5 and Section IV-C.
- The comparison of hierarchical and flat models (Section V-B) has been rewritten.
- New references added in Section II-B: Zhang et al. (2023), Buda et al. (2018), Cui et al. (2019), Cao et al. (2019), Kang et al. (2020), Menon et al. (2021) and Bertinetto et al. (2020).

---

### R1.5 — No ablation of the oversampling factor

> *No ablation analysis for the oversampling factor. A 15× oversampling ratio for minority classes is directly adopted without comparisons among different oversampling factors regarding classification accuracy and overfitting risk. Ablation studies on oversampling multiples should be supplemented to justify this hyper parameter choice.*

**Response.** While preparing this ablation, we found that our description of the sampler was incomplete:
- Each batch of 32 grains contains 16 peloids, 8 intraclasts and 8 grains from the ooid group, and the broken ooids are repeated K times within the ooid group.
- Intraclasts are therefore also oversampled: they make up 25% of each batch but 3.9% of the data.
- The number of batches per epoch also grows with K (12 batches for K = 1, 27 for K = 15).

The revised Methods section now describes this correctly.

We trained the model with K = 1, 5, 10, 15, 20 and 30 on the ten splits. To separate the effect of K from the length of the epoch, every factor was run both with its natural epoch length and with a fixed length of 27 batches. Results:
- With the fixed length, balanced accuracy was between 74.6% and 77.8% for all factors, with no trend. The highest value, at K = 30, was not significant once the five comparisons are taken into account.
- Broken-ooid recall varied between 53% and 68% with standard deviations of 15 to 29 points.
- The gap between training and validation balanced accuracy was 8 to 11 points for every factor, so higher factors did not increase overfitting. This agrees with Buda et al. (2018).

Because the factor made no measurable difference, the final model uses class weights in the loss instead of oversampling.

**Action.**
- The sampler is described correctly in Section III-D ("Alternative Training Strategies").
- New Table 6 and Section IV-D.

---

### R1.6 — Discuss the extension of these modules to remote sensing (refs [1, 2])

> *The methodologies presented in this paper are valuable tools. In particular, the hierarchical multi branch classification architecture, stage wise independent Focal Loss and four phase curriculum training strategy have found wide applications in remote sensing imagery tasks[1,2]. The authors are suggested to briefly discuss the extension of these modules to remote sensing imagery[1,2] to broaden the readership of this manuscript.*

**Response.** We agree that the link to remote sensing is useful and have added a short subsection. We read both suggested papers. They deal with image formation for synthetic aperture sonar (chirp scaling and range migration algorithms) rather than image classification, so we could not relate them to the methods in our paper.

Instead, the new subsection discusses remote-sensing classification studies that use the same three ideas:
- **Hierarchical classifier:** Sen and Keles (2022) built a two-level cascaded classifier on NWPU-RESISC45. Errors at the first level carried over to the second, and the cascade did not outperform a flat model, as in our study.
- **Focal loss:** Bai et al. (2022) used a calibrated focal loss for imbalanced semantic labelling of aerial images.
- **Curriculum training:** Bhat et al. (2021) used curriculum training for remote-sensing image classification.

We also point out that the resolution effect we found (Section IV-H) matters for remote sensing, where images with different ground sampling distances are often combined.

**Action.** New Section V-D, with three references.

---

### R1.7 — The curriculum phases were not tested individually

> *Ablation for individual curriculum training phases is lacking. As a core component, the four phase curriculum training is only validated with full on / full off comparison. Ablation over different combinations of training phases is not conducted, which impedes identifying the independent contribution of each phase.*

**Response.** On the ten splits, we compared the full four-phase schedule with joint training (all heads and the backbone trained together from the start), and with four schedules that each leave out one phase (Table 7):

| Training schedule | Mean BA (%) |
|---|---|
| Full four-phase schedule | 74.6 |
| Joint training | 78.2 |
| Without phase 1 | 79.3 |
| Without phase 2 | 75.3 |
| Without phase 3 | 74.3 |
| Without phase 4 | 77.7 |

Joint training was better than the full schedule on 8 of the 10 splits, but not significantly (p = 0.064). Leaving out a single phase did not lower balanced accuracy consistently, so no phase made a clear positive contribution. With the full schedule, the checkpoint with the best validation balanced accuracy came from a different phase on different splits: Phase 4 on five splits, Phase 3 on three, and Phases 1 and 2 on one each.

Training on our hardware (Apple M4, PyTorch MPS) is not exactly repeatable: two runs with the same settings can differ by about two points. This is one more reason why we compare averages over splits rather than single runs.

Since the curriculum did not improve the results, the final model trains all heads together.

**Action.**
- New Table 7 and Section IV-E.
- The curriculum is described among the alternatives tested (Section III-D).
- The training-curve figure of the four phases has been removed.

---

### R1.8 — Feature visualisation limited to t-SNE; apply Grad-CAM to misclassified grains

> *Feature visualization analysis is superficial. Only t SNE is used for feature distribution projection. Heatmap based interpretability tools such as Grad CAM are not deployed on misclassified samples, so the grain texture features attended by the model remain unknown. Interpretability analysis is recommended.*

**Response.** We added Grad-CAM maps for the head that made the deciding call, for correctly and incorrectly classified peloids and intraclasts (Figure 6). The maps are coarse (the 6 × 6 grid of the third residual block) and do not show a consistent pattern. In several grains the strongest response lies on or just outside the grain outline. On average, 56–60% of the map lies inside the grain, both for correct predictions and for errors, while the grain covers 42–49% of the patch. We report this as it is: Grad-CAM did not reveal a specific internal texture that leads the model to call a peloid an intraclast.

To understand the errors, we therefore also examined grain size and image resolution (Section IV-H, Table 9). This analysis was more informative:
- The micrographs were taken at resolutions between 0.28 and 1.54 pixels per µm.
- In the six micrographs at 1.54 pixels per µm, which contain no intraclasts at all, 44.5% of the peloids were predicted as intraclasts. In the five micrographs at 0.28 pixels per µm, only 2.0% were.
- Within each resolution group, larger peloids were misclassified much more often.
- In physical size, the misclassified peloids (median 139 µm) are much smaller than the intraclasts (258 µm).

The errors therefore follow the number of pixels a grain covers in the image. They do not follow its true size or, as far as we can tell, a geological property. Figure 7 shows examples, with the size and resolution of each grain. The t-SNE figure was removed, as the new analyses explain the model's behaviour better.

**Action.**
- Grad-CAM is described in Section III-D.
- New Figure 6, Table 9 and Section IV-H.
- Figure 7 has been redrawn for the final model.
- The Discussion has been rewritten (Section V-C), and image resolution has been added to the Limitations (Section V-F).
- Resampling all micrographs to a common scale has been added to the future-work steps (Section VI).

---

### R1.9 — Error rates for different degrees of micritisation

> *Discussion on geological sources of misclassification can be deepened. Misclassification between peloids and intraclasts induced by micritisation is briefly explained, while error rates corresponding to varying alteration degrees are not quantified. Further correlation analysis between images and alteration intensity is encouraged.*

**Response.** [Arnaud: micritisation scores for the misclassified grains and a matched sample of correctly classified grains; we then compute the error rate for each score.]

From our side: the analysis in R1.8 shows that image resolution explains a large part of the peloid–intraclast errors. The micritisation scores will show how much of the remaining confusion is geological.

**Action.** [To be completed.] Section V-C already notes that micritisation may contribute, but that the evidence points first to image resolution.

---

### R1.10 — Related work incomplete; novelty boundary unclear

> *Related work coverage needs improvement. Recent literature on hierarchical classification for geological imagery and extreme class imbalance visual recognition is incomplete. More relevant publications should be included to better clarify the novelty boundary of this work.*

**Response.** We added recent work on learning with imbalanced classes:
- the long-tailed learning survey of Zhang et al. (2023);
- Buda et al. (2018);
- class-balanced loss (Cui et al., 2019);
- LDAM (Cao et al., 2019);
- decoupled training (Kang et al., 2020);
- logit adjustment (Menon et al., 2021).

We also added work on hierarchical classification (Bertinetto et al., 2020; Sen and Keles, 2022) and on convolutional networks for mineral images (Kim et al., 2025). [Arnaud: recent carbonate geology references.]

We now state the novelty explicitly. Hierarchical classifiers, focal loss and oversampling are existing methods, and we do not claim them as new. The contributions of the paper are:
- an expert-annotated carbonate grain dataset;
- the effect of how grain patches are cropped;
- a comparison of common remedies for class imbalance over repeated splits;
- an analysis of the remaining errors.

**Action.**
- Section II extended (II-A and II-B).
- A sentence on novelty has been added to the Introduction (Section I), and the contributions have been rewritten.

---

### R1.11 — Future work too general

> *The description of future work is overly general. Only cross dataset validation and synthetic data generation are mentioned without feasible technical roadmaps. It is advised to elaborate practical deployment bottlenecks, e.g., constructing geologically constrained synthetic thin section samples and optimizing inference threshold strategies.*

**Response.** The Conclusion now lists concrete next steps:
1. Test on thin sections from other formations, laboratories and microscopes.
2. Resample all micrographs to a common physical scale before cropping, which addresses the main source of error we found.
3. Annotate more broken ooids by searching additional thin sections for this class.
4. Generate synthetic grains under geological constraints, as in SynSection.
5. Replace the expert outlines with automatic segmentation.
6. Set the decision rule by logit adjustment, recalibrated for each new formation, instead of fixed or grid-searched thresholds.

[Arnaud: geological detail for steps 1 and 4.]

**Action.** Section VI rewritten.

---

## Reviewer 2

### Comments 1–3 (geological taxonomy, the ablation study, the micritisation interpretation)

> *Excellent integration of geological taxonomy into a deep learning pipeline, proving that domain knowledge can successfully guide architectural decomposition. The ablation study is thorough and compellingly demonstrates that architectural hierarchy alone cannot overcome extreme imbalance without targeted oversampling. The geological interpretation of peloid intraclast confusions driven by advanced micritisation adds strong domain credibility.*

**Response.** We thank the reviewer for these positive comments. We have to report that two of the points they mention changed with the new experiments.

**The ablation.** Reviewer 1 asked us to repeat the ablation on ten splits. On the original split, adding oversampling raised broken-ooid recall from one to four of the six test grains. Over ten splits, the oversampling factor had no measurable effect, and a class-weighted loss without oversampling performed as well. The single-split ablation therefore overstated the role of oversampling, and we have removed that claim.

**Micritisation.** Our new analysis (Section IV-H) shows that most peloid–intraclast errors come from the micrographs taken at higher resolution, which suggests an imaging effect rather than a purely geological one. Micritisation may still play a part, and we are checking this with expert scores (R1.9). We no longer present it as the main cause.

**The taxonomy-based architecture** is kept. It performs as well as a flat model, and its errors are easier to trace to a single decision.

**Action.**
- Sections V-A, V-B and V-C rewritten.
- The Figure 7 caption no longer states that micritisation caused each error.

---

### R2.1 — State explicitly that cross-formation testing is a necessary next step

> *Acknowledge more explicitly that because data is sourced entirely from one succession (Mupe Member), cross-formation testing is an essential next step to prove robustness against preparation and imaging variations.*

**Response.** [Arnaud; same text as R1.1, answered separately.] The resolution analysis in Section IV-H gives a concrete example of the imaging variation the reviewer mentions.

**Action.** Limitations (Section V-F) and Conclusion (Section VI), first next step.

---

### R2.2 — Temper the broken-ooid claims (N = 6, wide confidence intervals)

> *Explicitly temper claims regarding broken ooid recovery in the text by emphasizing the small test sample size N=6 and wide confidence intervals.*

**Response.** We agree and went through every statement about broken ooids in the paper.

- **Single-split figures removed.** The figures from the original split (16.7%, 66.7% and 83.3%, and "five of six") each differ by one grain. They have been removed from the abstract, the contributions and the conclusion.
- **Ten-split results added.** The paper now reports broken-ooid recall over ten splits (60 ± 27% for the final model, 53–63% for all models) and says directly that no model we tested recognises this class reliably.
- **Gradient-isolation claim removed.** We have also removed the claim that the hierarchy helps broken ooids by keeping peloid gradients away from the Stage 3 head. A flat model with oversampling reached the same broken-ooid recall as the hierarchical model (61.7% and 60.0%).

**Action.**
- Abstract, contributions (Section I) and Results (Section IV-G).
- Discussion (Sections V-A, V-B and the Limitations in V-F) and Conclusion (Section VI).
