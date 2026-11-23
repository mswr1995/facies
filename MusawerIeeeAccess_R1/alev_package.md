# IEEE Access resubmission (Access-2026-56207): our part, for Alev's review

Musawer, 23 November 2026

Dear Alev,

This document covers the reviewer points that Claude and I took on: R1.2 to R1.8, R1.10 (machine-learning literature) and R2.2. It has three parts.

1. A summary of the experiments and what they showed.
2. The decisions I need from you before I change the manuscript.
3. Draft answers to the reviewers for these points.

I have not changed the manuscript yet, neither in Overleaf nor locally. All experiments described below are finished. The results change the paper more than I expected, so I would like your agreement on the direction first. Once you agree, I will make the edits in Overleaf as tracked suggestions so you can accept or reject each one. A detailed list of the edits, section by section, is in `revision_changes.md`.

---

## 1. Summary of the experiments

### Why we had to repeat the experiments

All results in the submitted paper come from one train/validation/test split (seed 42). The test set of that split contains only 6 broken ooids and 21 intraclasts. With 6 broken ooids, one grain changes broken-ooid recall by 16.7 percentage points. The ablation in the paper (broken-ooid recall going from 16.7% to 66.7% to 83.3%) is therefore a change from one grain to four grains to five grains. Reviewer 1 pointed this out (R1.2) and also asked for several further comparisons:

- tuned thresholds (R1.3);
- stronger baselines (R1.4);
- different oversampling factors (R1.5);
- the curriculum phases tested one at a time (R1.7).

Reviewer 2 asked us to tone down the broken-ooid claims for the same reason (R2.2).

### How we repeated them

To answer these points properly, we repeated every experiment on 10 different random splits of the data. Each split keeps the same 60/20/20 proportions and the same class balance as the original one. For each model we report the mean and standard deviation over the 10 splits. When we compare two models, we use a paired Wilcoxon test: both models are trained on exactly the same 10 splits, and the test checks whether one is better on most of them, not only on average.

The main metric is balanced accuracy (BA), the average of the four per-class recalls, as in the submitted paper. We also report macro-F1, which takes precision into account as well. All runs were done on the same computer, about 330 training runs in total.

### What the repeated experiments showed

**The oversampling factor.** In the submitted model, each broken ooid is repeated 15 times per epoch. We trained the model with factors of 1, 5, 10, 15, 20 and 30. BA stayed between 74.6% and 77.8% with no trend, and no factor was clearly better than the others. The gap between training and validation accuracy, which indicates overfitting, was 5 to 11 points for every factor. So on this dataset the factor does not seem to matter.

**The four-phase curriculum.** We trained the model with all four phases, with all heads trained together from the start (no curriculum), and with each phase removed in turn:

- the full curriculum reached 74.6% BA;
- training everything together reached 78.2%, better on 8 of the 10 splits, although not significant (p = 0.06);
- removing a phase never made the model worse in a consistent way;
- the best checkpoint, chosen on validation, came from a different phase on different splits.

The curriculum therefore adds complexity without a measurable benefit.

**Focal loss and the hierarchy.** We trained a flat ResNet-18 (one head with four outputs) with several common methods for class imbalance. With a class-weighted cross-entropy loss, where each class is weighted by the inverse of its frequency, the flat model reached 80.5% BA. That is higher than our hierarchical model trained with the submitted recipe (76.2%, p = 0.04). Focal loss gave lower BA than class weighting in the flat model.

When we trained the hierarchical model with the same class-weighted loss, it reached 80.7%, the same as the flat model. This means the improvement comes from how the model is trained, not from the hierarchy. The hierarchy still has a use: when a grain is misclassified, we can see which of the three decisions went wrong. It does not, however, make the model more accurate.

**Patch cropping.** While looking at the errors, we noticed a problem with the patches. The paper cuts a fixed 96 × 96 pixel window around the centre of each grain. Grains larger than this window are cut off at the edges: 90% of intraclasts, 62% of ooids and 13% of peloids. We tried a different crop: a square around the whole grain with a 10% margin, resized to 96 × 96 pixels, so every grain is seen completely. This raised BA by about 2 to 3 points for both the flat and the hierarchical model. The gain was larger on the test sets than on the validation sets, so in the paper I would describe it as about 2 points.

### The model I propose for the revision

Based on these results, I propose the following model for the revised paper.

- **What stays the same:** the hierarchical ResNet-18 with three binary heads, and averaging over six orientations at test time.
- **What changes:**
  - patches are cropped around the whole grain;
  - each head is trained with a class-weighted binary cross-entropy loss;
  - all heads are trained together for 50 epochs.
- **What is removed:** focal loss, the 15× oversampling and the four-phase curriculum. They are still described in the paper, but as alternatives we tested, with their results.

### Testing the proposed model on new splits

There is one problem with choosing a model this way. We picked the patch crop and the training recipe after looking at test results on splits 0 to 9. A choice made like this can look better on those splits than it really is. This happened to me before with the hybrid gate in August: it gained 3.8 points on the first set of splits and only 1.6 points, not significant, on a second set.

To avoid this, I created 10 new splits (numbers 20 to 29) that had not been used for anything. Before running any model on them, I wrote down which models would be compared, which test would be used and what result would count as a confirmation, and saved this in the project repository with a date. Then each model was trained and tested once on the new splits:

| Model | BA (%) | Macro-F1 (%) | Broken-ooid recall (%) |
|---|---|---|---|
| Proposed model (hierarchical, whole-grain patches, weighted loss) | 80.3 ± 5.7 | 66.8 | 60 ± 27 |
| Flat model with the same patches and loss | 79.8 ± 5.6 | 68.8 | 63 ± 23 |
| Submitted model (focal loss, 15× oversampling, curriculum) | 75.0 ± 6.3 | 65.8 | 53 ± 23 |
| Submitted flat baseline (plain cross-entropy) | 71.0 ± 6.0 | 73.2 | 53 ± 25 |

The proposed model reached higher BA than the submitted model on all 10 new splits (+5.3 points on average, p = 0.002), so the planned test was passed. It was not better than the flat model trained the same way (p = 0.63), which agrees with what we saw before.

### Weaknesses we have to report

There are two results the paper has to report clearly.

**Macro-F1 did not improve.** The proposed model has about the same macro-F1 as the submitted model, and the plain flat baseline has a higher macro-F1 than all the others. The reason is a trade-off between finding rare grains and false alarms. The proposed model finds more intraclasts and ooids, but it also labels about 32 peloids per split as intraclasts, so only about 35% of its intraclast predictions are correct. The plain flat baseline rarely predicts the rare classes at all. As a result it has few false alarms, but it misses half of the intraclasts. BA rewards finding the rare grains; macro-F1 also penalises false alarms.

**Broken ooids are still not detected reliably.** No model is reliable on this class: recall is between 53% and 63% on average, and it ranges from 17% to 100% depending on the split. There are only 29 broken ooids in the whole dataset, which is too few to train or test this class well.

### What this means for the paper

The submitted paper argues that the hierarchy, focal loss, oversampling and the curriculum together solve the class imbalance. The repeated experiments do not support this. The revised paper would instead report three things:

1. Cropping the patch around the whole grain improves the results.
2. The common imbalance methods (focal loss, the oversampling factor, the curriculum) bring no measurable gain on this dataset when tested over repeated splits.
3. The hierarchical model performs as well as a flat model, and its errors are easier to trace to a single decision.

The main result changes from 83.5% BA on one split to 80.3 ± 5.7% on ten new splits. The number is lower, but it is based on much more data and is what a reader can expect from the model.

In the manuscript I will describe this model simply as our model, without calling it "new" or "improved", and the earlier recipe appears as one of the alternatives we tested. The response letter is where we explain to the reviewers what changed from the submitted version and why.

---

## 2. Decisions I need from you

**D1. Changing the model and the main claims as described above.**
I suggest we do this. Keeping the submitted claims would mean reporting results that our own repeated experiments contradict, and the reviewers asked for exactly these experiments.

**D2. The title.**
I suggest we keep it. "Hierarchical Deep Learning for Carbonate Grain Classification in Petrographic Thin Sections Under Severe Class Imbalance" still describes the paper correctly.

**D3. Saying in the abstract that macro-F1 did not improve.**
I suggest we say it. A reviewer can calculate it from the confusion matrix, and it is better that we explain it ourselves.

**D4. Reorganising the Results section into one subsection per reviewer point.**
I suggest we do this. It makes it easy for the reviewers to find the answer to each of their comments.

**D5. The opening paragraph of the response letter (part 3 below).**
It explains that some results Reviewer 2 praised no longer hold. I think it is better to say this at the start than to let the reviewers find it themselves, especially as we can only resubmit once.

**D6. Train/test split.**
We split the data by grain, so grains from the same micrograph can appear in both training and test sets. I suggest we mention this as a limitation without running a further experiment, as all images come from the same formation.

We are still waiting on Arnaud for the following:

- R1.1 and R2.1: whether thin sections from other formations are available, and otherwise the wording of the limitation;
- R1.9: micritisation scores for the misclassified grains;
- R1.11: the geological part of the future-work plan;
- R1.10: recent carbonate geology references;
- whether the micrographs of 1204 × 903 and 1280 × 960 pixels have the same scale (µm per pixel).

---

## 3. Draft answers to the reviewers (our points)

**Please note:** the answers are written as they would appear in the final letter, so they describe the manuscript changes in the past tense ("removed", "added", "rewritten"). These manuscript changes have not been made yet; they are what I plan to do after your agreement. The experiments and numbers, however, are finished. Each "Action (planned)" line lists the manuscript change for that point.

The answers follow the IEEE template: the reviewer's concern, our response, and the action taken in the manuscript. Section, table and figure numbers are marked [X] and will be filled in after the Overleaf edits. Points that depend on Arnaud are marked as such.

### Opening paragraph

> We thank both reviewers for their careful reading and helpful comments. Reviewer 1 asked us to repeat the experiments on several data splits (R1.2), to compare with stronger baselines (R1.4), and to test the oversampling factor and the curriculum phases separately (R1.5, R1.7). We repeated all experiments on ten stratified splits and compared the models with paired tests. These experiments changed some of our conclusions. Several effects that we had seen on the original single split did not appear consistently across the ten splits. The oversampling factor and the staged curriculum did not improve the results, and focal loss performed worse than a class-weighted loss. The hierarchical model performed as well as a flat model trained with a class-weighted loss, but not better.
>
> One change improved the results across the splits: cropping each patch around the whole grain instead of a fixed window around its centre. The fixed window had cut off most of the large grains. We therefore revised the training method and the claims of the paper. The revised model keeps the hierarchical architecture but uses whole-grain patches and a class-weighted loss, with all heads trained together. We fixed this design and then tested it on ten further splits that had not been used before. It reached 80.3 ± 5.7% balanced accuracy, compared with 75.0 ± 6.3% for the training method of the submitted version, and was better on all ten splits (p = 0.002).
>
> Reviewer 2 found the original ablation study and the micritisation explanation convincing. With the larger set of experiments, we no longer think these conclusions hold as they were stated. We explain the changes in our answers to R2.2 and R1.8 below.

### Reviewer 1

**R1.1. Generalisation beyond a single succession.**
*[To be completed with Arnaud: other formations if available, otherwise an expanded limitation.]*

---

**R1.2. Only six broken ooids in the test set; report the mean and standard deviation over repeated splits.**

*Response.* We agree that six test grains are not enough to estimate recall for this class. In the revised paper, all results are reported as mean ± standard deviation over ten repeated stratified splits. The final model is evaluated on ten further splits that were not used while developing it. On these splits its broken-ooid recall is 60 ± 27%. The other models we tested reach 53% to 63%, and on individual splits the recall ranges from 17% to 100%. With only 29 broken ooids in the dataset, none of the models detects this class reliably, and the revised paper states this.

*Action (planned).*
- New Table [X] reports per-class recall as mean ± standard deviation for all models.
- Broken ooids are discussed in a separate subsection, Section [X].
- The single-split broken-ooid percentages have been removed from the abstract, the contributions and the conclusion (see also R2.2).

---

**R1.3. Fixed thresholds of 0.5; tune them on the validation set.**

*Response.* For each of the ten splits, we searched the thresholds of the three heads on the validation set (values from 0.05 to 0.95) and applied the best combination once to the test set. On average, tuning increased balanced accuracy by 2.7 points (78.9% compared with 76.2%), with an improvement on 7 of the 10 splits (p = 0.049).

However, the selected thresholds varied widely between splits, from 0.45 to 0.85 for the first head and from 0.45 to 0.95 for the third. On the original split, tuning reduced test balanced accuracy from 83.5% to 75.5%. Each validation set contains only about 20 intraclasts and 6 broken ooids, so the tuned thresholds depend heavily on these few grains. For this reason we keep 0.5 as the default and report threshold tuning as an additional analysis. In the future-work section we mention logit adjustment (Menon et al., 2021), which sets the decision rule from class frequencies rather than searching for it on a small validation set.

*Action (planned).*
- New Section [X] and Table [X] show the selected thresholds for each split and balanced accuracy with and without tuning.
- The limitation about untuned thresholds has been removed.
- Logit adjustment has been added to the future-work section (see R1.11).

---

**R1.4. Missing baselines for class imbalance (reweighting, SMOTE, improved loss functions).**

*Response.* We added six flat ResNet-18 baselines, trained and tested on the same ten splits. Their mean balanced accuracies are below. For comparison, the hierarchical model trained with the submitted method reached 76.2%.

| Flat ResNet-18 baseline | Mean BA (%) |
|---|---|
| Plain cross-entropy | 73.8 |
| Class-weighted cross-entropy | 80.5 |
| Focal loss | 71.1 |
| Cross-entropy with oversampling | 77.4 |
| Focal loss with oversampling | 75.4 |
| SMOTE applied to the 512-dimensional features | 72.8 |

The class-weighted flat model was better than the submitted hierarchical model (p = 0.04). We then trained the hierarchical model with the same class-weighted loss. It reached 80.7%, the same as the flat model. The difference between the models therefore comes from the training method, not from the hierarchy. This agrees with Kang et al. (2020), who found that the way a classifier is balanced can matter more than the model architecture.

In the revised paper we present the hierarchy for what it does provide. Each error can be traced to one of the three binary decisions, which makes the errors easier to analyse. This is in line with Bertinetto et al. (2020), who discuss class hierarchies as a way to control which mistakes a model makes.

*Action (planned).*
- New Table [X] lists all baselines with mean ± standard deviation and paired Wilcoxon p-values.
- Section [X] in the Methods describes each baseline.
- The comparison between the flat and hierarchical models in the Discussion, Section [X], has been rewritten.
- References added: Cui et al. (2019), Kang et al. (2020), Bertinetto et al. (2020) and Zhang et al. (2023).

---

**R1.5. No ablation of the oversampling factor.**

*Response.* While preparing this ablation, we found that our description of the sampler was incomplete. Each batch of 32 grains contains 16 peloids, 8 intraclasts and 8 grains from the ooid group (ooids and broken ooids). The broken ooids are repeated K times within the ooid group. As a result, intraclasts are also oversampled: they make up 25% of each batch but only 3.9% of the data. The number of batches per epoch also depends on K (12 batches for K = 1 and 27 for K = 15). The revised Methods section describes this correctly.

We then trained the model with K = 1, 5, 10, 15, 20 and 30 on the ten splits. To make sure that differences came from K and not from the length of the epoch, we also ran every factor with a fixed epoch length of 27 batches. With the fixed epoch length, balanced accuracy was between 74.6% and 77.8% for all factors, with no trend. The highest value, at K = 30, was not significant once the number of factors compared is taken into account. The gap between training and validation balanced accuracy was between 5 and 11 points for every factor, so higher factors did not lead to more overfitting. This agrees with Buda et al. (2018), who found that oversampling does not cause overfitting in convolutional networks. Because the factor made no measurable difference, the final model uses class weights in the loss instead of oversampling.

*Action (planned).*
- The sampler is now described correctly in Section [X].
- New Table [X] gives balanced accuracy, broken-ooid recall and the training–validation gap for each factor.
- Oversampling is now presented as one of the alternatives we tested.

---

**R1.6. Discuss the extension of these modules to remote sensing (references [1] and [2]).**

*Response.* We agree that a comparison with remote sensing is useful and have added a short paragraph. We read both suggested papers. They deal with image formation for synthetic aperture sonar (chirp scaling and range migration algorithms) rather than image classification, so we could not relate them to the methods in our paper. Instead, the new paragraph discusses remote-sensing classification studies that use the same three ideas:

- Sen and Keles (2022) used a two-level hierarchical classifier on the NWPU-RESISC45 dataset. Errors made at the first level carried over to the second, so the hierarchical model did not outperform a flat model, which is similar to what we observe.
- Bai et al. (2022) used a calibrated focal loss for imbalanced semantic labelling of aerial images.
- Bhat et al. (2021) used curriculum training for remote-sensing image classification.

*Action (planned).* New paragraph in Section [X], with three references.

---

**R1.7. The curriculum phases were not tested individually.**

*Response.* On the ten splits, we compared the full four-phase schedule with training all heads and the backbone together from the start, and with four schedules that each leave out one phase:

| Training schedule | Mean BA (%) |
|---|---|
| Full four-phase schedule | 74.6 |
| All heads trained together | 78.2 |
| Without phase 1 | 79.3 |
| Without phase 2 | 75.3 |
| Without phase 3 | 74.3 |
| Without phase 4 | 77.7 |

Training all heads together was better than the full schedule on 8 of the 10 splits, but the difference was not significant (p = 0.06). Removing a single phase never made the results consistently worse, so none of the phases made a clear positive contribution. The best checkpoint, chosen on the validation set, came from a different phase on different splits.

We note that training on the Apple GPU is not exactly repeatable: two runs with the same settings can differ by about 2 points of balanced accuracy. This is why we compare averages over the ten splits rather than single runs. Since the curriculum did not improve the results, the final model trains all heads together.

*Action (planned).*
- New Table [X] gives every schedule with mean ± standard deviation, p-values and the phase in which the best checkpoint was found.
- The curriculum is now presented as one of the alternatives we tested.
- Figure 3 (training curve over the four phases) has been removed.

---

**R1.8. The feature analysis uses only t-SNE; apply Grad-CAM to misclassified grains.**

*Response.* We added Grad-CAM heatmaps for the head that made each decision, for both correct and misclassified grains of every class. Together with the heatmaps, we looked at the size of the misclassified grains.

The most common error is a peloid predicted as an intraclast, and these peloids are unusually large. Their median area is 8,256 pixels, compared with 1,345 pixels for correctly classified peloids and 7,344 pixels for intraclasts. Peloids smaller than 4,000 pixels were almost never misclassified, while 61% of peloids larger than 8,000 pixels were. We first thought the errors might come from the fixed crop cutting off large grains. However, the whole-grain patches did not reduce them. This suggests that in this dataset the model relies strongly on grain size, and that large peloids resemble intraclasts in size. Because of this, we no longer present micritisation as the main cause of the peloid–intraclast confusion (see also R1.9 and R2.2).

*Action (planned).*
- New Figure [X] shows Grad-CAM heatmaps for correct and misclassified grains of each class.
- New Section [X] presents the error analysis by grain size.
- The caption of Figure 6 no longer states that micritisation caused each error.

*Note for Alev: the Grad-CAM and size analysis were done on the submitted model (seed 42). I will repeat them on the final model before resubmission. I expect the size result to hold, because the same errors still occur.*

---

**R1.9. Error rates for different degrees of micritisation.**
*[To be completed with Arnaud. Arnaud scores micritisation for the misclassified grains and a matched sample of correctly classified grains, and we calculate the error rate for each score.]*

---

**R1.10. Related work is incomplete and the novelty is unclear.**

*Response.* We added recent work on learning with imbalanced classes:

- the survey of long-tailed learning by Zhang et al. (2023);
- the study of oversampling in convolutional networks by Buda et al. (2018);
- class-balanced loss (Cui et al., 2019);
- LDAM loss (Cao et al., 2019);
- decoupled training of the features and the classifier (Kang et al., 2020);
- logit adjustment (Menon et al., 2021).

We also added work on hierarchical classification (Bertinetto et al., 2020) and a recent convolutional network study on mineral images (Kim et al., 2025). *[Arnaud: recent carbonate geology references.]*

We now state the novelty of the paper explicitly. Hierarchical classifiers, focal loss and oversampling are existing methods, and we do not claim them as our contribution. The contributions of the paper are:

- an expert-annotated dataset of carbonate grains;
- a test, repeated over many splits, of whether these methods help on a small and very imbalanced petrographic dataset;
- the effect of how the grain patches are cropped;
- an analysis of the remaining errors.

*Action (planned).*
- Related Work, Section [X], extended with eight references, each checked by DOI.
- A sentence on novelty added to the Introduction, and the list of contributions rewritten.

---

**R1.11. The future work is too general.**
*[To be completed with Arnaud.]* Our proposed outline:

1. Testing the model on thin sections from another formation, imaged with a different microscope.
2. Targeted annotation of more broken ooids.
3. Generating synthetic grains under geological constraints.
4. Replacing the hand-drawn grain outlines with automatic segmentation.
5. Setting the decision thresholds by logit adjustment for each formation, instead of using fixed thresholds.

### Reviewer 2

**Comments 1 to 3 (on the geological taxonomy, the ablation study and the micritisation interpretation).**

*Response.* We thank the reviewer for the positive comments.

The architecture based on the geological taxonomy is kept in the revised paper.

Regarding the ablation study, we repeated it on ten splits as Reviewer 1 requested. On the original split, oversampling appeared necessary for the model to recognise broken ooids. Across the ten splits, the oversampling factor had no measurable effect, and a class-weighted loss without oversampling performed equally well.

Regarding micritisation, the Grad-CAM and grain-size analysis (R1.8) show that most peloid–intraclast errors involve large peloids. Micritisation may still play a role, and we are checking this with expert scores (R1.9). We no longer present it as the main cause.

Both changes are explained in the opening paragraph of this letter.

*Action (planned).* Sections [X] and [X] of the Discussion rewritten.

---

**R2.1. State more explicitly that testing on other formations is a necessary next step.**
*[To be completed with Arnaud; same text as R1.1, answered separately.]*

---

**R2.2. Tone down the claims about broken ooids, given N = 6 and the wide confidence intervals.**

*Response.* We agree and have checked every statement about broken ooids in the paper.

- **Single-split figures removed.** The figures from the original split (16.7%, 66.7% and 83.3%, and "five of six") differ from each other by one grain each. They have been removed from the abstract, the contributions and the conclusion. Where the original split is still mentioned, we give the number of grains together with the Wilson confidence interval.
- **Ten-split result added.** The paper now reports broken-ooid recall over ten splits (60 ± 27% for the final model) and states that none of the models we tested detects this class reliably.
- **Hierarchy claim removed.** We have also removed the claim that the hierarchy helps with broken ooids by separating the training signal of each head. A flat model with oversampling reached the same broken-ooid recall (61.7% compared with 60.0%).

*Action (planned).* Fourteen statements were changed, in the abstract, the contributions, the Results, the Discussion (Sections 5.1, 5.2 and Limitations) and the Conclusion. The full list is in `claims_audit_r22.md`.

---

## Next steps after your agreement

1. Produce the final tables with a script that reads the results files directly, so no number is typed by hand.
2. Redo the figures for the final model: precision–recall curves, Grad-CAM, misclassified grains and patch examples; the t-SNE figure is either redone or removed.
3. Make the manuscript edits in Overleaf as tracked suggestions, section by section.
4. Fill in the section, table and figure numbers in the response letter.
5. Add Arnaud's parts. You then combine the letter and submit.

Best regards,
Musawer
