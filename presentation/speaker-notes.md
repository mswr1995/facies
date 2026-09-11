# Speaker notes — UBMK 2026

16 main slides · 15-minute target · 5 minutes reserved for questions. Slide 17 is visible references; slides 18–25 are optional hidden backup.

The timings include pauses and pointing to figures. Rehearse aloud rather than reading the notes word for word.

## 01. Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images

**Timing: 0:00–0:28**

Good morning. I am presenting our work on hierarchical deep learning for carbonate grain classification, carried out at Kocaeli University with Arnaud Gallois, a geologist in Geological Engineering, and Alev Mutlu in Computer Engineering. Our question is how to recognize rare grain types when most examples belong to one class. We combine a geological decision structure with learning strategies for severe class imbalance.

**Delivery:** Introduce yourself naturally. Point to the grain images as you name the application.

## 02. Tiny grains carry geological information

**Timing: 0:28–1:12**

A thin section is a very thin slice of rock examined under a microscope. Sedimentologists identify individual grains using their shape, internal texture, and boundaries. These observations help characterize carbonate rocks and interpret their geological history. The difficulty is that the useful visual evidence can be subtle. Micritisation can obscure the original internal structure, so different grain types may look similar. We study the classification step after an expert has marked the grain boundaries. This is a collaboration between computer engineering and sedimentology.

**Delivery:** Explain thin sections before using geological terminology. Spend a moment on each visual cue.

## 03. Four classes, subtle visual differences

**Timing: 1:12–1:54**

These are real masked patches from our dataset. Peloids are commonly rounded grains with micritic interiors. Ooids can show a coated or concentric internal structure. Broken ooids retain only part of an ooid, while intraclasts are fragments of carbonate sediment. These descriptions guide interpretation, but no single cue reliably separates every example. Alteration and the sectioning plane can hide the expected appearance. The network receives a 96 by 96 RGB image and must assign one of these four labels.

**Delivery:** Point across the four classes. The displayed patches are examples, not a diagnostic rulebook.

## 04. A high accuracy can hide rare-class failure

**Timing: 1:54–2:40**

The dataset contains 2,642 annotated grains from 18 micrographs. Peloids account for 87.1 percent, while there are only 29 broken ooids in the entire dataset. This means that a classifier predicting peloid for every grain would already obtain about 87 percent overall accuracy. Yet it would recover none of the three minority classes. That is why we focus on balanced accuracy, which gives each class equal importance through its recall. The objective is useful recovery of every grain class, not simply a high percentage of correct majority predictions.

**Delivery:** Pause after the 87.1% majority-only example. Explain why this motivates balanced accuracy.

## 05. From expert annotations to grain predictions

**Timing: 2:40–3:49**

The first panel is a real plane-polarised-light micrograph from the Mupe Member in Dorset, southern Britain. Pause on it: the grains touch each other and many boundaries are genuinely ambiguous, which is why an expert has to draw them. The second panel is the same field with the expert LabelMe polygons, coloured by class. One ooid is ringed in white. The third panel is that same ooid after processing: a 96 by 96 crop centred on the annotation, with every pixel outside the polygon set to zero. That black surround is the mask, and it is what keeps the network on the grain rather than the surrounding cement. Only then does the classifier see anything. Say plainly that a human draws the outline first, so the scope of the contribution is clear.

**Delivery:** Point at the first panel and let them look. Then follow the ringed ooid into panel three. Make the expert-mask input explicit.

## 06. Replace one four-way choice with three decisions

**Timing: 3:49–5:09**

Read this as a decision tree. Every grain enters at the top. The first decision asks whether it is a peloid: if yes it leaves the tree immediately, and roughly seven grains in eight do exactly that. If no, it moves right to the second decision, which separates ooid-like grains from intraclasts. Ooid-like grains move right again to the third decision, which separates intact from broken ooids. Each head compares its output against a 0.5 threshold, and a grain stops at the first terminal class it reaches. The point of the shape is the bottom-right corner: the rarest class gets its own dedicated decision instead of competing against peloids in a single four-way choice. During training the later heads see only their own branch. Because the decisions chain, an error high in the tree changes the final class, which is why we evaluate the whole pipeline together rather than head by head.

**Delivery:** Trace one broken-ooid example down the right edge of the tree through all three decisions. Then trace a peloid, which stops at the first.

## 07. Each head learns only from its relevant grain labels

**Timing: 5:09–6:24**

A shared ResNet-18 produces one 512-dimensional feature vector per patch, and each head is a small classifier on top of it: 512 to 128 to 1, with dropout 0.3. This table shows the actual training targets. Head 1 receives every grain: peloid is one and all other classes are zero. Head 2 receives only non-peloids: ooid-like grains are one and intraclasts are zero. Head 3 receives only ooid-like grains: intact ooid is one and broken ooid is zero. A dash means the example is excluded from that head’s loss. Eligibility is determined by the expert label, not by an upstream prediction. This matters because an early prediction error does not remove a correctly labeled training example from a later head. Active head losses are averaged over their eligible examples and summed; their gradients reach the shared backbone when its parameters are trainable.

**Delivery:** Trace the broken-ooid row: zero, one, zero. Then trace a peloid: Head 1 only. Zero is a valid target, not an exclusion.

## 08. Rebuild the batch so rare grains are seen repeatedly

**Timing: 6:24–7:24**

The natural training split has 1,380 peloids, 126 ooids, 17 broken ooids, and 62 intraclasts. The sampler does more than repeat one class. Every 32-grain batch contains 16 peloids, eight intraclasts, and eight ooid-like grains. Within the ooid-like pool, each of the 17 broken-ooid indices is repeated 15 times, alongside the 126 intact ooid indices. That changes the probability of drawing a broken ooid. The right-hand grid is an illustrative batch with three ooids and five broken ooids; that final mix varies by draw. The expected number of broken ooids is about 5.35 per batch. Augmentations change the view of the repeated real patches. The same batch construction is used in all four phases.

**Delivery:** Point to the three fixed groups: 16, 8, and 8. Make clear that 15× describes repetition within the ooid-like pool.

## 09. Focal loss reduces the influence of easy examples

**Timing: 7:24–8:40**

For each eligible example, focal loss multiplies the usual negative log probability by two weights. Here q is the probability assigned to the correct binary label. Alpha is the class weight, and we set it per head: 0.25 at Head 1, 0.50 at Head 2, 0.75 at Head 3. The modulation factor, one minus q squared, reduces the influence of easy examples. Squared because gamma is two. A prediction assigning 0.9 to the correct label is scaled by 0.01, while one assigning only 0.2 is scaled by 0.64, so the hard example counts sixty-four times more than the easy one. These are the modulation factors alone, not the full losses. We average each active head’s loss over its eligible grains and add the head means. Class weighting and sampling are separate mechanisms; alpha is not automatically a weight for whichever grain class is rare.

**Delivery:** Explain q first, then alpha, then the modulation term. Say q out loud, not p-t: q is what is on the slide. Compare the two example values. Use Backup G for exact class-weight conventions.

## 10. Four phases control which parameters are updated

**Timing: 8:40–9:59**

The table shows which learnable parameters each phase updates. Throughout, the optimizer is AdamW with weight decay 0.0001 and a batch size of 32; only the learning rate and the frozen set change between phases. In the first ten epochs, backbone parameters are frozen and all three heads learn. In the next fifteen epochs, the backbone and Head 1 are updated using only the first loss. During the third phase, Head 1 is frozen while the backbone and Heads 2 and 3 are updated from the later losses. The backbone is not frozen in this phase. Finally, all parameters are fine-tuned jointly with a smaller learning rate. Sampling is the same across phases. The best checkpoint is selected by validation balanced accuracy across the entire run, rather than automatically choosing the final epoch. In this implementation, frozen refers to parameter gradients; BatchNorm running statistics can still change in training mode.

**Delivery:** Walk down the backbone row, then Head 1. Explain why Phase 3 can still change shared features.

## 11. Evaluate the classes equally

**Timing: 9:59–10:47**

We use a stratified 60, 20, 20 percent split for training, validation, and testing. The original test set has 529 grains, including six broken ooids. Balanced accuracy is the average of the four class recalls. Overall accuracy measures the fraction of all grains classified correctly, so it is strongly influenced by peloids. At inference, we also use six geometric views: the original patch, two flips, and rotations of 90, 180, and 270 degrees. We compare configurations on the same split and report repeated-split results to examine sensitivity to the particular split.

**Delivery:** Define recall as how many true members of a class are recovered.

## 12. Minority recovery improves across the pipeline

**Timing: 10:47–11:38**

This chart shows balanced accuracy for the four hierarchical configurations in the paper. Without oversampling, balanced accuracy is 63.3 percent and the model recovers one of the six broken ooids. Adding oversampling raises balanced accuracy to 77.7 percent and recovers four. Test-time augmentation brings balanced accuracy to 80 percent. The full staged configuration reaches 83.5 percent and recovers five of the six broken ooids. Its overall accuracy is 92.1 percent. The main message is improved minority recovery within the hierarchy. There is also a tradeoff: the full configuration does not have the highest overall accuracy of the ablations.

**Delivery:** Read the trend, not every number. Point out that 83.3% broken-ooid recall means five of six.

## 13. A modest BA gain comes with lower overall accuracy

**Timing: 11:38–12:39**

The comparison shows a tradeoff. Across ten paired stratified splits, the hierarchy has a mean balanced accuracy of 75.51 percent compared with 72.83 percent for the flat model. However, its overall accuracy falls from 93.33 to 88.79 percent. These are means and standard deviations across the same ten splits. The balanced-accuracy gain is not statistically significant in the paired t-test or Wilcoxon test. The overall-accuracy decrease has a nominal paired t-test p-value of 0.0098. Because the repeated splits overlap, those tests are exploratory rather than definitive evidence of generalization. On the original split, the flat model also has higher balanced accuracy. The hierarchy should therefore be presented as a particular recall tradeoff, not an across-the-board improvement.

**Delivery:** Show both metrics. Say clearly that BA superiority is not established; Backup C gives the tests.

## 14. Half the errors cross the peloid–intraclast boundary

**Timing: 12:39–13:34**

This is the confusion matrix reproduced from the full-model checkpoint on the 529-grain test set, using the same six-view inference procedure. Rows show the true class and columns the prediction. The diagonal contains correct predictions. The largest error direction is 18 peloids predicted as intraclasts; three intraclasts are predicted as peloids. Together these account for 21 of the 42 errors. On the right are actual misclassified test patches from those two directions, not illustrative training images. Similar micritic appearance is one plausible explanation, although this matrix does not by itself establish why each error occurred. The model still recovers five of six broken ooids.

**Delivery:** Orient the audience to rows and columns. Point to 18 and 3, then to the corresponding error examples.

## 15. A focused benchmark, with a clear next step

**Timing: 13:34–14:19**

This study is a focused proof of concept on a small geological dataset. The test set contains only six broken ooids, and all material comes from one carbonate succession. The workflow also assumes that expert grain masks are available. These boundaries matter when interpreting the results. The next priority is independent evaluation on other formations and imaging conditions. We also want to examine validation-calibrated routing thresholds and a more complete workflow for assisting petrographic analysis. The broader aim is a reliable tool that supports expert interpretation.

**Delivery:** Keep this constructive. Explain what the current study establishes and what comes next.

## 16. Geological structure + attention to rare grains

**Timing: 14:19–15:00**

To conclude, our study combines a geological hierarchy with imbalance-aware learning. First, three binary decisions organize the task around meaningful grain groups. Second, targeted sampling and staged training improve minority recovery within that hierarchy. Third, repeated evaluation is essential because rare-class results can change substantially with the split. The full model reports 83.5 percent balanced accuracy and recovers five of the six broken ooids on the original test set. Thank you for your attention. I welcome your questions.

**Delivery:** Finish on the three messages. Pause and invite questions; keep this slide visible.

## 17. Selected references

**Timing: Backup / not timed**

References supporting the slides. Keep this available after the conclusion; it does not need to be read during the talk.

**Delivery:** Use short source citations in the slide footers; the full bibliography remains in the paper.

## 18. Full ablation results

**Timing: Backup / not timed**

Use this slide if asked about the per-class tradeoffs. The values reproduce Table II of the paper. Balanced accuracy is the mean of the four recalls. The staged configuration improves broken-ooid and intraclast recall relative to the preceding row, while reducing peloid and ooid recall.

**Delivery:** Do not present routinely. Use only to answer a relevant question.

## 19. Training and inference at a glance

**Timing: Backup / not timed**

The paper uses a shared ImageNet-initialized ResNet-18, three 512-to-128-to-1 heads, dropout of 0.3, and AdamW with weight decay of 0.0001. Four phases use 10, 15, 15, and 10 epochs. The learning rates are 0.001, 0.0001, 0.0001, and 0.00001. Broken ooids are repeated 15 times in the ooid-like sampling pool. Routing thresholds are fixed at 0.5. Focal-loss balancing parameters are defined per head. The implementation averages head logits across the six inference transformations before routing.

**Delivery:** Use this slide for specific implementation questions. The details need not be memorised.

## 20. Paired results: the gain is metric-dependent

**Timing: Backup / not timed**

For balanced accuracy, the two-sided paired t-test gives p = 0.0868 and the two-sided Wilcoxon signed-rank test gives p = 0.1309. The hierarchy wins seven of ten splits. These results do not establish a BA advantage at the conventional 0.05 level. For overall accuracy, the paired t-test gives p = 0.0098 and the Wilcoxon test gives p = 0.0039; the hierarchy loses nine splits and ties one. Thus the nominal tests indicate an OA decrease. These are exploratory, uncorrected paired tests on overlapping stratified splits. Pairing matches the methods within each split, but it does not make the splits independent. We should not treat these p-values as definitive population-level evidence.

**Delivery:** If asked whether the model is better, answer: higher mean BA here, lower OA, and no established BA superiority.

## 21. Questions we expect

**Timing: Backup / not timed**

Why a hierarchy? It provides a geological organization of the task and a dedicated intact-versus-broken decision. Why ResNet-18? It gives a compact pretrained backbone for a small dataset; we do not claim it is the optimal architecture. Does the hierarchy always beat a flat model? No. The original split favours the flat model on balanced accuracy, while the repeated comparison gives the hierarchy a modestly higher mean. Can it run on a new thin section automatically? The evaluated workflow uses expert masks and requires further independent evaluation. Did a larger backbone or an ensemble help? No. On the original split an EfficientNet variant reached 59.0 per cent balanced accuracy and a five-model ensemble reached 73.5 per cent, both below the hierarchical model at 83.5 per cent, so capacity was not the limiting factor.

**Delivery:** Answer directly in one or two sentences, then add detail if requested.

## 22. The tradeoff is visible on individual paired splits

**Timing: Backup / not timed**

Each point is hierarchy minus flat performance on one matched split, in percentage points. Positive values favour the hierarchy. The left panel shows balanced accuracy: seven gains and three losses. The right panel shows overall accuracy: nine losses and one tie. The vertical zero line makes the direction clear. This is a descriptive view of the same ten comparisons behind the summary table and tests; it is not an additional independent experiment.

**Delivery:** Use with Backup C when asked whether the mean hides variability.

## 23. Validation selects the checkpoint across all four phases

**Timing: Backup / not timed**

This is the recorded validation balanced accuracy from the original combined-model training history. The coloured regions mark the four scheduled phases. The best validation score is approximately 82.7 percent at global epoch 28, during Phase 3. The evaluation therefore uses the best-validation checkpoint, rather than the epoch-50 state. This curve describes the observed run. It does not by itself prove the benefit of staged training; the ablation comparison is the relevant comparative evidence. The checkpoint used for the verified test matrix was independently re-evaluated.

**Delivery:** Explain the vertical marker before discussing the phase changes. Do not call this a test-set curve.

## 24. Class weights and loss reduction are explicit

**Timing: Backup / not timed**

The binary focal implementation assigns alpha to label one and one minus alpha to label zero. Head 1 weights peloids by 0.25 and non-peloids by 0.75. Head 2 uses equal weights. Head 3 weights intact ooids by 0.75 and broken ooids by 0.25. Therefore the Stage 3 alpha setting does not itself favour broken ooids; their sampling exposure is increased separately. Gamma equals two for all heads. Each head’s loss is averaged over its eligible examples in the batch, and the active head means are added with equal coefficients. Only Head 1 is active in Phase 2, and only Heads 2 and 3 in Phase 3. The backbone stays trainable in Phase 3. Freezing parameters does not stop BatchNorm running-statistic updates under model.train().

**Delivery:** Use for questions about the target convention, loss weighting, masked gradients, or frozen parameters.

## 25. The shared feature vector feeds three independent heads

**Timing: Backup / not timed**

A 96 by 96 RGB patch enters an ImageNet-initialized ResNet-18 with its original classifier removed. The 512-dimensional feature vector feeds three independent multilayer perceptrons. Each head has a 128-unit hidden layer, ReLU, dropout of 0.3, and a single logit. Training masks determine which examples contribute to each loss. At inference, sigmoid outputs are routed through the geological tree. The heads do not pass their outputs as inputs to one another.

**Delivery:** Use this diagram to distinguish shared features, masked training supervision, and inference routing.