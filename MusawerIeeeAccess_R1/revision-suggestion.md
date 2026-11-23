# IEEE Access resubmission (Access-2026-56207): proposed manuscript changes, our part

Musawer, 23 November 2026

## Short explanation

The reviewers asked us to repeat the experiments on several data splits (R1.2), add stronger baselines (R1.4), and test the oversampling factor (R1.5) and the curriculum phases (R1.7) one by one. We repeated everything on 10 random stratified splits and compared models with paired Wilcoxon tests. The results do not support several claims of the submitted paper:

- The oversampling factor and the four-phase curriculum make no measurable difference.
- Focal loss is worse than a simple class-weighted loss.
- The hierarchy is not better than a flat model trained in the same way.

One change clearly helped. The submitted patches are a fixed 96 × 96 px window around the grain centre, which cuts off 90% of intraclasts and 62% of ooids. Cropping around the whole grain instead raised balanced accuracy (BA) by 2 to 3 points.

We therefore propose that the revised paper uses the same hierarchical network with:

- whole-grain patches;
- a class-weighted loss;
- all heads trained together.

To check this choice fairly, I tested it once on 10 new splits that had not been used before. It reached 80.3 ± 5.7% BA, against 75.0 ± 6.3% for the submitted training recipe, and was better on all 10 splits (p = 0.002). Macro-F1 did not improve, and broken ooids remain unreliable for every model (about 60 ± 27% recall), so the paper has to say both.

Below are the exact changes I propose, file by file, with line numbers from the submitted version. "Now" is the current text; "New" is the replacement, in LaTeX, ready to paste. Nothing has been changed yet, either locally or in Overleaf. After your OK, I enter these as tracked suggestions in Overleaf.

Numbers marked ⟨…⟩ are still to be computed for the final model. Points that need Arnaud are marked *[Arnaud]*. The draft response letter for our points is in `response_our_part.md`.

**Please decide:**

- **D1.** The model and claim change as above.
- **D2.** Keep the title.
- **D3.** Mention in the abstract that macro-F1 did not improve.
- **D4.** Results reorganised with one subsection per reviewer point.

---

## 1. Abstract and keywords (`access.tex`)

**1.1 Abstract — replace the whole abstract.**

Now: "Accurate classification of carbonate grains … under limited and highly imbalanced data conditions."

New:
```latex
Accurate classification of carbonate grains in petrographic thin-section images is difficult because grain types look alike, annotated data are scarce and the classes are severely imbalanced. This study classifies four carbonate grain types (peloids, ooids, intraclasts and broken ooids) in 2,642 annotated grains from 18 micrographs of the Mupe Member (Purbeck Limestone Group, Dorset, UK), where peloids make up 87.1\% of the grains and broken ooids only 1.1\%. The model is an ImageNet-pretrained ResNet-18 with three binary classification heads arranged according to the geological grain taxonomy. Every design choice was evaluated over ten repeated stratified splits with paired statistical tests. Cropping each grain patch around the whole grain, instead of a fixed window around its centre, increased balanced accuracy by two to three points. Common remedies for class imbalance, namely focal loss, different oversampling factors and a staged training curriculum, gave no measurable gain over a class-weighted loss with joint training. The hierarchical model performed as well as a flat classifier trained in the same way, and its errors can be traced to a single decision. On ten further splits that were not used during development, the model reached 80.3 $\pm$ 5.7\% balanced accuracy, compared with 75.0 $\pm$ 6.3\% for the same network trained with focal loss, oversampling and a staged curriculum. Macro-F1 did not improve, because the higher recall of rare classes came with more peloids predicted as intraclasts. Broken-ooid recall remained uncertain (60 $\pm$ 27\%), as only 29 broken ooids are available.
```

**1.2 Keywords.**

Now: `Carbonate Microfacies, Deep Learning, Class Imbalance, Hierarchical Classification, Focal Loss.`

New:
```latex
Carbonate Microfacies, Deep Learning, Class Imbalance, Hierarchical Classification, Repeated Cross-Validation.
```

---

## 2. Introduction (`_intro.tex`)

**2.1 Line 18 — aims sentence and list.**

Now: "Building on these observations, the present study investigates whether a hierarchy-aware deep learning framework can improve minority-class recovery … 2) To demonstrate through a systematic ablation study which components of the pipeline are necessary for minority-class recovery and which provide incremental improvement."

New:
```latex
Building on these observations, the present study investigates whether a hierarchy-aware deep learning model can recognise all four grain types, and which design choices actually matter when they are tested over repeated data splits. The aims of this study are:
\begin{itemize}
    \item[1)] To develop a classification model that recognises all four carbonate grain types, including the rarest, from masked thin-section patches;
    \item[2)] To test each design choice (patch cropping, loss function, oversampling, training schedule, decision thresholds and the hierarchy itself) over ten repeated data splits with paired statistical tests, rather than on a single split.
\end{itemize}
```

**2.2 Lines 24–31 — contributions. Replace the five items with four, and add one sentence on novelty.**

New:
```latex
Hierarchical classifiers, focal loss and oversampling are established methods, and we do not claim them as new. The contribution of this study is to test whether they help on a small, severely imbalanced petrographic dataset. Specifically, this study makes four contributions:
\begin{itemize}
\item First, we construct an expert-annotated carbonate grain dataset comprising 2,642 grains extracted from 18 petrographic thin-section micrographs. Each grain is delineated using polygon annotations and classified into one of four categories: peloid, ooid, intraclast, or broken ooid.
\item Second, we show that the way grain patches are cropped matters: a fixed window around the grain centre cuts off most large grains, and cropping around the whole grain improves balanced accuracy by two to three points.
\item Third, we compare common remedies for class imbalance (class-weighted loss, focal loss, oversampling with different factors, SMOTE, a staged training curriculum and tuned decision thresholds) in flat and hierarchical models over ten repeated splits.
\item Fourth, we analyse the remaining errors with Grad-CAM and grain size, and show where the peloid--intraclast confusion comes from.
\end{itemize}
```

**2.3 Line 33 — the outline of the paper.** Change "including ablation experiments and comparisons with baseline methods" to "including the comparison of patch cropping methods, baselines, oversampling factors, training schedules and thresholds", and "the limitations of the proposed framework" to "the limitations of the study".

---

## 3. Related work (`_background.tex`)

**3.1 Line 3.** Delete the stray `}`, which is left over from an editing note.

**3.2 After line 28 (the hierarchical visual recognition paragraph). Add:**
```latex
Hierarchies do not necessarily reduce the number of errors. \cite{bertinetto2020mistakes} showed that class hierarchies mainly change which mistakes a model makes, making them less severe, rather than how many it makes. In remote sensing, \cite{sen2022hierarchical} found that a two-level cascaded classifier did not outperform a flat model, because errors made at the first level could not be corrected at the second.
```

**3.3 After line 34 (Focal Loss paragraph). Add:**
```latex
A large body of work addresses learning from imbalanced classes; \cite{zhang2023longtail} group the methods into class re-balancing, information augmentation and module improvement. \cite{buda2018imbalance} compared remedies for convolutional networks and found that oversampling did not cause overfitting. Class-balanced loss \cite{cui2019classbalanced} weights each class by its effective number of samples, and LDAM \cite{cao2019ldam} enlarges the margin of rare classes and applies re-weighting only in a later training stage. \cite{kang2020decoupling} showed that representation learning and classifier balancing can be separated, and that re-balancing the classifier alone can match more complex methods. Logit adjustment \cite{menon2021logit} corrects the decision rule using the class frequencies, either after training or within the loss.
```

**3.4 Line 20 (deep learning for thin sections).** At the end of the paragraph, add a sentence citing `kim2025minerals` (CNN classification of mineral images, *Earth Science Informatics*, 2025). *[Arnaud: recent carbonate geology references for the same paragraph.]*

**3.5 Bibliography.**
- Add the 11 entries from `references_r1_additions.bib`, each checked by DOI.
- Remove the duplicate Ho et al. 2023 entry: `ho2023` and `ho2023hierarchical` are the same paper.

---

## 4. Materials and Methods (`_method.tex`)

**4.1 Line 93 — patch extraction. Replace the paragraph.**

Now: "Figure~\ref{fig:pipeline} illustrates … Each grain is represented as a 96$\times$96 pixel RGB patch, cropped from the full thin-section image and centred on the grain's annotated centroid. …"

New:
```latex
Figure~\ref{fig:pipeline} illustrates the data preparation pipeline from raw micrograph to labelled grain patch. For each grain, a square region is cropped around the bounding box of its annotated polygon, with a side 10\% longer than the longest side of the box, so that the whole grain is included. The crop is resized to 96$\times$96 pixels. Pixels outside the grain polygon are set to zero, which removes the surrounding cement or matrix, and crops that extend beyond the image edge are padded with zeros. An earlier version of the pipeline cut a fixed 96$\times$96 pixel window around the grain centroid without resizing. Because many grains are larger than this window, the fixed window cut off part of 90\% of intraclasts, 62\% of ooids and 13\% of peloids. Both cropping methods are compared in Section~\ref{sec:res_patches}. Since every patch is resized to the same size, absolute grain size is not directly visible to the network.
```

**4.2 Line 95 — data split. Replace the paragraph.**

Now: "The 2,642 grains were divided … with a fixed random seed of 42 … was held out completely during all model development and component selection."

New:
```latex
The 2,642 grains were divided into training (60\%), validation (20\%) and test (20\%) subsets by stratified random sampling, so that class proportions are preserved in each subset. Each test set contains about 529 grains (460 peloids, 42 ooids, 21 intraclasts and 6 broken ooids). Because a single split gives very uncertain estimates for the rare classes, this procedure was repeated with ten different random seeds, and all comparisons in Section~\ref{sec:res} are made over these ten splits. Design choices were made on these splits. The final model was then evaluated once on ten further splits, generated in the same way, that had not been used before. In every run, the checkpoint was selected by validation balanced accuracy, and the test set was used only for the final evaluation. The splits are made at the level of grains, so grains from the same micrograph can appear in both the training and the test set.
```

**4.3 Line 103 — Figure 2 caption.** Change "Representative 96$\times$96 pixel masked grain patches" to "Representative masked grain patches, cropped around the whole grain and resized to 96$\times$96 pixels". The 50 µm scale bars must be removed or drawn for each patch separately, since patches now have different scales. Figure 2 is regenerated.

**4.4 Line 128 — Stage 3 gradient sentence.** Keep it, and add after it:
```latex
This separation was the motivation for the hierarchical design; whether it improves the recognition of rare classes is tested in Section~\ref{sec:res_baselines}.
```

**4.5 Line 141, last sentence.** Replace "While the hierarchical architecture defines how information flows … specifically designed to preserve minority-class signal." with:
```latex
Figure~\ref{fig:architecture} shows the complete architecture.
```

**4.6 Lines 154–207 — Training Strategy. Replace the subsection up to the end of Figure 3. Figure 3 (training curve) is deleted.**

New:
```latex
\subsection{Training Strategy}

\subsubsection{Class-Weighted Loss}
Each grain is weighted by the inverse frequency of its class in the training set, $w_c = N / (4\,n_c)$, where $N$ is the number of training grains and $n_c$ the number of grains of class $c$. Each head is trained with binary cross-entropy on the grains that reach it: Stage~1 on all grains, Stage~2 on non-peloid grains and Stage~3 on ooid-like grains. The loss of a head is the weighted mean over these grains,
\begin{equation}
\mathcal{L}^{(s)} = \frac{\sum_{i} w_{c_i}\, \ell_{\mathrm{BCE}}\bigl(p_i^{(s)}, y_i^{(s)}\bigr)}{\sum_{i} w_{c_i}},
\end{equation}
and the three head losses are summed with equal weight. All heads and the backbone are trained together from the first epoch, with batches drawn by uniform shuffling of the training set.

\subsubsection{Alternative Training Strategies}
\label{sec:alternatives}
Three further strategies were tested and compared with the class-weighted loss in Section~\ref{sec:res}.

\textit{Stage-wise focal loss.} Focal Loss \cite{lin2017focal}, $\mathcal{L}_{FL}(p_t) = -\alpha_t (1-p_t)^{\gamma} \log(p_t)$, down-weights well-classified examples. We used $\gamma = 2$ and a separate $\alpha$ for each head: 0.25 for Stage~1, 0.50 for Stage~2 and 0.75 for Stage~3, applied to the intact-ooid class.

\textit{Batch-level oversampling.} Each batch of 32 grains was composed of 16 peloids, 8 intraclasts and 8 ooid-like grains, and each broken ooid was repeated $K$ times within the ooid-like pool. Intraclasts are therefore also oversampled: they make up 25\% of each batch but 3.9\% of the data. The number of batches per epoch follows from the pool sizes and grows with $K$ (12 batches for $K=1$, 27 for $K=15$ and 43 for $K=30$). We tested $K = 1, 5, 10, 15, 20$ and $30$, both with this natural epoch length and with a fixed length of 27 batches per epoch, so that the effect of $K$ can be separated from the number of training steps.

\textit{Four-phase curriculum.} Training was divided into four phases: (1) 10 epochs with the backbone frozen and all heads trained (learning rate $10^{-3}$); (2) 15 epochs training the backbone and the Stage~1 head ($10^{-4}$); (3) 15 epochs training the backbone and the Stage~2 and~3 heads ($10^{-4}$); (4) 10 epochs training all parameters ($10^{-5}$). We compared the full schedule with joint training and with four schedules that each leave out one phase.
```

**4.7 Line 222 — implementation details. Replace the second sentence and add the optimiser settings.**

Now: "Training was performed on a Google Colab environment using an NVIDIA GPU. The AdamW optimiser … weight decay of $1\times10^{-4}$."

New:
```latex
Training was performed on an Apple M4 computer using the PyTorch MPS backend. Training on this backend is not exactly repeatable: two runs with the same settings can differ by about two points of balanced accuracy, which is one reason why results are reported as means over splits. The AdamW optimiser \cite{loshchilov2019adamw} was used with a learning rate of $1\times10^{-4}$ and a weight decay of $1\times10^{-4}$; the learning rate was halved when the validation balanced accuracy had not improved for five epochs. Models were trained for 50 epochs.
```

**4.8 Line 224 — routing and augmentation.**
- Delete the sentence "For each mini-batch, Stage 1 loss was computed on all grains, … summed with equal weight." It now appears in 4.6.
- Replace the last sentence with:
```latex
Training augmentations comprised random 90° rotations and horizontal and vertical flips, followed, with probability 0.4, by either a brightness and contrast change (up to $\pm$15\%) or a hue, saturation and value shift (up to 8, 15 and 15 units), and ImageNet normalisation. Thresholds tuned on the validation set were tested as an alternative to the fixed value of 0.5 (Section~\ref{sec:res_thresholds}).
```

**4.9 New subsection after Inference-Time Augmentation: baselines and Grad-CAM.**
```latex
\subsubsection{Baselines}
Flat ResNet-18 models with a single four-class output were trained with the same backbone, augmentations and optimiser, using (a) cross-entropy, (b) class-weighted cross-entropy with the weights $w_c$ above, (c) focal loss, (d) cross-entropy with the batch-level oversampling described above, and (e) focal loss with oversampling. For SMOTE \cite{chawla2002smote}, synthetic examples cannot be created meaningfully in image space, so SMOTE was applied to the 512-dimensional features of the trained flat model, followed by a logistic-regression classifier.

\subsubsection{Grad-CAM}
To see which parts of a grain the model uses, Grad-CAM \cite{selvaraju2017gradcam} maps were computed at the third residual block of the backbone ($6\times6$ grid, upsampled to $96\times96$) for the logit of the head that made the deciding call for each grain.
```
*(`selvaraju2017gradcam` is not in the bibliography yet; I will add it with its DOI.)*

**4.10 Line 233 — evaluation metrics. Replace the paragraph after the equation.**
```latex
This gives equal weight to each class regardless of its size, which matches the aim of recognising the rare grain types. Overall accuracy and macro-F1, the mean of the per-class F1 scores, are also reported; unlike balanced accuracy, macro-F1 also penalises false positives of the rare classes. Results are given as mean $\pm$ standard deviation over the ten splits. Two models are compared with the paired Wilcoxon signed-rank test on their ten per-split values. For counts on a single split, such as the six broken ooids of one test set, the 95\% Wilson confidence interval is given.
```

---

## 5. Results (`_results.tex`) — replace the whole section

The section has one subsection per reviewer point. All tables will be generated by a script from the results files.

```latex
\section{Results}
\label{sec:res}

\subsection{Performance of the Final Model}
\label{sec:res_final}
Table~\ref{tab:final} reports the final model (whole-grain patches, class-weighted loss, joint training, inference-time augmentation) on ten splits that were not used during development. It reaches 80.3 $\pm$ 5.7\% balanced accuracy and 88.9 $\pm$ 3.8\% overall accuracy. Per-class recall is 89.4 $\pm$ 4.4\% for peloids, 92.4 $\pm$ 5.9\% for ooids, 79.5 $\pm$ 7.1\% for intraclasts and 60.0 $\pm$ 27.4\% for broken ooids. The same network trained with focal loss, 15$\times$ oversampling and the four-phase curriculum reached 75.0 $\pm$ 6.3\%; the final model was better on all ten splits ($p = 0.002$). A flat model trained in the same way as the final model reached 79.8 $\pm$ 5.6\% ($p = 0.63$). Macro-F1 was similar for the final model and the curriculum-trained network (66.8\% and 65.8\%) and highest for the flat cross-entropy model (73.2\%), which rarely predicts the rare classes. Table~\ref{tab:confusion} gives the confusion matrix summed over the ten splits. The most frequent error is peloids predicted as intraclasts (32 per split on average), so only 33\% of intraclast predictions are correct.
```

Table `tab:final` (E9, splits 20–29, mean ± SD):

| Model | BA | OA | Macro-F1 | Peloid | Ooid | Broken ooid | Intraclast |
|---|---|---|---|---|---|---|---|
| Hierarchical, whole-grain, weighted loss (final) | 80.3 ± 5.7 | 88.9 ± 3.8 | 66.8 ± 4.6 | 89.4 ± 4.4 | 92.4 ± 5.9 | 60.0 ± 27.4 | 79.5 ± 7.1 |
| Flat, whole-grain, weighted loss | 79.8 ± 5.6 | 89.5 ± 5.3 | 68.8 ± 7.3 | 90.5 ± 6.4 | 89.0 ± 5.2 | 63.3 ± 23.3 | 76.2 ± 9.0 |
| Hierarchical, centroid patches, focal + 15× oversampling + curriculum | 75.0 ± 6.3 | 88.5 ± 5.2 | 65.8 ± 7.0 | 90.2 ± 6.1 | 82.4 ± 7.5 | 53.3 ± 23.3 | 74.3 ± 15.4 |
| Flat, centroid patches, cross-entropy | 71.0 ± 6.0 | 94.4 ± 0.9 | 73.2 ± 4.6 | 98.0 ± 1.1 | 84.5 ± 5.3 | 53.3 ± 24.6 | 48.1 ± 15.5 |

Table `tab:confusion` (summed over 10 splits; rows true, columns predicted: Peloid, Ooid, Broken ooid, Intraclast):

| | Peloid | Ooid | Broken ooid | Intraclast |
|---|---|---|---|---|
| Peloid | 4113 | 124 | 39 | 324 |
| Ooid | 8 | 388 | 16 | 8 |
| Broken ooid | 0 | 20 | 36 | 4 |
| Intraclast | 19 | 18 | 6 | 167 |

Figure 4 (PR curves) is regenerated for the final model, pooled over the 10 splits.

```latex
\subsection{Whole-Grain and Centroid Patches}
\label{sec:res_patches}
Table~\ref{tab:patches} compares the two cropping methods on the ten development splits, with both flat and hierarchical models trained with the class-weighted loss. Cropping around the whole grain raised balanced accuracy from 80.5 to 83.9\% for the flat model ($p = 0.027$) and from 80.7 to 83.7\% for the hierarchical model ($p = 0.037$), mainly through higher ooid recall (from 83--87\% to 92--93\%). The gain on the validation sets was smaller (0.1 to 3.0 points), so the test-set gain may be somewhat optimistic. The number of peloids predicted as intraclasts did not decrease.
```

Table `tab:patches` (E8, splits 0–9): BA ± SD, macro-F1 and per-class recall for flat and hierarchical models with centroid patches and whole-grain patches. The intermediate "fit96" variant goes into a footnote or is left out.

```latex
\subsection{Comparison with Baselines}
\label{sec:res_baselines}
Table~\ref{tab:baselines} compares flat models trained with common remedies for class imbalance with the hierarchical model, all with centroid patches on the ten development splits. The hierarchical model trained with focal loss, oversampling and the curriculum reached 76.2 $\pm$ 4.8\%. A flat model with class-weighted cross-entropy reached 80.5 $\pm$ 4.7\% and was better ($p = 0.037$), while focal loss gave the lowest result (71.1 $\pm$ 8.8\%). When the hierarchical model was trained with the same class-weighted loss, it reached 80.7 $\pm$ 5.1\%, the same as the flat model. The difference between the models therefore comes from the training method and not from the hierarchy. The SAM and XGBoost pilot study described in the Introduction reached 80.9\% balanced accuracy on a different, image-level split and is not directly comparable.
```

Table `tab:baselines` (E3, splits 0–9; BA ± SD; p is the paired Wilcoxon test against the hierarchical model with focal loss, oversampling and curriculum):

| Model | BA | p |
|---|---|---|
| Flat, cross-entropy | 73.8 ± 9.4 | 0.19 |
| Flat, class-weighted cross-entropy | 80.5 ± 4.7 | 0.037 |
| Flat, focal loss | 71.1 ± 8.8 | 0.027 |
| Flat, cross-entropy + oversampling | 77.4 ± 6.2 | 0.70 |
| Flat, focal + oversampling | 75.4 ± 7.1 | 0.70 |
| Flat, SMOTE on features + logistic regression | 72.8 ± 7.2 | 0.11 |
| Hierarchical, focal + oversampling + curriculum | 76.2 ± 4.8 | — |
| Hierarchical, class-weighted loss | 80.7 ± 5.1 | 0.049 |

Per-class recall and macro-F1 go in the same table.

```latex
\subsection{Oversampling Factor}
\label{sec:res_oversampling}
Table~\ref{tab:oversampling} shows the hierarchical model (focal loss, curriculum) with broken ooids repeated $K$ times. With a fixed epoch length of 27 batches, balanced accuracy ranged from 74.6\% ($K=15$) to 77.8\% ($K=30$), with no trend; none of the differences was significant after accounting for the five comparisons. With the natural epoch length the range was 73.9--79.2\%, again without a trend. The gap between training and validation balanced accuracy was between 5 and 11 points for all factors, so higher factors did not increase overfitting.
```

Table `tab:oversampling` (E4, splits 0–9):

| K | Batches/epoch (natural) | BA natural | BA fixed 27 | Train–val gap (fixed) |
|---|---|---|---|---|
| 1 | 12 | 73.9 ± 6.1 | 76.1 ± 6.6 | 11.3 |
| 5 | 17 | 79.2 ± 6.9 | 75.7 ± 5.1 | 8.9 |
| 10 | 22 | 78.1 ± 4.8 | 76.5 ± 8.3 | 10.4 |
| 15 | 27 | 74.6 ± 5.0 | 74.6 ± 5.0 | 8.9 |
| 20 | 33 | 75.4 ± 6.4 | 76.5 ± 4.8 | 7.8 |
| 30 | 43 | 75.5 ± 7.4 | 77.8 ± 4.6 | 8.4 |

Broken-ooid recall ± SD is added for each row.

```latex
\subsection{Training Schedule}
\label{sec:res_curriculum}
Table~\ref{tab:curriculum} compares the four-phase curriculum with joint training and with schedules that leave out one phase. Joint training reached 78.2 $\pm$ 6.1\% against 74.6 $\pm$ 5.0\% for the full curriculum and was better on 8 of 10 splits, although the difference was not significant ($p = 0.064$). Leaving out any single phase did not lower balanced accuracy consistently. The checkpoint with the best validation balanced accuracy came from a different phase on different splits.
```

Table `tab:curriculum` (E5, splits 0–9): full 74.6 ± 5.0; joint 78.2 ± 6.1 (8/10); without phase 1 79.3 ± 6.6 (7/10); without phase 2 75.3 ± 7.9 (7/10); without phase 3 74.3 ± 7.9 (5/10); without phase 4 77.7 ± 5.8 (7/10). Each row also gives the p-value and the phase of the best checkpoint.

```latex
\subsection{Decision Thresholds}
\label{sec:res_thresholds}
For each split, the thresholds of the three heads were searched on the validation set (0.05 to 0.95 in steps of 0.05) and applied once to the test set. Tuning raised balanced accuracy from 76.2 to 78.9\% on average (better on 7 of 10 splits, $p = 0.049$). The selected thresholds varied widely between splits (0.45--0.85 for Stage~1, 0.30--0.80 for Stage~2 and 0.45--0.95 for Stage~3), because each validation set contains only about 20 intraclasts and 6 broken ooids. On the original seed-42 split, tuning lowered test balanced accuracy from 83.5 to 75.5\%. We therefore keep the fixed threshold of 0.5.
```

```latex
\subsection{Broken Ooids}
\label{sec:res_broken}
With six broken ooids per test set, one grain changes recall by 16.7 points. Over the ten final splits, broken-ooid recall of the final model was 60.0 $\pm$ 27.4\%, ranging from 16.7\% to 100\% between splits. All other models reached 53--63\% on average with standard deviations of 23--27 points (Table~\ref{tab:final}). None of the models tested recognises broken ooids reliably with the 29 examples available.
```

```latex
\subsection{Error Analysis}
\label{sec:res_errors}
Figure~\ref{fig:gradcam} shows Grad-CAM maps for correctly and incorrectly classified grains of each class. Peloids predicted as intraclasts are large: their median area is ⟨8,256⟩ pixels, compared with ⟨1,345⟩ pixels for correctly classified peloids and ⟨7,344⟩ pixels for intraclasts. Peloids smaller than ⟨4,000⟩ pixels were almost never misclassified, whereas ⟨61\%⟩ of peloids larger than ⟨8,000⟩ pixels were predicted as intraclasts.
```

The numbers in ⟨…⟩ come from the submitted seed-42 model (centroid patches, where size was visible to the network) and will be recomputed for the final model. If the size pattern does not hold for the final model, paragraph 6.4 will be rewritten.

Deleted from Results:
- the old Table 3 (ablation 16.7 → 66.7 → 83.3) and its two paragraphs;
- the paragraph with "72.83 vs 75.51" (line 70);
- the paragraph on the 6/6 flat result.

---

## 6. Discussion (`_dis.tex`)

**6.1 Lines 5–13 — "The Role of Each Pipeline Component". Replace the subsection.**
```latex
\subsection{What Mattered and What Did Not}
On the original single split, the ablation suggested that oversampling was essential and that the curriculum improved all classes. These conclusions did not hold over ten splits. With six broken ooids and 21 intraclasts in a test set, one grain changes recall by 16.7 and 4.8 points, so differences of this size between single runs can arise by chance. Over repeated splits, the oversampling factor, focal loss and the curriculum had no measurable positive effect, while class weighting and whole-grain cropping did. The cropping result suggests that the fixed window removed information the model needs, especially the outline of large grains. Inference-time augmentation is kept because grain images have no natural orientation and it costs little, but its effect was not tested separately over repeated splits.
```

**6.2 Lines 15–19 — "Comparison with the Flat Baseline". Replace the subsection.**
```latex
\subsection{Hierarchical and Flat Models}
When both were trained with the class-weighted loss, the hierarchical and flat models reached the same balanced accuracy (80.7 and 80.5\% with centroid patches; 80.3 and 79.8\% with whole-grain patches on the final splits). The hierarchy was designed so that the Stage~3 head never receives gradients from peloids, which was expected to help the rare classes. The results do not show this: a flat model with oversampling reached the same broken-ooid recall as the hierarchical model (61.7 and 60.0\%). This agrees with \cite{bertinetto2020mistakes} and \cite{sen2022hierarchical}, who found that hierarchies change which errors are made more than how many. The hierarchy is still useful for interpretation, because each error can be traced to one decision. In the final model, most errors occur at Stage~1, where large peloids are sent to the non-peloid branch.
```

**6.3 Lines 21–30 — t-SNE.** Either regenerate Figure 5 for the final model and delete "consistent with Stage 1 learning a reliable boundary during Phase 2 of the staged curriculum", or remove the subsection and figure. I suggest removing them: the Grad-CAM and error analysis now answer R1.8 better.

**6.4 Lines 32–38 — peloid–intraclast confusion. Keep the first paragraph (line 34, with the counts updated) and the second paragraph (line 36). Replace the third paragraph (line 38) with:**
```latex
Most of these errors involve large peloids, which are similar in size to intraclasts (Section~\ref{sec:res_errors}). Cropping around the whole grain did not reduce them, so they are not caused by cutting the grain outline. Because every patch is resized to the same size, the network does not see absolute grain size directly; large peloids are, however, shrunk more strongly, which changes how their internal texture appears, and they may also differ from small peloids in outline and internal fabric. Micritisation may contribute as well; to test this, the misclassified grains were scored for the degree of micritisation [Arnaud, R1.9].
```

**6.5 Line 43 — Figure 6 caption.** Delete "In each case, advanced micritisation has obscured the textural features that would allow confident assignment to one class." The figure is regenerated for the final model.

**6.6 New subsection before "Comparison with Published Methods" (R1.6):**
```latex
\subsection{Relation to Remote Sensing}
The methods tested here are also used for classifying remote-sensing images, and our results suggest some caution when transferring them. \cite{sen2022hierarchical} used a two-level cascaded classifier on the NWPU-RESISC45 scene dataset; errors at the first level carried over to the second, and the cascade did not outperform a flat model, as in our study. Focal loss has been adapted to imbalanced semantic labelling of aerial images \cite{bai2022calibratedfocal}, and curriculum learning to remote-sensing classification \cite{bhat2021cileanet}. In our data, neither focal loss nor a curriculum improved on a class-weighted loss, and we suggest that such components are tested over repeated splits before they are adopted.
```

**6.7 Line 64 — Table 6, "This study" row.** Now: "Hierarchical ResNet-18 + staged training + TTA … 83.5\% / 92.1\%". New: "Hierarchical ResNet-18, whole-grain patches, class-weighted loss … BA / OA … 80.3 $\pm$ 5.7\% / 88.9 $\pm$ 3.8\% (10 splits)".

**6.8 Limitations (lines 72–81).**
- **Line 73, dataset scope:** keep. *[Arnaud: expanded text for R1.1/R2.1.]*
- **Line 75, broken ooids. Replace with:**
```latex
\textbf{Broken ooids.} The dataset contains only 29 broken ooids, about six per test set. Over ten splits, broken-ooid recall of the final model was 60 $\pm$ 27\%, and no model we tested recognised this class reliably. Conclusions about this class need more annotated examples.
```
- **Line 77, peloid recall trade-off:** delete (the curriculum is no longer used).
- **Line 79, fixed routing thresholds:** delete (tested in Section `sec:res_thresholds`).
- **New, after line 79:**
```latex
\textbf{Grain-level splits.} The data were split at the level of grains, so grains from the same micrograph can appear in both the training and the test set. Grains from one micrograph share imaging conditions, and the results describe performance within this formation and imaging setup.

\textbf{Expert outlines.} Patches are cut using the outlines drawn by an expert. A fully automatic system would need a segmentation step, whose errors would add to those reported here.
```

---

## 7. Conclusion (`_conclusion.tex`) — replace lines 5–13

```latex
Carbonate grain classification is difficult because grain types look alike and the rarest types are very rare. This study tested a hierarchical ResNet-18 with three binary heads, following the geological grain taxonomy, on four grain types from the Mupe Member, and evaluated each design choice over ten repeated data splits.

The main results are as follows. Cropping each patch around the whole grain improved balanced accuracy by two to three points over a fixed window around the grain centre. Focal loss, different oversampling factors and a staged training curriculum did not improve on a class-weighted loss with joint training. The hierarchical model performed as well as a flat model trained in the same way, and its errors can be traced to one decision. On ten splits that were not used during development, the final model reached 80.3 $\pm$ 5.7\% balanced accuracy. The remaining errors are mainly large peloids predicted as intraclasts, and broken-ooid recall (60 $\pm$ 27\%) remains uncertain with only 29 examples.

These results come from a single succession. They suggest that, for small and imbalanced petrographic datasets, how the grains are cropped and how the model is evaluated can matter more than the choice of imbalance method, and that conclusions drawn from a single split should be treated with caution.

Several steps are needed before such a model can be used more widely. First, the model should be tested on thin sections from other formations, prepared in other laboratories and imaged with other microscopes [Arnaud]. Second, more broken ooids should be annotated, for example by searching additional thin sections specifically for this class. Third, synthetic grains generated under geological constraints, as in SynSection \cite{ransinangue2025synsection}, could add training examples for rare classes [Arnaud: geological constraints]. Fourth, the expert outlines should be replaced by automatic segmentation, so that the full process from micrograph to grain classes can be run without manual work. Fifth, instead of fixed or grid-searched thresholds, the decision rule could be set from class frequencies by logit adjustment \cite{menon2021logit}, and recalibrated for each new formation.
```

---

## 8. Figures to redo

| Figure | Change |
|---|---|
| Fig. 1(c), Fig. 2 | Whole-grain patches; scale bars removed or drawn per patch |
| Fig. 3 (training curve) | Delete |
| Fig. 4 (PR curves) | Final model, pooled over the 10 final splits |
| Fig. 5 (t-SNE) | Delete (suggested) or redo |
| Fig. 6 (misclassifications) | Final model; caption without the micritisation claim |
| New: Grad-CAM | Final model, correct and wrong examples for each class |
| New (optional) | Centroid crop vs whole-grain crop for 3 large grains |
