Review completed 11 September 2026. Manuscript: *Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images*.

**Assessment:** The paper has a clear applied research question, a plausible geological hierarchy, and useful experiments on severe class imbalance. It fits UBMK's computer vision and machine learning scope. However, the current local PDF contains a major mismatch between its confusion matrix and results table, and the evaluation claims need tighter qualification. Acceptance does not resolve these internal inconsistencies.

I read the LaTeX source, extracted both relevant PDFs, visually inspected all four pages of the actual paper, recalculated reported metrics, checked saved split metadata and repeated experiment outputs, and inspected the relevant training, loss, sampling, and inference code. I did not modify the manuscript or rerun training. This review cannot establish which version was uploaded to the conference or verify private registration, acceptance, or copyright records.

**Conference findings**

The local AI disclosure identifies UBMK 2026. The official Turkish page identifies the 11th International Conference on Computer Science and Engineering, hosted by İstanbul Beykent University in İstanbul on 16–18 September 2026. Computer vision, machine/deep learning, and real-world applications are explicitly in scope. The organizers describe review by at least two experts and publication in IEEE Xplore conditional on presentation and meeting its scope and quality requirements. This supports treating the venue as an established computing conference and a suitable audience for the work; it does not establish a particular conference ranking. [Official UBMK information](https://ubmk.org.tr/home/intro/).

The published camera-ready deadline is 11 August 2026; the author payment deadline is 24 August. Both precede this review. If these errors occur in the submitted version, the practical next step is to ask the organizers whether a corrected version can still be accommodated. The submission page explicitly says changes are not accepted after 11 August, so a replacement cannot be assumed possible. [Official submission instructions](https://ubmk.org.tr/en/home/bildiri-gonderme/).

The English site requires a separate attachment identifying AI tools and where they were used. The folder already contains `ai_disclosure.md` with this structure; its presence locally does not establish that it was uploaded. The site also contains stale 2024 FAQ dates and a stale 2025 page title. Its FAQ gives 20 minutes for presentations, but the session allocation should be checked against the author's current instructions. I could not establish this paper's individual session from the public pages inspected. [UBMK English site](https://ubmk.org.tr/en/).

**1. Critical: the PDFs are not interchangeable**

`Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images/ubmk.pdf` is a three-page IEEE example containing “Paper Title” and placeholder authors. Its metadata dates to July 2025. It is not a compiled copy of the adjacent `ubmk.tex`.

The actual four-page paper is the PDF with the full paper title in the repository root. It has July 2026 creation metadata and corresponds substantively to the manuscript source. Establish the authoritative submitted file before any correction or presentation preparation; regenerate a consistently named PDF from the final source instead of relying on the stale folder PDF.

**2. Critical: Figure 3 contradicts Table II and the dataset description (page 3)**

The printed matrix is transcribed below, in the displayed class order:

| True / predicted | Peloid | Ooid | Broken ooid | Intraclast | Row total |
|---|---:|---:|---:|---:|---:|
| Peloid | 435 | 9 | 0 | 33 | 477 |
| Ooid | 2 | 34 | 1 | 3 | 40 |
| Broken ooid | 0 | 1 | 2 | 1 | 4 |
| Intraclast | 4 | 5 | 0 | 16 | 25 |

This totals **546**, whereas the stated test set has **529** grains with supports **460, 42, 6, 21**. The figure implies **72.55% BA, 89.19% OA, and 67.34% macro-F1**, not the reported full-model scores. Its broken-ooid recall is **2/4 = 50%**, whereas Table II reports **5/6 = 83.3%**.

There is also an immediate contradiction within the claimed final-model results: the table has 431 correct peloids out of 460, allowing 29 peloid errors in total, but the figure and discussion claim 33 peloids were classified as intraclasts.

Regenerate the matrix, per-class metrics, aggregate metrics, and error-analysis counts from one authoritative prediction file and split manifest. Do not manually change matrix cells to fit the table. Recheck Figure 4 examples against that same checkpoint and inference procedure. The current matrix cannot support the accompanying interpretation.

**3. High priority: qualify the evaluation as a grain-level split within shared micrographs**

The saved `data/processed/{train,val,test}_split.json` files contain 1,585 / 528 / 529 grains. Each split includes grains from all **18 source micrographs**. In particular, all 18 test micrographs also occur in training. This is a confirmed shared-source evaluation, not simply a hypothetical risk.

Distinct grain IDs can prevent exact grain duplication while leaving substantial shared imaging, sample, and geological context. The study therefore supports performance on held-out grains from these images; it does not demonstrate generalization to unseen micrographs or thin sections. Polygon masking does not remove all these shared characteristics.

State this explicitly in Dataset and Limitations. For a stronger follow-up, split by thin section or specimen when identifiers exist, keeping all associated images together; otherwise group by source micrograph. Report class coverage because only 29 broken ooids exist overall. Repeated grain-level splits address split sensitivity but do not fix shared-source dependence.

**4. High priority: reconcile macro-F1 and report the baseline tradeoff fairly**

The original split's reported flat baseline beats the full hierarchy on BA (86.9% versus 83.5%) and OA (95.5% versus 92.1%). This should be visible in the comparison table. Calling a model trained on this dataset an “external reference point” obscures its role as the direct baseline.

The repeated BA statistics do match `results/repeated_comparison/summary.json`. The accompanying saved per-seed confusion-matrix metrics give this broader comparison:

| Metric across ten splits | Flat | Hierarchical + TTA |
|---|---:|---:|
| Mean BA ± sample SD | 72.83% ± 7.96% | 75.51% ± 6.00% |
| Mean OA | 93.33% | 88.79% |
| Mean per-split macro-F1 | 70.98% | 65.66% |

Source for F1: `results/repeated_comparison/precision_f1_from_confusion_matrices.csv`, averaged separately for each model. These are means of per-split scores, not metrics calculated from a pooled matrix.

Thus the hierarchy gains 2.68 percentage points in mean BA while losing 4.54 points in mean OA and 5.32 points in mean macro-F1. The manuscript's standalone F1 values, 58.95 and 60.49, are not reproduced by these repeated summaries or by Figure 3. Their original-split provenance remains unresolved; identify the exact predictions and averaging convention before retaining them, and use either percentages or values in [0,1] consistently.

State the repeated protocol in Methods: seeds, grain-level splitting, retraining, identical paired splits, checkpoint selection, and the meaning of ±. Both methods have very uncertain broken-ooid recall, not just the flat model. One changed broken-ooid prediction moves recall by 16.67 points and four-class BA by 4.17 points, if all other outcomes stay fixed. Do not infer statistical superiority from the means alone; repeated test sets overlap.

**5. Method description needs to reflect the actual sampling and focal-loss conventions**

In `src/models/focal_loss.py`, positive examples receive alpha and negatives receive 1−alpha. Stage 3 encodes intact ooids as positive, so alpha=0.75 weights intact ooids by 0.75 and broken ooids by 0.25. This is not a focal-loss weighting that favours broken ooids. It may be deliberate compensation for the sampler, but explain the convention and rationale. Specify gamma=2 in the method text as well as the architecture figure. A change to the loss itself would require new experiments rather than a textual correction.

`scripts/exp_combined.py` uses `StageWiseBatchSampler`. At batch size 32 its default composition is 16 peloids, 8 intraclasts, and 8 ooid-like grains. Broken ooids are repeated 15 times within the ooid-like sampling pool. Consequently, “15 times their natural frequency” does not fully describe the procedure: other classes are rebalanced too. On the original training counts, the expected broken-ooid share is approximately `(8/32) × (15×17)/(126+15×17) = 16.7%` per batch. Describe the batch construction and epoch sampling budget so the result is reproducible.

The combined script creates this oversampled loader in all four phases. Its TTA averages **head logits**, then routes through sigmoid thresholds; specify this rather than leaving “predictions are averaged” ambiguous. Explain that later heads use ground-truth eligibility masks during training, and that freezing the Stage 1 head does not freeze its predictions when the shared backbone continues changing. Document which validation metric selects the final checkpoint, including whether selection spans all training phases.

**6. What the arithmetic and experiments do support**

All four Table II BA and OA values recompute correctly from their diagonal counts and the stated class supports. For the final row, the diagonal sum is 487; 487/529 is 92.06%, and mean per-class recall is 83.543%. This checks internal arithmetic, not provenance of the underlying predictions.

The table supports a substantial improvement within the hierarchical pipeline. It does not isolate a benefit from the hierarchy itself because loss, sampling, scheduling, and TTA are bundled, and the flat baseline has different treatment. A stronger future ablation would apply comparable imbalance handling and augmentation to the flat classifier.

The full model also trades majority accuracy for minority recall: relative to oversampling+TTA, adding staged training changes broken-ooid recovery from 4 to 5, intraclast recovery from 14 to 15, ooid recovery from 37 to 36, and peloid recovery from 454 to 431. Discuss that tradeoff explicitly. “Consistent” TTA improvement should be limited to the original table: some repeated splits show lower BA with TTA.

**7. Presentation, terminology, and reproducibility**

The four-page root PDF is A4, has embedded fonts, readable main text, and resolved citations. These checks do not certify IEEE PDF compliance. The source overrides IEEEtran margins, paragraph and line spacing, headings, author fonts, and bibliography spacing; use the supplied conference formatting unless those changes were explicitly required. A current page limit was not established from the pages inspected.

Figure 2 conveys routing clearly but visually chains the heads, while the text describes three heads independently receiving the shared backbone vector. Show the shared feature input to each head separately from routing decisions. Figure 4's vertical true/predicted labels are extremely small at publication size; use readable horizontal labels. Several patches visibly truncate grains; explain how centroid cropping affects boundary evidence, particularly for distinguishing broken from intact grains.

Replace “plain polarised light” with **“plane-polarised light (PPL)”**. Define TTA on first use and BA as mean class recall. Identify the corresponding author explicitly. Specify the number of thin sections/specimens, magnifications and physical pixel scales, and briefly distinguish individual-grain classification from whole-image microfacies classification. Claims about human ambiguity are plausible interpretation, but an inter-observer study was not reported. The method assumes expert masks, so describe it as classification of annotated grains rather than a demonstrated end-to-end automated petrography system.

Reference [8] exists, but its entry lacks the article number and DOI: Li et al., *Scientific Data* **13**, **340** (2026), DOI **10.1038/s41597-026-06633-5**. [Publisher record](https://www.nature.com/articles/s41597-026-06633-5). This was a targeted reference check, not an exhaustive verification of all 19 references.

**Recommended sequence**

1. Identify the exact accepted/submitted PDF and compare it with the local four-page manuscript.
2. Resolve Figure 3 and macro-F1 provenance using one prediction export; synchronize all reported results and example figures.
3. Add the shared-micrograph limitation and a balanced direct-baseline comparison.
4. Correct sampling/loss/inference descriptions, improve figure labels, and rebuild with the conference formatting.
5. If the submitted version is affected, request the organizer's correction procedure given the elapsed camera-ready deadline. Prepare the presentation from verified results and distinguish existing evidence from planned grouped evaluation.
