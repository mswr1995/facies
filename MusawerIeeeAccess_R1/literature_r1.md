# R1 literature notes (R1.10, R1.6)

All entries verified (Crossref DOI or official proceedings page), 2026-11-22. BibTeX: merged into `references.bib` (2026-11-23).

## What the manuscript already cites (Related Work)
Geology/carbonate side is reasonably covered: Ho et al. 2023 (hierarchical multi-label skeletal grains, Sedimentary Geology), SHN (Zhang 2024, hierarchical rock images), Basso 2025 (pre-salt, 3 granularity levels), Li 2026 (carbonate benchmark), Koeshidayatullah 2020, Faria 2025, Dawson 2023, Yan 2015 (HD-CNN), Lin 2017 (focal), Johnson 2019 (imbalance survey), Chawla 2002 (SMOTE).

**Gap the reviewer is pointing at:** the ML imbalance literature is represented only by focal loss, SMOTE and one survey; the hierarchical-classification literature only by HD-CNN.

**Housekeeping found:** `references.bib` has a duplicate of Ho et al. 2023 under two keys (`ho2023` and `ho2023hierarchical`). Keep one.

## R1.10 — additions and how each is used

| Key | One-line content | Where it helps us |
|---|---|---|
| `zhang2023longtail` | TPAMI survey; groups methods into re-balancing, information augmentation, module improvement | Frames the E3 baseline set (re-weighting, re-sampling, loss design, SMOTE) as the standard families |
| `buda2018imbalance` | Systematic CNN study: oversampling is the most effective remedy; does not cause overfitting; thresholding should compensate priors | Directly supports R1.5 discussion (oversampling factor / overfitting) and R1.3 (thresholds) |
| `cui2019classbalanced` | Class-balanced re-weighting by effective number of samples | Context for the weighted-CE baseline (E3) |
| `cao2019ldam` | LDAM margin loss + deferred re-weighting (re-weight only after representation stage) | Closest ML analogue to our staged curriculum (representation first, rebalancing later) — relevant to R1.7 |
| `kang2020decoupling` | Representation and classifier learning can be decoupled; classifier rebalancing alone matches complex methods | Matches our E3 finding that the training recipe, not the architecture, drives balanced accuracy |
| `menon2021logit` | Logit adjustment by label frequencies, post-hoc or in the loss; consistent for balanced error | Alternative to grid-searched thresholds (R1.3); future-work item for threshold strategy (R1.11) |
| `bertinetto2020mistakes` | Using class hierarchies to make less severe mistakes | Hierarchy as a way to control *which* errors happen, not only how many — honest framing for our architecture |
| `kim2025minerals` | CNN mineral image classification, Earth Science Informatics 2025 | Recent geological-imagery CNN reference |

Arnaud is asked separately (questions file, §4) for recent carbonate-geology papers.

## R1.6 — remote-sensing transfer paragraph

The reviewer's two suggested references (Yang et al. 2026, *J. Franklin Inst.*; Wang et al. 2026, *Signal Processing*) are about **synthetic aperture sonar image formation** (chirp scaling / range migration focusing). They contain no classification, hierarchy, focal loss or curriculum. Plan: decline politely and cite remote-sensing *classification* work that actually uses the three components:

| Component | Reference | Content |
|---|---|---|
| Hierarchical (cascaded) classifier | `sen2022hierarchical` | Two-level cascaded DenseNet-121 on NWPU-RESISC45; sub-classifiers strong, but error accumulation in the cascade kept it from beating the flat model — same failure mode as our Stage-1 gate |
| Focal loss for imbalance | `bai2022calibratedfocal` | Calibrated focal loss for imbalanced semantic labeling (ISPRS Vaihingen/Potsdam) |
| Curriculum training | `bhat2021cileanet` | Curriculum-based incremental learning for remote-sensing image classification |

Draft response line: "We thank the reviewer. The two suggested works address image formation for synthetic aperture sonar rather than classification, so we did not find a direct link to our modules; instead, the new paragraph in Section VI discusses remote-sensing classification studies that use cascaded hierarchies [sen2022], focal loss under class imbalance [bai2022] and curriculum training [bhat2021], and what would transfer."
