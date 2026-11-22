# R2.2 audit — broken-ooid claims (and related overstatements)

Reviewer 2.2: broken-ooid conclusions rest on 6 test grains; tone down.

Evidence now available (10 repeated splits, test, TTA, broken-ooid recall mean ± SD):

| Model | Broken-ooid recall | Range |
|---|---|---|
| Hierarchical, paper recipe | 60.0 ± 17.9 | 33–100 |
| Hierarchical + weighted CE (hier_wce) | 68.3 ± 18.3 | |
| Flat CE | 58.3 ± 26.4 | |
| Flat CE + 15× oversampling | 61.7 ± 13.7 | |
| Flat focal + oversampling | 61.7 ± 23.6 | |
| Flat weighted CE | 70.0 ± 15.3 | |
| Hierarchical, no oversampling (E4 os1) | pending (queue) | |

Reading: on 10 splits no model detects broken ooids reliably (≈60–70%, SD 15–26). The hierarchy gives no
broken-ooid advantage over a flat model (60.0 vs 58.3). The seed-42 numbers (16.7 → 66.7 → 83.3) are one
split = 6 grains; each step is one grain.

Wording below assumes framing A2 (hierarchy ≈ best flat model; value = modular diagnostics; recipe finding).

## Claims to change

| # | Where | Current claim | Problem | Proposed |
|---|---|---|---|---|
| 1 | Abstract (access.tex:55) | "targeted oversampling increased broken ooid recall from 16.7% to 66.7%, while the complete framework further improved it to 83.3%" | 1 → 4 → 5 grains of 6, presented as effect sizes | "On the original split, broken-ooid recall rose from 1/6 to 5/6 grains as components were added; across ten repeated splits mean broken-ooid recall was 60 ± 18%, so performance on this class remains uncertain." |
| 2 | Abstract | "achieved higher mean balanced accuracy across ten repeated stratified splits (75.51% versus 72.83%)" | Old Aug numbers; new E3 shows flat weighted CE 80.5 > hier 76.2 (p=0.037) | Replace with E3/E3h result per framing decision |
| 3 | Intro contribution 5 (_intro.tex:30) | "showing that targeted oversampling is the critical intervention for minority-class recovery, increasing broken-ooid recall from 16.7% … to 83.3%" | "critical" + single-split numbers | "an ablation study of each component; on the original split oversampling gave the largest change, and repeated-split experiments quantify how stable these effects are" (fill with E4 os1 vs os15 once done) |
| 4 | Results §ablation (_results.tex:57) | "raises broken ooid recall to 66.7% in a single step" | 1 → 4 grains | add "(from one to four of six grains)" and point to repeated-split E4 result |
| 5 | Results (_results.tex:60) | curriculum "broken ooid recall rises from 66.7% to 83.3%" | one grain; E5 shows curriculum not better than joint training | "(one additional grain)"; add E5 sentence |
| 6 | Results (_results.tex:7) | "broken ooids are identified correctly in five of the six test instances" | fine as count; add CI | keep, add "(95% CI 44–97%)" |
| 7 | Discussion (_dis.tex:9) | "Oversampling has the largest effect … Architecture alone cannot compensate … 15× provides the Stage 3 head with sufficient training signal to learn a decision boundary" | causal + "sufficient" not shown | "On the original split, oversampling produced the largest change in broken-ooid recall (1/6 → 4/6). Across repeated splits [E4]. With fewer than 20 training examples, these estimates remain imprecise." |
| 8 | Discussion (_dis.tex:13) | curriculum "improves balance across all four classes simultaneously … By directing the backbone's gradient updates …" | E5: joint ≥ paper; mechanism not shown | rewrite from E5 results |
| 9 | Discussion (_dis.tex:19) | "gradient isolation … Oversampling broken ooids within that sub-population is more effective than oversampling them within the full peloid-dominated training set" | **Contradicted**: flat CE + oversampling 61.7 vs hierarchical 60.0 broken recall | keep gradient isolation as motivation only ("intended to"), delete "is more effective" |
| 10 | Discussion (_dis.tex:17) | "Over 10 repeated stratified splits, the hierarchical model achieves the higher mean Balanced Accuracy" | true vs flat CE only; false vs flat weighted CE | qualify per framing |
| 11 | Conclusion (_conclusion.tex:7) | "Oversampling has the largest single effect … The staged training curriculum produces a more distributed improvement … no class falling below 71% recall" | single split; curriculum claim contradicted by E5 | rewrite after E4/E5 |
| 12 | Conclusion (_conclusion.tex:9) | "Five of the six … compared with one of six for the unmodified hierarchical base" + "they demonstrate the potential of hierarchy-aware learning strategies for addressing severe class imbalance" | single split; hierarchy not shown to help imbalance | add 10-split mean ± SD; "suggest" not "demonstrate"; credit imbalance-aware training, not hierarchy |
| 13 | Limitations (_dis.tex:75) | "indicative rather than definitive" | good; extend | add 10-split SD and that no model is reliable on this class |
| 14 | Conclusion (_conclusion.tex:9) | peloid–intraclast confusion "reflects a geological ambiguity that human analysts also find difficult in micritised grains" | E6: errors track grain size / patch truncation (16/18 truncated) | rewrite with E6 result (R1.8/R1.9) |

Keep as is (already cautious): _method.tex:233 (Wilson CI note), _results.tex:70 (flat 6/6 caveat), Table caption †.

## Depends on
- Framing decision (A2 vs A) — items 2, 10, 12.
- E4 queue (os1 = no-oversampling hierarchical on 10 splits) — items 3, 4, 7, 11.
- E5 final (10 seeds + paired tests) — items 5, 8, 11.
