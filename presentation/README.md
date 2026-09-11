# UBMK 2026 presentation

- **3289 - Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images.pptx** — editable PowerPoint; 16 main slides, one references slide, eight backup slides. Reference slide 17 is visible; slides 18–25 are hidden from the normal slide show, but can be opened when needed. Speaker notes are embedded on every slide.
- **3289 - Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images.pdf** — matching vector PDF companion containing all 25 slides, suitable as a display fallback.
- **speaker-notes.pdf / speaker-notes.md** — rehearsal script, slide timing, and delivery cues.
- **previews/** — individual slide previews and three contact sheets. Rendered from the PDF with `pdftoppm`; `build_presentation.py` does not produce them.

The main talk targets 15 minutes, with 5 minutes left for questions. Rehearse aloud and adjust to your natural pace. The notes are prompts: pause to explain images and charts rather than reading them rapidly. Confirm the presenter name in your spoken introduction, and use the room and time in your author instructions.

The presentation uses the paper's reported results and genuine training grain patches. Figures, charts, text, and diagrams were laid out specifically for projection. The charts and diagrams are editable PowerPoint objects. A consistent class palette is used throughout: navy peloid, gold ooid, rose broken ooid, teal intraclast. Slide 12 uses verified test-set errors and the confusion matrix reproduced from the full-model checkpoint. Other grain examples are labeled as illustrative images.

The supplied UBMK template is retained as the presentation base, with its current 2026 footer artwork and 16:9 dimensions. Its instructional text and inherited legacy background are covered by the new content. Original template: https://ubmk.org.tr/wp-content/uploads/2026/08/UBMK-2026-Sunum.pptx (downloaded 11 September 2026).

The layout was checked against explicit text widths/heights, every PDF slide was visually reviewed, and PowerPoint slide/notes counts were checked. The PDF is generated from the same drawing instructions rather than exported by Microsoft PowerPoint. Check the PPTX once on the computer you will use, since font rendering can vary between applications. Arial is used throughout.

To rebuild on this Mac:

```sh
/tmp/facies-slides-venv/bin/python presentation/build_presentation.py
```

Dependencies are listed in requirements.txt. The script uses Arial fonts under /System/Library/Fonts/Supplemental; change the font paths for another platform. Keep the repository's data/processed grain patches and split metadata available when rebuilding. The delivered PowerPoint and PDF are self-contained and do not require the code or data.

Results sources: manuscript Table I, Table II, and Results and Discussion. Image origins and selected grain metadata: image-provenance.json. The manuscript and experiments were not modified.

Revision: speaker notes were brought back in line with the redrawn slides. Slide 5's script now walks the three real panels and the ringed ooid; slide 6's script uses tree language and states the 0.5 threshold; slide 7 names the head geometry; slide 9 states the per-head alpha values and says "q" rather than "p-t", which is what the equation on the slide actually shows; slide 10 names the optimizer. Per-slide timings were then redistributed in proportion to script length, so every slide sits between 113 and 118 words per minute and the total stays at 900 seconds.

Revision (co-author review, A. Mutlu): the hierarchy slide is redrawn as a top-down binary decision tree. Each internal node now splits visibly into a terminal class on the left and the next decision on the right, instead of the previous vertical staircase; edge colours match the leaf each branch reaches, and the 0.5 routing threshold is stated on the slide. Implementation details were infused into the mechanism slides rather than added as a separate slide: head geometry 512 -> 128 -> 1 and dropout 0.3 on slide 7, the per-head focal-loss weights 0.25 / 0.50 / 0.75 on slide 9, and AdamW with weight decay 0.0001 and batch 32 on slide 10. Backup B remains as the consolidated lookup table.

Revision: the workflow slide now shows real imagery instead of four schematic boxes. Panel 1 is a plane-polarised-light crop of micrograph WT13-ES0023; panel 2 is the same crop with the expert LabelMe polygons in the deck palette (42 peloids, 7 intraclasts, 2 ooids, 2 broken ooids); panel 3 is the masked 96x96 patch of one ooid from that crop, ringed in white on panel 2 so a single grain can be followed across all three panels. The patch is chosen automatically as the grain closest to 45 per cent masked area, so the blacked-out background is visible rather than filling the window. Regenerate with `build_workflow_assets.py`; provenance in `workflow-provenance.json`.

Revision: four slides now show the training mechanism rather than summarising it. Slide 7 gives the per-head supervision matrix (which grains contribute to each head's loss, and which are excluded); slide 8 contrasts the natural split with an example 32-grain batch and states the ooid-like pool arithmetic; slide 9 annotates the focal-loss equation term by term; slide 10 replaces the epoch strip with a backbone/head updated-or-frozen grid per phase. The architecture diagram moved to Backup H. Slide 14 replaces the illustrative look-alike patches with the model's verified confusion matrix and real misclassified grains.

Verification: `verify_error_analysis.py` re-runs `checkpoints/exp_combined/best_model.pth` (SHA-256 recorded) over the 529-grain test split with six-view TTA and writes `verified-error-analysis.json`. It reproduces balanced accuracy 83.54% and overall accuracy 92.06%, and the confusion matrix on slide 14 is taken from that run, not transcribed. Requires the project's torch environment, not the slide venv.

Revision: the main comparison now reports both BA and OA. Backup C gives recomputed two-sided paired t and Wilcoxon tests, split win counts, and a dependence caveat. The truncated BA plot was replaced by a comparison table. The 15× sampling factor is explicit on slides 8 and 17. All class outcomes are aligned on the right in the hierarchy diagram.

Submission logistics remain unconfirmed: the website previously listed 1 September 2026 for slides. Check the latest author email or ask the organizers whether this deck can still be submitted; no organizer was contacted during this task.

Error-analysis verification: `python3 presentation/verify_error_analysis.py` reproduced the original-model matrix [[431,11,0,18],[3,36,3,0],[0,0,5,1],[3,2,1,15]], BA 83.54296%, and OA 92.06049%. The checkpoint hash, per-grain predictions, and input split are retained in verified-error-analysis.json. This agrees exactly with article/245112075_v2.tex, tab:confusion. No model was retrained. The verification script uses the repository ML environment.

Slide 12 now combines that matrix with actual peloid-to-intraclast and intraclast-to-peloid errors. Backup E plots each paired BA and OA change. Decision labels and smaller model annotations were enlarged to at least 16pt.
