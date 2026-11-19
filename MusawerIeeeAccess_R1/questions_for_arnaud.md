# IEEE Access revision — questions for Arnaud

Manuscript Access-2026-56207 (rejected with encouragement to resubmit; only ONE resubmission allowed, so every reviewer point needs an answer).
Musawer is running the machine-learning experiments. The points below need your geological expertise. For each one we only need a short answer or a decision; we will draft the text and send it back to you for checking.

---

## 1. Data from other formations (Reviewer 1, point 1 + Reviewer 2)

**Reviewer 1:** "The dataset is derived merely from 18 micrographs of one carbonate succession. Tests on thin sections from other formations, sample preparation workflows and imaging devices are absent … It is suggested to add cross formation tests or thoroughly discuss this limitation."
**Reviewer 2:** asks us to state explicitly that cross-formation testing is an essential next step.

The reviewer accepts either new tests **or** a thorough discussion. Questions:

- a) Do you have PPL micrographs from **another formation** (or another lab / another microscope) that contain peloids, ooids, intraclasts and broken ooids? Even 2–4 images would allow a small external test (you would need to annotate them in LabelMe, as before).
- b) If not: are there **further micrographs from the same 9 thin sections** (or other Mupe Member samples) that were not used? A test on new images from the same succession is weaker, but still useful.
- c) For the limitation paragraph: what differs between labs/formations that could affect the images? (e.g. thin-section thickness, staining, microscope/camera, magnification, white balance, grain-size range, degree of diagenesis). A few bullet points are enough; we will write the paragraph.
- d) Microscope, camera and magnification used for the 18 micrographs (for the Methods section).

## 2. Micritisation severity vs. error rate (Reviewer 1, point 9)

**Reviewer 1:** "Misclassification between peloids and intraclasts induced by micritisation is briefly explained, while error rates corresponding to varying alteration degrees are not quantified. Further correlation analysis between images and alteration intensity is encouraged."

On the test set the model makes 18 peloid → intraclast and 3 intraclast → peloid errors (21 test intraclasts in total). Our proposal:

- We prepare a scoring sheet with grain images (all intraclasts and the misclassified peloids, plus a random set of correctly classified peloids), **in random order and without the model's prediction**, so the scoring is blind.
- You score each grain on a simple scale, for example 0 = no micritisation, 1 = rim only, 2 = partial, 3 = complete / original fabric not visible.
- We then compute error rates per score.

Questions:

- a) Is such a score **reproducible** from the 96×96 px masked patches, or do you need the full micrograph context? (We can provide both.)
- b) Is a 0–3 scale appropriate, or would you define the levels differently?
- c) Roughly how many grains could you score? (about 60–80 grains would be ideal)
- d) If you think a reliable score is not possible, a short explanation why is also a valid answer — we would then write it as a limitation.

## 3. Future work (Reviewer 1, point 11)

**Reviewer 1:** "The description of future work is overly general … It is advised to elaborate practical deployment bottlenecks, e.g., constructing geologically constrained synthetic thin section samples and optimizing inference threshold strategies."

We will write the ML parts (thresholds, external validation protocol). From you we need 3–5 sentences on:

- a) What would make a synthetic grain **geologically valid** (e.g. ooid cortex lamination geometry, nucleus types, realistic fracture surfaces for broken ooids, micritisation patterns)?
- b) Which **other successions / grain assemblages** would be the most useful next test cases, and are samples accessible to us?

## 4. Recent geological literature (Reviewer 1, point 10)

**Reviewer 1:** "Recent literature on hierarchical classification for geological imagery and extreme class imbalance visual recognition is incomplete."

We will search the ML side. Do you know recent (2022–2026) papers on **automated / quantitative carbonate grain or microfacies identification** that we are missing? Titles or DOIs are enough.

## 5. Small factual check

The current Methods text does not say how many micrographs come from each thin section, or the magnification/scale of the images. Could you confirm both (or point us to the table in your thesis)?

A sentence on thin-section preparation was drafted earlier but is currently hidden (commented out) in the manuscript: "Rock samples were vacuum-impregnated with blue epoxy resin to highlight connected porosity, then cut and ground to a standard petrographic thickness of 30 µm." Is this correct for these nine samples, and may we restore it? It directly supports the answer to point 1 (preparation workflow).

---

Thank you! If any point is easier to discuss in person, Musawer can come by.
