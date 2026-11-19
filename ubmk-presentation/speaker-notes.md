# Speaker notes — UBMK 2026

16 main slides · 15-minute talk · 5 minutes for questions. Slide 17 is references (visible). Slides 18–25 are hidden backup.

## How to use this file

Each slide has three parts.

- **THE ONE IDEA** — the whole slide in one sentence. If you forget everything else, say this one line and move on.
- **SAY** — the spoken script. One sentence per line. Every line is short enough to say in one breath. Pause at each line break.
- **CUE** — what to do with your hands and eyes. Never spoken.

Speak slowly. The script is written for about 115 words per minute, which is slow on purpose. Slow and clear beats fast and complete.

Read every line while you rehearse — the full script is the explanation. On stage, if you are behind the clock, skip the lines marked *(cut if late)*. Full script is about 135 words per minute; without those lines it is about 122, which is a comfortable pace.

## Three rules for delivery

**1. Say what is on the screen, then say why it is there.** Walk the slide: name the picture, read the number that matters, explain what it means. The audience is seeing it for the first time. They need you to describe it before they can follow any argument about it.

**2. Short sentences.** One idea per line. If a line needs a comma and an "although", split it in two.

**3. Point at one thing at a time.** Your hand tells the audience where to look. If your hand is still while you talk about a table, they are reading the whole table instead of listening.

## Words the audience may not know — define them the first time

| Word | Say it like this |
|---|---|
| Thin section | A rock slice cut so thin that light passes through it |
| Micritisation | Fine calcite mud replaces the inside of a grain, so the original pattern disappears |
| Peloid | Round grain, plain muddy inside, no structure |
| Ooid | Grain that grew in layers, like an onion |
| Broken ooid | A piece of an ooid: rings on one side, sharp edge on the other |
| Intraclast | A piece of older sediment, ripped up and moved |
| Recall | Of the real members of a class, how many did we find |
| Balanced accuracy | Average of the four recalls; every class counts the same |
| Overall accuracy | Share of all grains correct; peloids dominate it |
| Backbone / head | Shared part that reads the image / small part that answers one question |
| Focal loss | Loss that turns down the volume on easy examples |
| Oversampling | Showing the same rare grains more often during training |
| TTA | At test time, show each grain six ways and average the answers |

## The three sentences you must land

1. One grain class is 87% of the data; another is 29 grains. Plain accuracy hides that.
2. Splitting one four-way choice into three yes/no questions gives the rare decision its own training.
3. Sampling and staged training took broken-ooid recovery from 1 of 6 to 5 of 6 — and we pay for it in overall accuracy.

## If your mind goes blank

Say: "Let me go back to the main point on this slide." Then read THE ONE IDEA out loud. That is a complete sentence and it always fits.

For a question you did not hear: "Could you repeat the question, please?" For a question you cannot answer: "I do not have that result. I can check it and answer after the session." Both are normal and professional.

## One number that differs from the paper

The paper text (Section IV) says *33 peloids misclassified as intraclasts and 4 intraclasts as peloids*. The correct numbers, from the paper's own Table II and from the re-run checkpoint, are **18 and 3**. The slides use 18 and 3. Say 18 and 3. If someone points at the paper, say: "That sentence in the paper is a typing error; Table II and the confusion matrix give 18 and 3."

---

## 01. Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images

**Timing: 0:00–0:30 · ~68 spoken words · 136 wpm**

**THE ONE IDEA:** We name grains in microscope photos of rock, and the interesting grains are the rare ones.

**SAY**

Good morning.
I am Musawer Muradi, from Kocaeli University.
This work is with Arnaud Gallois, a geologist, and Alev Mutlu, in computer engineering.
We work with photos of rock, taken through a microscope.
In these photos there are small grains.
We train a model to say what kind of grain each one is.
The difficult part is that one kind of grain is almost all of our data.

**CUE:** Stand still. Point at the grain images when you say "small grains".

## 02. Tiny grains carry geological information

**Timing: 0:30–1:11 · ~92 spoken words · 135 wpm**

**THE ONE IDEA:** Grain type tells the geologist where the rock formed, but micritisation makes different grains look the same.

**SAY**

On the screen is a thin section.
It is a slice of rock, cut very thin, so light can pass through it.
Under the microscope we see the grains inside the rock.
A geologist looks at these grains and can say where the rock was formed: a lake, a lagoon, a beach.
The problem is that many grains look the same.
Very fine calcite mud grows inside a grain and covers the original pattern.
This is called micritisation.
After that, two different grain types can look like the same round grey circle. *(cut if late)*

**CUE:** Slow down on the last two lines. This is the reason the whole paper exists.

## 03. Four classes, subtle visual differences

**Timing: 1:11–1:55 · ~98 spoken words · 134 wpm**

**THE ONE IDEA:** The four classes, with real patches, and what each one looks like.

**SAY**

Here are four grains from our data. These are real images, not drawings.
The first one is a peloid. Round, grey inside, no pattern.
The second is an ooid. It grew in layers, so you can see rings inside it.
The third is a broken ooid. Some rings are still there, and one side is a sharp edge.
The fourth is an intraclast: a piece of older sediment, broken off and moved by water.
Each image is 96 by 96 pixels. *(cut if late)*
The model gets one image like this, and must choose one of the four names.

**CUE:** Point at each patch as you name it. Four points, four names. Do not rush this slide — it is where the audience learns the vocabulary.

## 04. A high accuracy can hide rare-class failure

**Timing: 1:55–2:43 · ~109 spoken words · 136 wpm**

**THE ONE IDEA:** A model that always says "peloid" is 87 percent correct and completely useless, so we use balanced accuracy.

**SAY**

This slide is our dataset in numbers.
2,642 grains, from 18 photos.
Peloid: 2,300 grains. That is 87 percent of everything.
Broken ooid: 29 grains. About 1 percent.
Now think about a model that always answers "peloid", without looking at the image.
It is correct 87 percent of the time.
But it never finds a single ooid, intraclast, or broken ooid.
So our main number is balanced accuracy.
It measures each class separately, then takes the average of the four.
A class with 29 grains counts the same as a class with 2,300. *(cut if late)*

**CUE:** Pause after "87 percent of the time". Let them feel the problem before you give the solution.

## 05. From expert annotations to grain predictions

**Timing: 2:43–3:47 · ~145 spoken words · 136 wpm**

**THE ONE IDEA:** How we get from one photo to one grain image: the expert draws the outlines, we cut and mask each grain.

**SAY**

This slide shows how we go from a photo to one grain.
On the left is the photo, from Dorset in southern England.
The grains are touching each other, and the edges are not clear. *(cut if late)*
In the middle is the same photo, with the expert's work on top of it.
Arnaud drew a line around every grain and gave it a name. The colours are the four classes.
In this small area: 42 peloids, 7 intraclasts, 2 ooids, 2 broken ooids.
One ooid has a white ring around it. On the right is that same grain, alone.
We cut a 96 by 96 box around it, and paint everything outside the expert's line black.
So the model sees one grain, and nothing around it.
One important point: the expert draws the outlines. *(cut if late)*
We do not find the grains. We give them names.

**CUE:** Point at the white ring, then move your hand to the right panel. Make them follow one grain across the slide.

## 06. Replace one four-way choice with three decisions

**Timing: 3:47–4:50 · ~142 spoken words · 135 wpm**

**THE ONE IDEA:** Instead of one four-way choice, three yes/no questions in a row, so the rare grains get a question of their own.

**SAY**

This is how the model decides, drawn as a tree.
Instead of one four-way choice, we ask three yes-or-no questions, one after another.
Question 1: is this a peloid?
If yes, we stop. The answer is peloid.
If no, we go to Question 2: is it ooid-like, or is it an intraclast?
If intraclast, we stop.
If ooid-like, Question 3: is the ooid whole, or is it broken?
Each question gives a number between 0 and 1, and above 0.5 means yes.
Why in this order? Because of the peloids. *(cut if late)*
All 2,300 peloids leave the tree at Question 1.
So Question 3 only sees ooids and broken ooids: about 150 grains instead of 2,600.
The weakness: if Question 1 is wrong, the grain goes down the wrong branch and cannot come back.

**CUE:** Trace a broken ooid down the right side, through all three questions. Then a peloid, stopping at the first. Two fingers, two paths.

## 07. Each head learns only from its relevant grain labels

**Timing: 4:50–5:57 · ~150 spoken words · 134 wpm**

**THE ONE IDEA:** One ResNet, three heads; the table shows which grains train which head, and a dash means the grain is removed from that head.

**SAY**

At the top of the slide: the image goes into one ResNet-18, which gives 512 numbers.
All three heads read those same 512 numbers.
In the table, the rows are the four classes, and the columns are the three heads. *(cut if late)*
The 1 and the 0 are the answers we give the model during training.
Read the peloid row. Head 1 gets the answer 1. The other two heads get a dash.
The dash does not mean zero. It means we remove this grain from that head's training.
Now read the broken ooid row: 0, 1, 0. A broken ooid trains all three heads.
So head 3 only ever sees ooids and broken ooids. The 2,300 peloids never reach it.
And these answers come from Arnaud's labels, not from head 1's prediction, so a mistake by head 1 cannot damage head 3.

**CUE:** Point at one dash and say "removed, not zero". Then read the broken ooid row out loud: 0, 1, 0.

## 08. Rebuild the batch so rare grains are seen repeatedly

**Timing: 5:57–7:04 · ~150 spoken words · 134 wpm**

**THE ONE IDEA:** There are 17 broken ooids, so a random batch of 32 usually contains none — we build every batch by hand instead.

**SAY**

On the left is our training data as it is.
1,380 peloids. 126 ooids. 62 intraclasts. And 17 broken ooids.
17. If we take 32 grains at random, most batches contain no broken ooid at all.
The model cannot learn from something it never sees.
So we build the batch ourselves. On the right is one example.
Every batch of 32 has 16 peloids, 8 intraclasts, and 8 ooid-like grains.
And in the ooid-like group, we put each broken ooid into the list 15 times.
That makes 381 entries in the list, and 255 of them are broken ooids. *(cut if late)*
So in those 8 places, about 5 are broken ooids.
It is the same 17 grains again and again, rotated and flipped. Nothing here is synthetic.

**CUE:** Point at the 17 on the left bar chart, then at the 8 ooid-like squares on the right. Say "the same 17 grains" clearly — otherwise people assume you generated images.

## 09. Focal loss reduces the influence of easy examples

**Timing: 7:04–8:12 · ~154 spoken words · 136 wpm**

**THE ONE IDEA:** The loss counts a hard grain much more than an easy one, because thousands of easy peloids would otherwise decide everything.

**SAY**

This is the loss function: the number the model tries to make small.
q is the probability the model gave to the correct answer. Right and confident means q near 1.
Look at the middle part: 1 minus q, squared.
If the model is already right, q is 0.9, and this part is 0.01. Almost nothing.
If the model is wrong or unsure, q is 0.2, and this part is 0.64.
So the difficult grain counts much more than the easy one. Here, 64 times more.
We need this because most peloids are easy.
Without it, thousands of easy peloids decide everything, and the few difficult grains are lost.
Alpha is a second weight, one value for each head: 0.25, 0.50 and 0.75. *(cut if late)*
Then we add the losses of the heads that are training. *(cut if late)*

**CUE:** Point at q, then at the bracket, then at the two example numbers at the bottom. Say "q", not "p-t" — q is what is written on the slide.

## 10. Four phases control which parameters are updated

**Timing: 8:12–9:19 · ~151 spoken words · 135 wpm**

**THE ONE IDEA:** Four training phases; the table shows which parts of the network are allowed to change in each one.

**SAY**

We do not train everything at the same time. We train in four phases.
This table shows what can change in each phase.
"Updated" in green means those weights learn. "Frozen" in grey means they stay.
Phase 1, epochs 1 to 10: the ResNet is frozen. Only the three heads learn.
Phase 2, epochs 11 to 25: the ResNet is open, and we train head 1.
Phase 3, epochs 26 to 40: head 1 is frozen, and heads 2 and 3 learn.
Look at the ResNet row in this column. It is still being updated.
So in this phase, the shared part of the network is changed by the rare grains only.
Phase 4, epochs 41 to 50: everything together, with a very small learning rate, to finish. *(cut if late)*
We keep the epoch with the best validation balanced accuracy: epoch 28, inside Phase 3.

**CUE:** Read down the ResNet row first, then head 1. Stop your hand on the Phase 3 column — that is the important one.

## 11. Evaluate the classes equally

**Timing: 9:19–10:15 · ~126 spoken words · 135 wpm**

**THE ONE IDEA:** 529 test grains, only 6 of them broken ooids, measured per class and repeated over 10 splits.

**SAY**

Now, how we measure.
We split the grains 60, 20, 20 percent: training, validation, and test.
The test set has 529 grains, and only 6 of them are broken ooids.
Only 6. Please remember that number.
Recall means: from the grains that really are ooids, how many did we find?
Balanced accuracy is the average of the four recalls.
Overall accuracy is all correct grains divided by all grains, so the peloids decide it.
At test time we show the model the same grain 6 times: the original, flipped 2 ways, rotated 3 ways.
Then we average the answers. *(cut if late)*
And we repeat the whole experiment on 10 different splits, to see how much the split changes the result.

**CUE:** Say "only 6" slowly. Slide 13 does not work if they forget it.

## 12. Minority recovery improves across the pipeline

**Timing: 10:15–11:18 · ~141 spoken words · 134 wpm**

**THE ONE IDEA:** Each row adds one method; the rare grains improve and the overall accuracy falls.

**SAY**

Each row of this table adds one more method.
Row 1 is the tree alone. Balanced accuracy 63.3. Broken ooids: 1 found out of 6.
Row 2 adds the hand-built batch, with the 15 times repetition. 77.7, and 4 out of 6.
This is the biggest single jump in the paper. It came from the data, not from the network.
Row 3 adds the 6 views at test time: 80.0. *(cut if late)*
Row 4 adds the four training phases: 83.5, and 5 out of 6 broken ooids.
Now look at the last column, overall accuracy.
It goes down, from 96.2 to 92.1.
We find more rare grains, and we lose some peloids.
In two slides I will show you exactly which peloids we lost.

**CUE:** Move your hand down the balanced accuracy column, then across to the last column. Say "5 out of 6", not only "83.3 percent" — people remember grains, not percentages.

## 13. A modest BA gain comes with lower overall accuracy

**Timing: 11:18–12:28 · ~158 spoken words · 135 wpm**

**THE ONE IDEA:** Against a flat ResNet over 10 splits we are better on balanced accuracy, worse on overall accuracy, and the difference is not significant.

**SAY**

Here we compare our model with a normal flat ResNet-18: no tree, no phases, the same 10 splits.
Balanced accuracy: the flat model 72.8, our model 75.5. We are 2.7 points better.
Overall accuracy: the flat model 93.3, our model 88.8. We are 4.5 points worse.
Why do the two numbers go in different directions? Because of the 6 broken ooids.
One single broken ooid is worth 4.2 points of balanced accuracy.
The same grain is worth only 0.19 points of overall accuracy.
And I want to be clear: with 10 splits, our 2.7 points is not statistically significant.
The splits share data, so the test only gives an indication.
And on the original split in the paper, the flat model is the better one.
So this is a trade-off, not a win.

**CUE:** Pause after the one-grain comparison. Say the last four lines calmly — saying them yourself is much better than being asked.

## 14. Half the errors cross the peloid–intraclast boundary

**Timing: 12:28–13:28 · ~136 spoken words · 136 wpm**

**THE ONE IDEA:** Half of all errors are peloid confused with intraclast, and those grains are hard for people too.

**SAY**

This is the confusion matrix on the 529 test grains.
We ran the saved model again to produce it, so these are measured numbers. *(cut if late)*
Rows are the true class, columns are what the model answered, and the diagonal is correct.
The number to look at is 18.
18 peloids that the model called intraclast.
And in the other direction, 3 intraclasts called peloid.
Together that is 21 errors, out of 42 in total. Half of our errors are in this one place.
On the right are some of those grains. Round, grey, no structure inside.
After strong micritisation, a peloid and a small intraclast really can look the same, and two geologists can disagree as well.
And in the bottom row: broken ooids, 5 correct out of 6.

**CUE:** Show the rows and the columns with your hand before you say any number. Then point at 18, then at 3, then at the grain images.

## 15. A focused benchmark, with a clear next step

**Timing: 13:28–14:13 · ~102 spoken words · 136 wpm**

**THE ONE IDEA:** Small test set, one formation, expert outlines needed — and what we do next.

**SAY**

Now the limits of this work, clearly.
6 broken ooids in the test set is very few. Our 83 percent recall means 5 grains out of 6.
All the photos come from one formation and one microscope, and one person made all the labels.
And the model needs the expert's outline before it can do anything.
What we want to do next.
Test the model on rock from other places and other laboratories.
Choose the 0.5 thresholds using the validation set, instead of fixing them. *(cut if late)*
And build a tool that helps the geologist, not one that replaces the geologist.

**CUE:** Calm voice. Saying the limits yourself makes the question session much easier.

## 16. Geological structure + attention to rare grains

**Timing: 14:13–15:00 · ~105 spoken words · 134 wpm**

**THE ONE IDEA:** Geological order of questions, batch design for the rare class, and repeated splits before believing the result.

**SAY**

Three things to take away.
First: we put the geologist's own order of questions inside the model, as three yes-or-no decisions.
Second: for the rare class, the way we built the batch mattered more than the network. 1 out of 6 became 5 out of 6.
Third: with 29 grains in a class, one split is not enough. We repeated it 10 times, and the advantage became smaller.
Our final numbers: 83.5 percent balanced accuracy, 92.1 percent overall accuracy, and 5 of 6 broken ooids.
Thank you for your attention.
I am happy to answer your questions.

**CUE:** Count the three points on your fingers. Then stop talking and leave this slide on the screen.

## 17. Selected references

**Timing: Backup / not timed**

No script. Leave it up if the discussion continues. The full bibliography is in the paper.

## 18. Full ablation results

**Timing: Backup / not timed**

**THE ONE IDEA:** The per-class numbers behind slide 12.

**SAY**

These are the values from Table II of the paper.
Balanced accuracy is the mean of the four recalls.
The staged row improves broken ooid and intraclast recall, and loses a little peloid and ooid recall.

**CUE:** Use only if someone asks about per-class trade-offs.

## 19. Training and inference at a glance

**Timing: Backup / not timed**

**THE ONE IDEA:** Every hyperparameter on one slide.

**SAY**

Shared ImageNet ResNet-18, 3 heads of 512 to 128 to 1, dropout 0.3.
AdamW, weight decay 1e-4.
Phases of 10, 15, 15 and 10 epochs.
Learning rates 1e-3, 1e-4, 1e-4, 1e-5.
Broken ooids repeated 15 times in the ooid-like pool.
Routing thresholds fixed at 0.5.
At inference we average head logits over the 6 views, then route.

**CUE:** Read the number that was asked for. Do not read the whole slide.

## 20. Paired results: the gain is metric-dependent

**Timing: Backup / not timed**

**THE ONE IDEA:** Balanced accuracy p is 0.09, overall accuracy p is 0.01 the other way; both exploratory.

**SAY**

For balanced accuracy, the paired t-test gives p equal to 0.09, and Wilcoxon 0.13.
The hierarchy wins 7 splits out of 10.
So there is no established advantage at the 0.05 level.
For overall accuracy, the t-test gives 0.01 and Wilcoxon 0.004.
The hierarchy loses 9 splits and ties 1.
That decrease is the stronger signal of the two.
These tests are uncorrected, and the splits overlap, so they are exploratory, not population evidence.

**CUE:** If asked "is your model better?", answer: higher mean balanced accuracy, lower overall accuracy, no established superiority.

## 21. Questions we expect

**Timing: Backup / not timed**

Short answers. One or two sentences, then stop and let them ask for more.

- **Why a hierarchy?** It follows how a sedimentologist decides, and it gives the intact-versus-broken decision its own training signal.
- **Why ResNet-18?** Small pretrained backbone for a small dataset. We do not claim it is optimal.
- **Does it always beat a flat model?** No. On the original split the flat model wins on balanced accuracy; over 10 splits our mean is higher but not established.
- **Can it run on a new thin section automatically?** Not yet. We start from expert outlines, and it needs testing on other datasets.
- **Would a bigger model help?** We tried. EfficientNet reached 59 percent balanced accuracy, a 5-model ensemble 73.5 percent, against 83.5 for this model. Capacity was not the limit.
- **Only one annotator?** Yes, and that is a limitation. We have no inter-annotator agreement to report.
- **Why not SMOTE or GAN augmentation?** We repeat real grains instead of generating new ones; with 29 broken ooids we did not trust synthetic texture.

## 22. The tradeoff is visible on individual paired splits

**Timing: Backup / not timed**

**SAY**

Each point is our model minus the flat model, on one matched split, in percentage points.
Positive is our favour.
Left panel, balanced accuracy: 7 gains, 3 losses.
Right panel, overall accuracy: 9 losses, 1 tie.
This is the same 10 comparisons as the table, drawn one by one.

**CUE:** Use when someone asks whether the mean hides variability.

## 23. Validation selects the checkpoint across all four phases

**Timing: Backup / not timed**

**SAY**

This is the recorded validation balanced accuracy from the combined training run.
The coloured bands are the four phases.
The best score is about 82.7 percent at epoch 28, inside phase 3.
So we evaluate that checkpoint, not the state at epoch 50.
This curve describes one run. It does not by itself prove staged training helps; the ablation does that.

**CUE:** Explain the vertical marker first. Never call this a test curve.

## 24. Class weights and loss reduction are explicit

**Timing: Backup / not timed**

**SAY**

Alpha goes to label 1, 1 minus alpha to label 0.
Head 1 weights peloids 0.25 and non-peloids 0.75.
Head 2 is equal.
Head 3 weights intact ooids 0.75 and broken ooids 0.25.
So alpha does not favour broken ooids. Their exposure comes from sampling instead.
Gamma is 2 for all heads.
Each head averages over its eligible grains, and the active heads are added with equal weight.
Freezing parameters does not stop BatchNorm running statistics under model dot train.

**CUE:** For questions about target conventions, masked gradients, or what "frozen" means.

## 25. The shared feature vector feeds three independent heads

**Timing: Backup / not timed**

**SAY**

The patch enters a pretrained ResNet-18 with the classifier removed.
The 512 features feed three independent MLPs.
Each head: 1 hidden layer of 128, ReLU, dropout 0.3, 1 logit.
Training masks decide which grains reach which loss.
At inference the sigmoid outputs are routed through the tree.
The heads never feed each other.

**CUE:** Use this diagram to separate three things: shared features, masked supervision, inference routing.
