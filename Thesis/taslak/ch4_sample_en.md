# Chapter 4 sample — reasoning-first draft (English)

Scope of the sample: the chapter opening and the hierarchical-model section.
Numbers are taken from `results/r1/summary/tables.json` (IEEE R1).
Items marked **[check]** need confirmation before they go into the thesis.

---

## 4 MATERIALS AND METHODS

The task is to assign each grain in a thin-section micrograph to one of four
classes: peloid, ooid, intraclast or broken ooid. Two properties of the data
shape almost every methodological decision in this chapter.

The first is imbalance. Of the 2,642 annotated grains, 87.1% are peloids and
only 29 (1.1%) are broken ooids. A classifier that calls every grain a peloid
reaches 87% accuracy and recognises none of the grains that a sedimentologist
actually needs to count. Accuracy is therefore the wrong yardstick, and a model
that is not designed for imbalance will learn mostly about peloids.

The second is visual overlap. Diagenesis replaces the internal fabric of many
ooids and intraclasts with micrite. Peloids are micritic by definition, so an
altered ooid or intraclast can look like a peloid. The classes are not separated
by clean visual boundaries, and some errors are expected even from an expert.

These two properties raise three questions, which the rest of the thesis
answers in turn:

- **RQ1.** Can a model recognise all four classes, including the rarest one?
- **RQ2.** Which design choices actually matter, once the noise of a small test
  set is taken into account?
- **RQ3.** Where do the remaining errors come from?

The data and the preparation of model inputs are described first (Sections
4.1–4.3). Section 4.4 explains why a single train–test split cannot answer RQ2
and defines the splits used instead. The models and training methods follow
(Sections 4.5–4.8); each is introduced together with the problem it was meant to
solve. Methods that were tried and set aside are summarised briefly, with
details in Appendix B.

---

## 4.7 Hierarchical Model

### 4.7.1 Why a hierarchy

A flat classifier learns the four classes through a single softmax output.
Every training grain contributes to every decision boundary, so the boundaries
are shaped mostly by the class with the most examples. In this dataset, the
boundary between intact and broken ooids, the rarest and hardest distinction,
receives most of its gradient from about 1,380 training peloids that play no
part in it.

Petrographic description suggests a different organisation of the problem. A
peloid is recognised by what it lacks: it is a micritic grain without internal
structure. Ooids and intraclasts are recognised by what they have: concentric
cortical laminae around a nucleus in ooids, and a fragment of earlier sediment
with its own fabric in intraclasts. A broken ooid is an ooid whose cortex is
incomplete. The four classes are therefore not equally far apart. Separating
peloids from the rest is a question about the presence of internal structure.
Separating ooid-like grains from intraclasts is a question about which structure
is present. Separating intact from broken ooids is a question about the
completeness of the cortex, and it only makes sense once a grain is known to be
ooid-like.

The hierarchical model encodes this as three binary decisions, each taken by a
separate classifier head:

1. Is the grain a peloid?
2. If not, is it ooid-like (intact or broken) or an intraclast?
3. If it is ooid-like, is it intact or broken?

Each head is trained only on the grains that reach it. The third head learns
from the roughly 140 ooid-like training grains and from nothing else, so its
decision boundary is fitted to the grains it has to separate.

The class probabilities follow from the chain rule. For an intraclast, for
example,

  P(intraclast | x) = (1 − P(peloid | x)) · (1 − P(ooid-like | x, not peloid)).

### 4.7.2 What the hierarchy was expected to do, and what it did

The design rests on a hypothesis: isolating the rare decisions should help the
model learn them. This thesis tests that hypothesis rather than assuming it.

On the ten development splits, a hierarchical and a flat model trained with the
same class-weighted loss reached 80.7% and 80.5% balanced accuracy, and the
hierarchical model was better on five of the ten splits (Section 5.3.1). On the
final splits the difference was again small and not significant (80.3% vs 79.8%,
p = 0.62). The gain over a flat baseline reported in the UBMK paper came from the
training method, not from the hierarchy.

The hierarchy is nevertheless kept in the final model, for a different reason.
Every grain receives an output from all three heads, so each misclassification
can be traced to the decision where it occurred. This makes questions such as
"how many errors would remain if the first decision were always correct?"
answerable (Section 5.5). A flat model returns one probability vector and offers
no such decomposition. In this study, the value of the hierarchy is diagnostic
rather than predictive.

### 4.7.3 Architecture

All three heads share one feature extractor. With 2,642 grains, three separate
networks would each learn visual features from a fraction of the data; a shared
backbone lets every grain train the features, while the heads specialise. The
backbone is a ResNet-18 pretrained on ImageNet, with its final fully connected
layer removed, which maps each 96×96 patch to a 512-dimensional feature vector.
ResNet-18 was chosen over deeper networks because the inputs are small and the
dataset is small; a larger model adds capacity that this amount of data cannot
constrain. **[check: EfficientNet-B0 result on the seed-42 split — state the
number or drop the comparison]**

Each head is a small multilayer perceptron: Linear(512→128), ReLU, Dropout(0.3),
Linear(128→1), followed by a sigmoid. A head has 65,793 parameters; the whole
model has about 11.4 million, almost all in the backbone. At inference, the
heads are applied in order with fixed thresholds of 0.5 (Section 4.9).

---

## Notes for review (not thesis text)

- **[check with Arnaud]** "Petrographic description suggests…": the three
  questions (structure present? which structure? cortex complete?) are my
  reading of Flügel (2010) and Bathurst (1971). The IEEE paper only says the
  hierarchy is "informed by established petrographic criteria". Arnaud should
  confirm that this is how a sedimentologist would describe the distinctions.
- The flat-model gradient argument (1,380 peloids shaping the broken-ooid
  boundary) is the motivation, stated as a motivation. Section 4.7.2 reports
  that it did not translate into a measurable gain; the text does not claim
  otherwise.
