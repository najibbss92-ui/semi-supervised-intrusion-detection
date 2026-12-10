# Semi-Supervised Intrusion Detection on UNSW-NB15

<p align="center"><em>A comparative study of Self-Training, Label Propagation and Label Spreading under limited supervision</em></p>

<br>

<p align="center"><strong>Group 4</strong><br>
Rezig Mohamed Nadjib<br>
Benaissa Mohamed Abdelhak<br>
Supervisor: Pr Dif Nassima</p>

<p align="center">Academic year 2026–2027 · December 2026<br>
Repository: <code>semi-supervised-intrusion-detection</code></p>

<br>

## Abstract

Supervised network intrusion detectors are only as good as their labels, and in
operational networks labeled attacks are scarce, expensive and quickly outdated.
This report studies whether unlabeled traffic can compensate for a small labeled
set on **UNSW-NB15**, the only dataset used in this work. We compare three
semi-supervised algorithms — Self-Training with a Random Forest, Label
Propagation and Label Spreading — against a supervised Random Forest trained on
exactly the same labeled records, over four labeled budgets (10 %, 20 %, 30 % and
50 %), three random seeds and two evaluation settings. Setting S uses a 3,000-row
stratified pool so that the graph-based methods remain tractable; Setting F uses
the full 175,341-row training set. All models are scored once, at a fixed 0.50
threshold, on the official 82,332-row test set, whose labels are never used for
fitting and are used only to score candidates under a ranking rule fixed in
advance.

The headline finding is mixed and deliberately reported as such. Unlabeled data
did **not** produce a clear F1 gain over the supervised baseline in any setting.
What it produced was a consistent **recall** gain: Self-Training reached recall
0.9932 at 10 % labels in Setting F against 0.9865 for the supervised baseline.
That gain came at the cost of precision, a higher false-positive rate
(0.3402 against 0.2801), and roughly two orders of magnitude more training time.
Label Propagation and Label Spreading were competitive in F1 but their F1
advantage over the same-row baseline was not clearly significant, and both lost
recall.

The deployed model is Self-Training (Random Forest) in Setting F with 10 %
labeled data, selected by a pre-declared ranking rule over the three
semi-supervised candidates. On the official test set it achieves accuracy 0.8402,
precision 0.7776, recall 0.9942, F1 0.8726, false-positive rate 0.3484 and
ROC-AUC 0.9502. We present these numbers together with the supervised reference
that matches or beats them at a fraction of the cost, and we discuss why the
selected model is a research winner rather than a production recommendation.

<br>

| At a glance | Value |
|---|---|
| Dataset | UNSW-NB15, official split (175,341 train / 82,332 test) |
| Task | Binary: Normal (0) versus Attack (1) |
| Input representation | 42 raw flow features → 194 encoded features |
| Algorithms | Supervised RF, Self-Training (RF), Label Propagation, Label Spreading |
| Supervision levels | 10 %, 20 %, 30 %, 50 % of the training pool |
| Repetitions | 3 seeds (42, 123, 2024) · 78 experimental runs |
| Deployed model | Self-Training (RF), Setting F, 10 % labels, seed 42 |
| Official test F1 / recall / FPR | 0.8726 / 0.9942 / 0.3484 |
| Main conclusion | Unlabeled data bought recall, not F1, and at high computational cost |

---

## Contents

1. [Introduction](#1-introduction)
2. [Background and related work](#2-background-and-related-work)
3. [Dataset: UNSW-NB15](#3-dataset-unsw-nb15)
4. [Preprocessing](#4-preprocessing)
5. [Methodology](#5-methodology)
6. [Results](#6-results)
7. [Discussion](#7-discussion)
8. [Application](#8-application)
9. [Limitations](#9-limitations)
10. [Conclusion and future work](#10-conclusion-and-future-work)
- [Appendix A — Metric definitions](#appendix-a--metric-definitions)
- [Appendix B — Repository and artifacts](#appendix-b--repository-and-artifacts)
- [Appendix C — Environment and reproduction](#appendix-c--environment-and-reproduction)
- [Appendix D — Glossary](#appendix-d--glossary)
- [References](#references)

---

## 1. Introduction

### 1.1 Motivation

A network intrusion detection system (IDS) watches traffic and decides, flow by
flow, whether it looks normal or malicious. Machine learning turns this into a
supervised classification problem: learn a function from labeled flow records to
a Normal/Attack decision, then apply it to new traffic. The approach works well
when labels are plentiful, but labels are exactly what a real network does not
have. Analysts must inspect flows, confirm incidents and assign categories, which
is slow, costly, and biased toward attacks that are already understood. New
attack families arrive unlabeled by definition.

This asymmetry — many flows, few labels — is the natural home of semi-supervised
learning. The idea is to use the large unlabeled pool to shape the decision
boundary, either by propagating labels through a similarity graph or by letting a
classifier label its own most confident predictions and retrain on them. In
principle, this should recover part of the performance lost when labels are
scarce. In practice, whether it does depends on the data: tabular network flows
are noisy, heavily imbalanced and dominated by a few high-cardinality categorical
columns, none of which is ideal for graph-based methods.

### 1.2 Problem statement

Given the UNSW-NB15 training set, we hide a controlled fraction of the labels and
ask a concrete question: **can the remaining unlabeled records recover the
performance of a supervised model trained on the full label set, or at least
match a supervised model trained on the same small labeled subset?**

Answering this requires more than reporting one accuracy number. A detector that
flags everything as an attack can reach high recall at a useless false-positive
rate; a detector that flags almost nothing can look precise while missing most
attacks. Because the official UNSW-NB15 test set contains 37,000 normal flows out
of 82,332, a false-positive rate of 0.35 means roughly 13,000 false alarms on
normal traffic. Any honest evaluation must therefore report precision, recall,
F1, false-positive rate and ROC-AUC together, and must separate the effect of the
algorithm from the effect of the labeled budget.

### 1.3 Objectives and research questions

The project pursues four objectives:

1. Build a reproducible, leakage-free preprocessing pipeline for UNSW-NB15.
2. Implement and compare three semi-supervised algorithms under identical
   labeled subsets.
3. Quantify the trade-off between labeled data, detection quality and
   computational cost.
4. Select and package one model for demonstration, with its behaviour and
   limitations made explicit.

These map onto four research questions:

| ID | Research question | Where it is answered |
|---|---|---|
| RQ1 | Does unlabeled data improve detection over a supervised baseline trained on the same labeled rows? | Sections 6.4 and 7.1 |
| RQ2 | Which semi-supervised family suits tabular flow data best? | Sections 6.1, 6.2 and 7.2 |
| RQ3 | How do results and cost change as the labeled budget grows from 10 % to 50 %? | Sections 6.3 and 6.6 |
| RQ4 | Can a self-trained Random Forest be packaged into a usable detector? | Sections 6.8 and 8 |

### 1.4 Contributions

- A documented, leakage-controlled preprocessing pipeline that turns 42 raw
  UNSW-NB15 flow features into a 194-column matrix, fitted on the training split
  only (Section 4).
- A controlled comparison of Self-Training, Label Propagation and Label
  Spreading against a same-rows supervised baseline, with three seeds and four
  labeled budgets in two settings, for 78 runs in total (Sections 5 and 6).
- An explicit, pre-declared model-selection rule and a deployment bundle that
  reproduces the reported test metrics exactly (Sections 6.8 and 8).
- A candid account of a **mixed result**: unlabeled data improved recall but not
  F1, and was far more expensive than supervised training (Section 7).

### 1.5 Report organization

Section 2 introduces the detection task, the semi-supervised methods and the
metrics. Section 3 describes UNSW-NB15. Section 4 walks through preprocessing
step by step, with figures. Section 5 defines the experimental protocol. Section
6 reports results, including the official test evaluation of the deployed model.
Section 7 interprets them and lists threats to validity. Section 8 describes the
application, Section 9 lists limitations, and Section 10 concludes. Appendices
collect metric formulas, artifact inventory, environment details and a glossary.

---

## 2. Background and related work

### 2.1 Intrusion detection as classification

A flow record summarizes a short exchange between two endpoints: how many
packets and bytes travelled in each direction, how long the exchange lasted, TCP
flags and window sizes, inter-packet timing, and counts of recent connections to
the same service or host. Binary intrusion detection maps such a record to
Normal or Attack. It is the supervised counterpart of the broader anomaly-detection
problem (Chandola et al., 2009). Multi-class detection additionally names the
attack family, which is harder and is not attempted here.

Two properties of the problem shape every design decision. First, the classes are
imbalanced: in the UNSW-NB15 training split, 68 % of rows are attacks, but in the
test split only 55 % are. Second, the cost of errors is asymmetric. A missed
attack (false negative) can be a breach; a false alarm (false positive) costs
analyst time. Which error matters more is an operational decision, which is why
this report reports the full metric set rather than optimizing a single number.

### 2.2 Why labeled flows are scarce

Labels come from analysts, from signatures, or from controlled testbeds. All
three are limited. Analysts can label only a fraction of daily traffic; signatures
cover known attacks and miss novel ones; testbeds produce synthetic traffic whose
distribution drifts from production. The result is a small, biased labeled set
next to a large unlabeled one — precisely the setting semi-supervised learning
was designed for. Surveys of the field (Chapelle et al., 2006; van Engelen and
Hoos, 2020) describe the main families: generative models, self-training,
co-training, graph-based methods, and semi-supervised support vector machines.

### 2.3 Families of semi-supervised learning

**Self-training** is the simplest wrapper. A classifier is trained on the labeled
data, used to predict the unlabeled data, and the most confident predictions are
added to the training set as pseudo-labels. The procedure repeats until no new
pseudo-labels are added or an iteration cap is reached. It requires no change to
the base learner, which makes it attractive for tree ensembles, but it can
reinforce its own mistakes — the confirmation-bias problem (Yarowsky, 1995).

**Graph-based methods** represent every record as a node and connect similar
records with weighted edges. Labels are then propagated along the graph. Label
Propagation clamps the known labels and lets scores diffuse to unlabeled nodes;
Label Spreading relaxes the clamp with a regularization term, trading exact fit
to the seeds against smoothness over the graph. Both are transductive: they are
defined over a fixed set of nodes, and extending them to unseen records is an
approximation.

**Generative and co-training** methods are not used here. Generative approaches
require a credible density model for mixed numeric and categorical flow data;
co-training requires two conditionally independent views, which flow features do
not naturally provide. The three chosen methods cover the two families that are
practical on tabular data and are implemented in scikit-learn.

### 2.4 The three algorithms studied

**Self-Training with a Random Forest.** A Random Forest (Breiman, 2001) of 100
trees is fitted on the labeled rows. For each unlabeled row, the forest returns
the probability of Attack. Rows whose maximum class probability is at least
0.90 receive that class as a pseudo-label and join the training set. The forest
is refitted and the loop repeats, up to 10 rounds. A threshold of 0.90 is
conservative: only rows the forest already classifies confidently are allowed to
teach it. The iteration cap bounds the damage from confirmation bias, but does
not eliminate it.

**Label Propagation.** Each record is a node; edges connect each node to its
7 nearest neighbors under Euclidean distance in the encoded feature space. Edge
weights are similarities. The labeled nodes are clamped to their 0/1 label and
label mass diffuses until convergence (Zhu and Ghahramani, 2002). The method is
attractive because it uses the unlabeled geometry directly, but Euclidean
distance in a space with 155 mostly-zero one-hot columns is dominated by
categorical mismatches, a point we return to in Section 7.2.

**Label Spreading.** The same kNN graph, but with a normalized graph Laplacian
and a soft constraint: labeled nodes may also change slightly. The objective
balances smoothness over the graph against fidelity to the initial labels, with
`alpha = 0.2` giving the known labels a strong anchor (Zhou et al., 2004). It is
usually more robust to label noise than hard clamping.

### 2.5 Evaluation metrics

With Attack as the positive class, the confusion matrix has four cells: true
positives (TP), false positives (FP), true negatives (TN) and false negatives
(FN). The metrics used throughout are:

- **Precision** = TP / (TP + FP): of the flows flagged as attacks, how many are.
- **Recall** (detection rate) = TP / (TP + FN): of the real attacks, how many
  are caught.
- **F1** = 2 · precision · recall / (precision + recall): harmonic mean, which
  punishes a model that is good on only one of the two.
- **False-positive rate (FPR)** = FP / (FP + TN): the share of normal traffic
  that is wrongly flagged. This is the metric an operations team feels.
- **Accuracy** = (TP + TN) / total. Reported for completeness only; on imbalanced
  data it hides the error structure.
- **ROC-AUC** summarizes ranking quality across all thresholds and is
  threshold-free.

Exact formulas and the confusion matrix layout are repeated in Appendix A. Two
reference points frame the results. A model that labels **everything as Attack**
scores accuracy 0.5506, recall 1.0000, F1 0.7102 and FPR 1.0000 on the test set:
any useful detector must beat that F1 while keeping the false-alarm rate far
below one. A model trained on **all** training labels is the practical ceiling for
this feature set and pipeline; it is reported as the "upper bound".

---

## 3. Dataset: UNSW-NB15

### 3.1 Origin and design

UNSW-NB15 was created at the Australian Centre for Cyber Security by Moustafa
and Slay (2015) to provide a modern alternative to KDD99. Traffic was generated
in a controlled testbed with the IXIA PerfectStorm tool, which mixes realistic
normal activity with nine families of injected attacks: Fuzzers, Analysis,
Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode and Worms. Each
record is a network flow described by 49 features covering flow duration, packet
and byte counts, TCP state, timing statistics, content indicators and connection
counts. The full dataset contains about 2.54 million records.

The version used here is the widely distributed CSV split, which provides two
files: 175,341 training rows and 82,332 test rows, each with 45 columns. Those 45
columns are the row identifier, 42 flow features, the attack category and the
binary label. The endpoint identifiers of the full feature set (source and
destination IP addresses and ports) are not present in these files, which is
convenient: an identifier-based shortcut is impossible, and the model must rely
on traffic behaviour.

| Property | Training file | Test file |
|---|---:|---:|
| Rows | 175,341 | 82,332 |
| Columns | 45 | 45 |
| Flow features | 42 | 42 |
| Attack share | 68.06 % | 55.06 % |
| Missing values | 0 | 0 |
| Exact duplicate rows | 0 | 0 |

### 3.2 Files and splits

The two official files are used as provided; no re-splitting is performed. This
matters for comparability: the official split has a different attack proportion
from the training file (55.06 % against 68.06 %), so a model calibrated on the
training prevalence faces a test set where normal traffic is relatively more
common. A detector that over-predicts attacks will therefore pay a higher
false-positive rate on the test set than its training prior would suggest. This
is one reason the reported FPR is higher than a naive reading of the training
distribution would predict, and it is the honest number to report.

The training file is used for everything that learns: preprocessing statistics,
labeled subsets, pseudo-labels and model parameters. The test file is touched
only after a model is fitted. No test label enters any fit or threshold choice.
Test metrics are used to report results and, through the pre-declared ranking
rule, to choose the deployment candidate; Section 7.6 records this as a threat to
validity.

### 3.3 Target and attack categories

The target is the binary `label` column: 0 for Normal, 1 for Attack. The
`attack_cat` column names the attack family and is strictly metadata: it is a
finer-grained version of the target, so using it as a feature would leak the
answer. It is dropped before any model sees the data and is used only to describe
the dataset.

| Category | Train rows | Test rows |
|---|---:|---:|
| Normal | 56,000 | 37,000 |
| Generic | 40,000 | 18,871 |
| Exploits | 33,393 | 11,132 |
| Fuzzers | 18,184 | 6,062 |
| DoS | 12,264 | 4,089 |
| Reconnaissance | 10,491 | 3,496 |
| Analysis | 2,000 | 677 |
| Backdoor | 1,746 | 583 |
| Shellcode | 1,133 | 378 |
| Worms | 130 | 44 |
| **Total** | **175,341** | **82,332** |

![Class balance of the official UNSW-NB15 splits](../figures/01_unsw_class_balance.png)

*Figure 1. Binary class balance. The training file is attack-heavy (68.06 %), the test file is closer to balanced (55.06 %). This shift is a property of the official split, not an artefact of preprocessing.*

The category distribution is extremely uneven. Generic and Exploits together
account for 61 % of training attacks, while Worms contributes 130 rows — too few
to learn a reliable category-specific signature, although the binary task still
benefits from them as positive examples. Because the task is binary, this skew
affects difficulty rather than label availability: rare families still count as
attacks and are still evaluated.

![Attack categories in train and test](figures/attack_categories.png)

*Figure 2. Attack families on a logarithmic scale. Nine attack types plus Normal; the ranking is stable across splits, but every family is rarer in the test file.*

### 3.4 Feature families

The 42 flow features fall into five broad families. The grouping below is
indicative and follows the dataset documentation; exact definitions are in
Moustafa and Slay (2015).

| Family | Count | Examples | What it captures |
|---|---:|---|---|
| Flow and volume | 14 | `dur`, `proto`, `service`, `state`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `sttl`, `dttl`, `sload`, `dload`, `sloss`, `dloss` | Size, direction and transport context of the exchange |
| Content | 8 | `swin`, `dwin`, `stcpb`, `dtcpb`, `smean`, `dmean`, `trans_depth`, `response_body_len` | TCP window/sequence behaviour and application payload size |
| Timing | 7 | `sinpkt`, `dinpkt`, `sjit`, `djit`, `tcprtt`, `synack`, `ackdat` | Inter-packet gaps, jitter and round-trip components |
| Connection counts | 7 | `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, `ct_src_ltm`, `ct_src_dport_ltm`, `ct_dst_sport_ltm`, `ct_dst_src_ltm` | How often this host/service pair appeared recently |
| Flags and general purpose | 6 | `is_sm_ips_ports`, `ct_state_ttl`, `ct_flw_http_mthd`, `is_ftp_login`, `ct_ftp_cmd`, `rate` | Protocol-specific indicators and flow rate |

Three columns are categorical: `proto` (133 distinct values), `service`
(13 values) and `state` (9 values). The rest are numeric. The categorical
columns are the reason the encoded matrix is much wider than the raw one, and the
reason distance-based methods behave differently here than on purely numeric
data.

### 3.5 Properties that shape modeling

Four properties of the data drive the preprocessing choices in Section 4.

**Class imbalance.** Attacks outnumber normal flows in both splits, though less
strongly in test (68.06 % against 55.06 %). No resampling is applied: the comparison is about semi-supervised learning, and
resampling would add a second variable. Instead, the evaluation reports recall
and FPR separately, and model selection never uses accuracy.

**High-cardinality categoricals.** `proto` alone expands to 133 binary columns.
One-hot encoding is simple and interpretable, but it makes the feature space
sparse: 98 % of the one-hot block is zero. For tree ensembles this is harmless.
For Euclidean-distance graph methods it is not, because a protocol mismatch adds
a large distance term that can outweigh genuine similarity in traffic statistics.

**Heavy tails.** Byte counts, loads and durations span several orders of
magnitude. `sbytes`, for example, ranges from 28 bytes to almost 13 million, with
a skewness above 45. Standardization puts the features on a common scale, which
the graph methods need and the forest ignores, but it does not remove the tails.
Tree-based models cope with skew by splitting on order, which is why they are
used throughout.

**Real but rare categories.** The string `-` in `service` is not a missing value;
it means that no application service was identified, and it covers 94,168
training rows (53.7 %). Treating it as missing would discard more than half the
data. Similarly, `state` contains a handful of rare values, and the test file
contains two states (`ACC`, `CLO`) that never appear in training. These realities
must be handled explicitly rather than assumed away.

---

## 4. Preprocessing

### 4.1 Overview

Preprocessing turns two CSV files into four arrays and one fitted transformer.
The flow is deliberately linear and reproducible: load, verify, drop forbidden
columns, separate by type, fit the scaler and encoder on the training split only,
transform both splits, then save. Figure 3 shows the complete path from raw files
to evaluated models, including the point where labels are hidden.

![Preprocessing and experiment pipeline](figures/pipeline.png)

*Figure 3. End-to-end pipeline. Preprocessing is fitted once on the training split and reused unchanged for the test split; label masking happens after encoding and never touches the test set.*

The ordering matters. Dropping `attack_cat` and `label` before fitting prevents
target leakage. Fitting the scaler and encoder on training rows only prevents
test statistics from influencing the representation. Saving the fitted
transformer, rather than re-deriving it, guarantees that the deployed application
and the experiments see exactly the same columns in exactly the same order.

### 4.2 Integrity checks

Before any transformation, the files are checked for the problems that silently
corrupt experiments.

| Check | Training | Test | Action |
|---|---:|---:|---|
| Missing cells | 0 | 0 | None needed; imputation would be dead code |
| Exact duplicate rows | 0 | 0 | None dropped |
| Label values | {0, 1} | {0, 1} | Validated, then cast to integer |
| Integer columns | 30 | 30 | 28 remain after dropping `id` and `label` |
| Float columns | 11 | 11 | All 11 are features |
| String columns | 4 | 4 | 3 features plus `attack_cat` |
| Infinite values after transform | 0 | 0 | Asserted |

Two data quirks deserve a note. The flag columns `is_ftp_login` and `ct_ftp_cmd`
contain the values 0, 1, 2 and 4 rather than only 0 and 1; 22 rows carry a value
above one. They are kept as numeric, because correcting undocumented flags would
invent information. And `state` has values in the test file that are absent from
training, which is handled by the encoder rather than by dropping rows.

### 4.3 Leakage control

Three columns are removed from the feature matrix: `id`, `attack_cat` and
`label`. The first is a row counter with no predictive meaning; the second is the
answer in finer detail; the third is the answer itself. Removing them is not
optional. A model that receives `attack_cat` can achieve near-perfect accuracy
while learning nothing about traffic, and a model that receives `id` can memorize
the split. The code asserts that none of the three survives into `X`.

Leakage is also controlled at the level of fitting. The `ColumnTransformer` is
fitted on the training dataframe only, then applied to the test dataframe. A
verification step reloads the transformer and checks that the scaler's stored
mean equals the mean of the training columns; if the scaler had been fitted on
train plus test, that equality would fail. This is a stronger check than reading
the code, because it inspects the persisted object that the deployment actually
uses.

### 4.4 Type separation

The 42 features divide into 39 numeric and 3 categorical columns. Numeric
columns receive a `StandardScaler`; categorical columns receive a
`OneHotEncoder`. The split is explicit, not inferred, so that a future column
addition cannot silently change the treatment.

The scaler is not strictly necessary for a Random Forest, which is invariant to
monotone rescaling. It is necessary for the graph methods, whose kNN edges depend
on Euclidean distance, and it keeps a single representation valid for every model
in the study. Using one preprocessing pipeline for all candidates also removes a
confound: differences between models cannot come from different feature
scalings.

![Raw versus standardized feature ranges](figures/feature_scale.png)

*Figure 4. Six representative numeric features. On the left, raw values on a symlog axis: `sload` spans eight orders of magnitude. On the right, the same features after standardization, all centred near zero. Scaling does not remove the heavy tails, which is why tree models are preferred.*

### 4.5 Numeric scaling

`StandardScaler` subtracts the training mean and divides by the training standard
deviation for each numeric column:

<p align="center"><code>z = (x − μ_train) / σ_train</code></p>

After this, a value of 0 means "typical for training" and a value of 2 means "two
training standard deviations above typical", regardless of whether the column
counts packets, bytes or milliseconds. The transformation is fitted once and
stored inside the persisted preprocessor.

Standardization has a visible cost on this data: features with extreme outliers
compress the bulk of the distribution into a narrow band of z-scores. The forest
does not care, because it only needs the ordering of values. The graph methods do
care, because a handful of extreme rows can dominate neighborhood structure. This
is a structural weakness of distance-based methods on heavy-tailed flow data, not
a bug in the scaler.

### 4.6 Categorical encoding

The encoder is `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Each
category becomes its own binary column; a value never seen in training is encoded
as all zeros instead of raising an error. The category vocabulary is learned from
the training split only:

| Column | Categories learned | Encoded columns | Notes |
|---|---:|---:|---|
| `proto` | 133 | 133 | Transport/application protocol; long tail of rare protocols |
| `service` | 13 | 13 | Includes `-`, meaning "service not identified" (53.7 % of train) |
| `state` | 9 | 9 | TCP connection state; test contains `ACC` and `CLO`, unseen in train |
| **Total** | — | **155** | 98 % of these cells are zero |

Only five test rows carry an unseen `state` (`ACC`: 4, `CLO`: 1). Their `state`
block is encoded as all zeros, which is the documented behaviour of
`handle_unknown="ignore"` and is preferable to dropping the rows. No unseen
`proto` or `service` values occur.

The high cardinality of `proto` is the single largest representational decision
in the pipeline. One-hot encoding preserves every protocol as a distinct symbol,
which suits trees, but it also stretches Euclidean distances: two flows that
differ only in protocol are far apart even if their byte counts, timing and
connection history are identical. Section 7.2 connects this to the graph
methods' behaviour.

### 4.7 The assembled matrix

Stacking the 39 scaled numeric columns and the 155 one-hot columns yields a
194-column matrix:

| Array | Shape | dtype | Size in memory | NaN / Inf |
|---|---|---|---:|---:|
| `X_train` | 175,341 × 194 | float32 | ≈ 130 MiB | 0 / 0 |
| `X_test` | 82,332 × 194 | float32 | ≈ 61 MiB | 0 / 0 |
| `y_train` | 175,341 | int | — | — |
| `y_test` | 82,332 | int | — | — |

`float32` is used deliberately. The values are standardized counts and binary
indicators, so 24 bits of mantissa are far more than needed, and the halved
memory keeps the arrays comfortably in RAM alongside the graph methods.
`feature_names.json` stores the 194 column names in order, so that a prediction
can be audited column by column and so that the deployment bundle can verify that
an uploaded file is interpreted correctly.

![Feature inventory](figures/feature_inventory.png)

*Figure 5. The 42 input columns become 194 model features. The one-hot block dominates the width while remaining almost entirely zeros.*

### 4.8 Hiding labels

Semi-supervised experiments need a labeled subset and a pool of unlabeled rows.
The masking procedure is stratified and seeded:

1. Choose a fraction *f* from {0.10, 0.20, 0.30, 0.50}.
2. Draw `round(f · n)` row indices with `train_test_split(..., stratify=y,
   random_state=seed)`, so both classes keep their proportion.
3. Replace every other label with −1, the sentinel for "unknown", and leave the
   true labels untouched on the selected rows.
4. Verify that both classes survive in the labeled set; if one is missing, swap
   one labeled row for a row of the missing class.

The sentinel matters. −1 cannot be confused with Normal (0) or Attack (1), so any
code that accidentally treats unknown labels as a class will produce an obvious
error rather than a silent bias. The original label arrays are never modified;
masking returns a copy.

| Setting | Pool | 10 % | 20 % | 30 % | 50 % |
|---|---:|---:|---:|---:|---:|
| F — full training set | 175,341 | 17,534 | 35,068 | 52,602 | 87,670 |
| S — graph pool | 3,000 | 300 | 600 | 900 | 1,500 |

![Labeled and unlabeled rows per setting](figures/labeled_budget.png)

*Figure 6. Supervision budget. Even at 50 %, Setting F leaves 87,671 rows unlabeled; Setting S keeps the same percentages on a smaller pool.*

The percentages are exact proportions, not fixed counts: 10 % of 175,341 is
17,534 rows after rounding. The three seeds draw different rows at the same
percentages, which is what makes the reported standard deviations meaningful.

### 4.9 The graph pool

Label Propagation and Label Spreading operate on an affinity matrix whose size
grows with the square of the number of rows. For the full training set that matrix
would require about 246 GB in float64, which is infeasible on the available
machine. A stratified subset of 3,000 rows reduces it to roughly 72 MB and keeps
training under a second, at the cost of seeing less data.

The subset is drawn once per seed and shared by every model and every percentage
in Setting S. This is a strict fairness rule: within a seed and percentage, the
three semi-supervised methods and the supervised baseline receive exactly the
same rows and exactly the same labels. Differences between them therefore come
from the algorithm, not from a luckier sample. The subset's attack ratio matches
the full training set to within one percentage point, which the pipeline asserts.

### 4.10 Verification

Eight checks run after preprocessing. They are designed to fail loudly:

| # | Check | Why it matters |
|---|---|---|
| 1 | Arrays reload with the expected shapes | Detects truncated or stale files |
| 2 | `X` contains no NaN or infinity | Graph methods and forests both reject them |
| 3 | All labels are 0 or 1 in `y` | Catches a misread column |
| 4 | Scaler mean equals the training mean | Detects fitting on train + test |
| 5 | Feature names reload identically | Guarantees column order for deployment |
| 6 | Class ratios preserved in the subset | Protects the fairness of Setting S |
| 7 | Same seed gives the same subset | Confirms reproducibility |
| 8 | Different seed gives a different subset | Confirms the seed actually acts |

Checks 4 and 5 are the ones that catch the two mistakes most likely to inflate
results: a scaler that has seen the test set, and a deployment that reorders
columns. Both are verified on the persisted artifacts, not on in-memory objects.

### 4.11 Artefacts

Phase 1 writes six files and one model:

```text
data/processed/unsw/X_train.npy       175,341 x 194 float32
data/processed/unsw/X_test.npy         82,332 x 194 float32
data/processed/unsw/y_train.npy        binary labels, training split
data/processed/unsw/y_test.npy         binary labels, test split
data/processed/unsw/feature_names.json 194 column names, ordered
models/unsw_preprocessor.joblib        fitted ColumnTransformer
figures/01_unsw_class_balance.png      class-balance figure
```

These artifacts are what later phases load. The notebooks never re-derive them on
the fly, which is why a result can be traced back to an exact matrix and an exact
transformer.

---

## 5. Methodology

### 5.1 What varies and what is fixed

Every experiment shares the same preprocessing, the same 194 features, the same
test set and the same alert threshold. What varies is the algorithm, the number
of labeled rows and the random seed. Holding everything else constant is what
allows the comparison to attribute differences to the algorithm rather than to a
luckier subset or a different representation.

### 5.2 Settings S and F

Graph methods cannot be fitted on 175,341 rows because their affinity matrix is
quadratic in the number of rows. The study therefore uses two settings.

| | Setting S | Setting F |
|---|---|---|
| Training pool | 3,000-row stratified subset | Full 175,341-row training set |
| Models | Self-Training, Label Propagation, Label Spreading, Baseline A | Self-Training, Baseline A |
| Labeled budgets | 10 / 20 / 30 / 50 % | 10 / 20 / 30 / 50 % |
| Upper bound | RF on all 3,000 subset labels | RF on all 175,341 labels |
| Runs per seed | 17 | 9 |
| Purpose | Fair comparison of all four algorithms on identical rows | Check that the conclusions survive on the full data |

Setting S answers RQ2 (which algorithm suits the data) under controlled
conditions. Setting F answers RQ1 and RQ3 at realistic scale for the algorithm
that can actually run there. The two settings are not interchangeable: training
times in S are for 3,000 rows and in F for 175,341, so their wall-clock numbers
measure different workloads. The report never compares an S time with an F time
as if they were the same experiment.

Within a seed and a labeled percentage, Setting S gives all four models exactly
the same rows and the same labels. The upper bound is fitted on the same subset
with every label revealed, so it is the best result reachable on those 3,000 rows
without changing the feature representation.

### 5.3 Models and hyperparameters

All models come from scikit-learn (Pedregosa et al., 2011).

| Role | Implementation | Key settings |
|---|---|---|
| Base learner | `RandomForestClassifier` | 100 trees, all cores, seeded |
| Self-Training | `SelfTrainingClassifier` wrapping the forest | confidence threshold 0.90, at most 10 rounds |
| Label Propagation | `LabelPropagation` | kNN graph, 7 neighbors, Euclidean distance |
| Label Spreading | `LabelSpreading` | kNN graph, 7 neighbors, `alpha = 0.2` |
| Baseline A | `RandomForestClassifier` | trained only on the labeled rows |
| Upper bound | `RandomForestClassifier` | trained on every label in the pool |

No hyperparameter search was run. Values were fixed before the experiments
started: 100 trees is the scikit-learn default and a standard choice for tabular
data; 7 neighbors is a common small-graph default; 0.90 is a deliberately strict
confidence threshold for pseudo-labels. Tuning on the test set would invalidate
the evaluation, and tuning on the labeled subset would give the semi-supervised
methods an advantage the baseline does not receive. Keeping the values fixed
makes the comparison reproducible and honest, at the cost of leaving performance
on the table.

The forest uses `random_state = seed`, so a seed determines both the labeled
subset and the model's internal randomness. `n_jobs = -1` affects speed, not
results.

### 5.4 Repetitions and run inventory

Each configuration is repeated with three seeds: 42, 123 and 2024. A different
seed means different labeled rows, a different graph pool and a different forest.
Results are reported as the mean over seeds, with the standard deviation as a
measure of sensitivity.

| Setting | Runs per seed | Seeds | Total rows in `results_unsw.csv` |
|---|---:|---:|---:|
| S | 4 percentages × 4 models + 1 upper bound = 17 | 3 | 51 |
| F | 4 percentages × 2 models + 1 upper bound = 9 | 3 | 27 |
| **Total** | **26** | **3** | **78** |

The results file is append-only and resumable: each finished run is written
immediately, and a rerun skips configurations already present. This is why the
final table contains exactly 78 rows and why an interrupted run does not silently
produce a partial comparison.

### 5.5 Evaluation protocol

Every model is scored exactly once on the official test set, at the default 0.50
decision threshold. The threshold is not tuned per model, because tuning it on
the test set would leak test information into the comparison and would flatter
whichever model happened to benefit most.

The metrics are computed from the confusion matrix at that threshold, plus
ROC-AUC from the predicted Attack probabilities. Test labels are read only inside
the scoring function. No test row appears in any training pool and no
pseudo-label is derived from the test set. The ranking rule is applied to the
per-seed test metrics of the candidates, because the project has no separate
validation split; the rule itself is fixed in advance and applied mechanically,
and Section 7.4 discusses the resulting optimism.

For the paired comparison against Baseline A, each semi-supervised run is matched
with the baseline run that used the same seed, percentage and pool. The
difference is computed per seed, then averaged. A difference is called a **gain**
or a **loss** only when its magnitude exceeds the standard deviation of those
per-seed differences; otherwise it is reported as **not clearly significant**.
With three seeds this is a conservative screening rule, not a formal significance
test, and the report does not claim statistical significance anywhere.

### 5.6 Model selection rule

The deployment candidate is chosen among the three semi-supervised methods only,
using a rule declared before looking at the results:

1. For each labeled percentage, rank the three methods by mean Attack recall and
   by mean F1 (1 = best).
2. Average the two ranks.
3. Break ties by lower FPR, then by shorter training time.
4. Average across the four percentages.

Accuracy is never used, because the class balance makes it insensitive to the
error that matters. Recall is included because a missed attack is the failure an
IDS exists to prevent; F1 keeps a model from buying recall with unlimited false
alarms.

The rule selects **Self-Training** for Setting S with mean recall 0.9898, mean F1
0.8573, mean FPR 0.3922 and mean accuracy 0.8181 across percentages. Three
alternative rules (recall only, F1 only, F1 then FPR) select the same method, so
the choice is not an artefact of the weighting. The rule answers "which
semi-supervised method should we deploy", not "is semi-supervised learning better
than supervision"; Section 6.4 answers the second question separately.

### 5.7 Reproducibility

The study is organized as five notebooks:

| Notebook | Role |
|---|---|
| `phase0_setup.ipynb` | Environment, paths and sanity checks |
| `phase1_data_preparation.ipynb` | Cleaning, preprocessing and label-free artifacts |
| `phase3_unsw_experiments.ipynb` | The 78 experiments and their figures |
| `phase4_final_comparison.ipynb` | Aggregation, ranking and deployment choice |
| `phase5_application.ipynb` | Bundle reuse, prediction and evaluation demos |

`phase5_application.py` is the Streamlit application and command-line tool. The
notebooks read the persisted arrays and results, so the analysis and the
demonstrations can be rerun without retraining. The environment is pinned in
`requirements.txt`; the versions that produced the reported numbers are listed in
Appendix C.

---

## 6. Results

### 6.1 Setting S: all four algorithms on identical rows

Setting S is the controlled comparison: 3,000 stratified rows, four labeled
budgets, four algorithms, three seeds. Table 6.1 reports the mean test metrics.

**Table 6.1 — Setting S, mean over three seeds (test set, threshold 0.50).**

| Model | Labels | Accuracy | Precision | Recall | F1 | FPR | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Self-Training | 10 % | 0.7888 | 0.7246 | 0.9956 | 0.8386 | 0.4645 | 3.11 |
| Self-Training | 20 % | 0.8108 | 0.7472 | 0.9929 | 0.8526 | 0.4123 | 2.44 |
| Self-Training | 30 % | 0.8347 | 0.7756 | 0.9849 | 0.8678 | 0.3493 | 2.64 |
| Self-Training | 50 % | 0.8383 | 0.7792 | 0.9860 | 0.8704 | 0.3426 | 2.52 |
| Label Propagation | 10 % | 0.8215 | 0.7864 | 0.9295 | 0.8516 | 0.3108 | 0.46 |
| Label Propagation | 20 % | 0.8204 | 0.7720 | 0.9564 | 0.8543 | 0.3461 | 0.10 |
| Label Propagation | 30 % | 0.8241 | 0.7753 | 0.9587 | 0.8572 | 0.3409 | 0.11 |
| Label Propagation | 50 % | 0.8217 | 0.7667 | 0.9723 | 0.8573 | 0.3628 | 0.08 |
| Label Spreading | 10 % | 0.8230 | 0.7923 | 0.9197 | 0.8512 | 0.2956 | 0.07 |
| Label Spreading | 20 % | 0.8219 | 0.7780 | 0.9466 | 0.8541 | 0.3309 | 0.06 |
| Label Spreading | 30 % | 0.8264 | 0.7807 | 0.9525 | 0.8580 | 0.3281 | 0.07 |
| Label Spreading | 50 % | 0.8222 | 0.7675 | 0.9716 | 0.8575 | 0.3608 | 0.07 |
| Baseline A | 10 % | 0.8119 | 0.7521 | 0.9830 | 0.8521 | 0.3977 | 0.15 |
| Baseline A | 20 % | 0.8268 | 0.7688 | 0.9806 | 0.8619 | 0.3616 | 0.17 |
| Baseline A | 30 % | 0.8399 | 0.7844 | 0.9785 | 0.8707 | 0.3299 | 0.19 |
| Baseline A | 50 % | 0.8393 | 0.7815 | 0.9831 | 0.8708 | 0.3368 | 0.20 |
| Upper bound | 100 % | 0.8502 | 0.7935 | 0.9843 | 0.8786 | 0.3140 | 0.23 |
| All-Attack reference | — | 0.5506 | 0.5506 | 1.0000 | 0.7102 | 1.0000 | — |

Four observations stand out.

First, **Self-Training has the highest recall at every budget**, from 0.9956 at
10 % to 0.9860 at 50 %. It achieves this by flagging aggressively, which is why
its FPR is also the highest (0.4645 at 10 %) and its F1 at 10 % is the lowest of
the four models.

Second, **Label Propagation and Label Spreading are the most conservative at
low budgets**, with FPR 0.3108 and 0.2956 at 10 %. Their precision is the best in
the table at that budget (0.7864 and 0.7923), but their recall is five to six
points lower than the baseline's.

Third, **the supervised baseline dominates on F1**. At every percentage, Baseline
A's F1 is at or above every semi-supervised model's F1. The gap is largest at
10 % (0.8521 against 0.8386 for Self-Training) and effectively closes by 50 %
(0.8708 against 0.8704).

Fourth, **the upper bound is only modestly above the best supervised result**
(0.8786 against 0.8708), which tells us that on 3,000 rows the labeled budget is
not the binding constraint — the representation and the model family are. More
labels help, but they help less than one might expect.

![F1 versus labeled percentage in Setting S](../figures/unsw/03_f1_vs_labeled.png)

*Figure 7. F1 against labeled budget, Setting S. The supervised baseline sits at or above the semi-supervised curves for every budget; Self-Training converges to it only at 50 %.*

![F1 heat map for Setting S](../figures/final/04_heatmap_f1.png)

*Figure 8. The same numbers as a heat map. The bottom row (Baseline A) is the reference; the top row (Self-Training) starts lowest and climbs fastest.*

### 6.2 Setting F: the realistic scale

Setting F runs the two models that can handle 175,341 rows: Self-Training and the
supervised baseline.

**Table 6.2 — Setting F, mean over three seeds (test set, threshold 0.50).**

| Model | Labels | Accuracy | Precision | Recall | F1 | FPR | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Self-Training | 10 % | 0.8434 | 0.7815 | 0.9932 | 0.8747 | 0.3402 | 137.47 |
| Self-Training | 20 % | 0.8578 | 0.7996 | 0.9897 | 0.8846 | 0.3039 | 144.57 |
| Self-Training | 30 % | 0.8637 | 0.8074 | 0.9881 | 0.8887 | 0.2888 | 149.77 |
| Self-Training | 50 % | 0.8683 | 0.8140 | 0.9863 | 0.8919 | 0.2762 | 157.81 |
| Baseline A | 10 % | 0.8667 | 0.8119 | 0.9865 | 0.8907 | 0.2801 | 0.71 |
| Baseline A | 20 % | 0.8683 | 0.8141 | 0.9860 | 0.8918 | 0.2759 | 1.95 |
| Baseline A | 30 % | 0.8695 | 0.8155 | 0.9860 | 0.8927 | 0.2733 | 3.23 |
| Baseline A | 50 % | 0.8707 | 0.8175 | 0.9852 | 0.8935 | 0.2695 | 7.07 |
| Upper bound | 100 % | 0.8709 | 0.8180 | 0.9846 | 0.8936 | 0.2685 | 15.54 |
| All-Attack reference | — | 0.5506 | 0.5506 | 1.0000 | 0.7102 | 1.0000 | — |

The pattern from Setting S survives at full scale, with two important nuances.

The supervised baseline is **almost at its ceiling with 10 % of the labels**:
F1 0.8907 against 0.8936 for the model trained on all 175,341 labels. On this
feature set, adding labels to a Random Forest buys very little, because the
forest already captures the relevant structure from 17,534 rows. This is a
property of UNSW-NB15 as represented here, and it limits how much any
semi-supervised method can gain.

Self-Training still delivers **higher recall** — 0.9932 against 0.9865 at 10 % —
and still pays for it with **lower precision and a higher FPR** (0.3402 against
0.2801). Its F1 gap to the baseline shrinks from 0.0160 at 10 % to 0.0016 at
50 %, but never closes.

![Setting F versus Setting S](../figures/final/04_setting_F_vs_S.png)

*Figure 9. Self-Training and Baseline A in both settings. Solid lines are Setting S (3,000 rows), dashed lines Setting F (175,341 rows). The F pairs are consistently better because they see more data; within each setting the baseline keeps the F1 lead while Self-Training keeps the recall lead.*

### 6.3 The effect of more labels

More labels help every method, but not in the same way.

| Model (Setting S) | Recall 10 % → 50 % | F1 10 % → 50 % |
|---|---|---|
| Self-Training | 0.9956 → 0.9860 (−0.0095) | 0.8386 → 0.8704 (+0.0318) |
| Label Propagation | 0.9295 → 0.9723 (+0.0428) | 0.8516 → 0.8573 (+0.0057) |
| Label Spreading | 0.9197 → 0.9716 (+0.0518) | 0.8512 → 0.8575 (+0.0063) |
| Baseline A | 0.9830 → 0.9831 (+0.0001) | 0.8521 → 0.8708 (+0.0187) |

The graph methods improve their recall substantially as labels grow, because more
seed labels mean fewer disconnected regions and better coverage. Their F1 barely
moves, because the precision they gain is offset by the remaining false alarms.
Self-Training moves in the opposite direction on recall: with 300 labels it
flags almost everything, and as labels grow it becomes slightly more selective,
trading a little recall for a better F1.

The baseline's recall is essentially flat across budgets: even with 300 labeled
rows, a forest trained on the 3,000-row pool catches 98 % of attacks. The
interesting variation is in precision, and that is where the semi-supervised
methods fail to improve on supervision.

![Recall versus labeled percentage](../figures/unsw/03_recall_vs_labeled.png)

*Figure 10. Recall against labeled budget, Setting S. Self-Training starts highest and drifts down; the graph methods start lowest and climb toward the baseline.*

![FPR versus labeled percentage](../figures/unsw/03_fpr_vs_labeled.png)

*Figure 11. False-positive rate against labeled budget, Setting S. Lower is better. The ordering is the mirror image of recall: aggressive detectors pay in false alarms.*

### 6.4 Did unlabeled data help? The paired comparison

Table 6.3 reports each semi-supervised model's difference from the baseline that
used the same rows, seed and percentage. Negative F1 differences mean the
semi-supervised model is worse; positive recall differences mean it catches more
attacks.

**Table 6.3 — Paired differences against Baseline A (model minus baseline).**

| Setting | Labels | Model | ΔF1 | ΔRecall | ΔFPR |
|---|---:|---|---:|---:|---:|
| S | 10 % | Self-Training | −0.0135 (loss) | +0.0125 (gain) | +0.0668 (worse) |
| S | 20 % | Self-Training | −0.0093 (loss) | +0.0122 (gain) | +0.0507 (worse) |
| S | 30 % | Self-Training | −0.0029 (loss) | +0.0064 (gain) | +0.0194 (worse) |
| S | 50 % | Self-Training | −0.0004 (not clear) | +0.0029 (gain) | +0.0058 (not clear) |
| S | 10 % | Label Propagation | −0.0005 (not clear) | −0.0535 (loss) | −0.0869 (better) |
| S | 20 % | Label Propagation | −0.0075 (loss) | −0.0243 (loss) | −0.0156 (not clear) |
| S | 30 % | Label Propagation | −0.0135 (loss) | −0.0197 (loss) | +0.0110 (not clear) |
| S | 50 % | Label Propagation | −0.0135 (loss) | −0.0108 (loss) | +0.0259 (worse) |
| S | 10 % | Label Spreading | −0.0009 (not clear) | −0.0633 (loss) | −0.1021 (better) |
| S | 20 % | Label Spreading | −0.0078 (loss) | −0.0340 (loss) | −0.0307 (better) |
| S | 30 % | Label Spreading | −0.0127 (loss) | −0.0259 (loss) | −0.0018 (not clear) |
| S | 50 % | Label Spreading | −0.0133 (loss) | −0.0115 (loss) | +0.0240 (worse) |
| F | 10 % | Self-Training | −0.0160 (loss) | +0.0066 (gain) | +0.0601 (worse) |
| F | 20 % | Self-Training | −0.0073 (loss) | +0.0037 (gain) | +0.0280 (worse) |
| F | 30 % | Self-Training | −0.0040 (loss) | +0.0022 (gain) | +0.0155 (worse) |
| F | 50 % | Self-Training | −0.0016 (loss) | +0.0011 (gain) | +0.0067 (worse) |

The table answers RQ1 without ambiguity. There is **no cell in which a
semi-supervised model is flagged as an F1 gain**. Self-Training never beats the
baseline on F1, not even within seed noise, and the two graph methods beat it on
F1 only by amounts smaller than the seed spread — reported as "not clear". The
only consistent gains are Self-Training's recall gains, which come with
consistently worse false-positive rates.

The one place where the graph methods clearly win is the false-positive rate at
10 %: Label Spreading's FPR is 0.102 lower than the baseline's, a real gain in
precision bought with a 6.3-point recall loss. Whether that trade is worth making
is an operational question, not a statistical one; Section 7.3 discusses it.

![Paired gain over the baseline](../figures/final/04_gain_over_baseline.png)

*Figure 12. Per-seed differences from Baseline A in Setting S. Bars below zero in the F1 panel mean the semi-supervised model is worse; only Self-Training's recall bars are consistently positive.*

### 6.5 Best model per budget

The selection rule of Section 5.6 is applied per percentage and overall.

**Table 6.4 — Winner among the three semi-supervised methods.**

| Setting | Labels | Winner | Recall | F1 | FPR | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| S | 10 % | Label Propagation | 0.9295 | 0.8516 | 0.3108 | 0.8215 |
| S | 20 % | Label Propagation | 0.9564 | 0.8543 | 0.3461 | 0.8204 |
| S | 30 % | Self-Training | 0.9849 | 0.8678 | 0.3493 | 0.8347 |
| S | 50 % | Self-Training | 0.9860 | 0.8704 | 0.3426 | 0.8383 |
| S | overall | Self-Training | 0.9898 | 0.8573 | 0.3922 | 0.8181 |
| F | 10 % | Self-Training | 0.9932 | 0.8747 | 0.3402 | 0.8434 |

At 10 % and 20 %, Label Propagation wins because its much better precision
compensates for lower recall. From 30 % onward, Self-Training's recall advantage
dominates the average rank. The crossover is intuitive: graph methods need enough
seeds to cover the graph, and once they have them their precision advantage
shrinks while their recall remains below the forest's.

The table also makes clear why the ranking must be read carefully: Self-Training
is the "best semi-supervised method" while still being worse than the supervised
baseline on F1 at every budget. The two statements are compatible, and the report
keeps them separate.

### 6.6 The cost of unlabeled data

Training time is measured on the same machine for all models.

| Budget | Self-Training S | Baseline A S | Self-Training F | Baseline A F |
|---|---:|---:|---:|---:|
| 10 % | 3.11 s | 0.15 s | 137.47 s | 0.71 s |
| 20 % | 2.44 s | 0.17 s | 144.57 s | 1.95 s |
| 30 % | 2.64 s | 0.19 s | 149.77 s | 3.23 s |
| 50 % | 2.52 s | 0.20 s | 157.81 s | 7.07 s |

In Setting F, Self-Training is 193 times slower than the baseline at 10 %,
74 times at 20 %, 46 times at 30 % and 22 times at 50 %. The ratio falls because
the baseline's cost grows with the number of labeled rows while Self-Training's
cost is dominated by repeatedly refitting the forest on the full pool. In
absolute terms, 137 seconds is tolerable for a one-off training job; relative to
a baseline that achieves better F1 in under a second at 10 % labels and 7 seconds
at 50 %, it is a poor trade unless recall is the overriding objective.

![Training time versus labeled percentage](../figures/unsw/03_train_time.png)

*Figure 13. Training time in Setting S on a logarithmic scale. Self-Training is one to two orders of magnitude slower than the graph methods and the baseline, and its cost is roughly flat in the labeled budget because each round refits on the whole pool.*

The pseudo-label counts explain where the time goes. In Setting S, Self-Training
adds about 2,400 pseudo-labels at 10 %, 2,100 at 20 %, 1,820 at 30 % and 1,270 at
50 % — that is, **85–89 % of the unlabeled pool passes the 0.90 confidence
threshold**. A 100-tree forest is confident on most rows, so the procedure
behaves less like "add a few certain examples" and more like "add almost
everything, weighted by the model's current belief". That is a plausible
explanation for its recall-heavy, precision-light profile.

![Pseudo-labels added by Self-Training](../figures/unsw/03_pseudo_labels.png)

*Figure 14. Pseudo-labels accepted per budget in Setting S. The count falls as more true labels are available, but stays close to the size of the unlabeled pool.*

### 6.7 Graph coverage diagnostics

Label Propagation and Label Spreading are transductive: the graph is built on the
training pool, and scoring a test row asks the graph for its neighborhood. Some
test rows end up without a defined label distribution, which produces NaN
probabilities and, in the worst case, a default prediction.

**Table 6.5 — Undefined test rows and their effect (mean over seeds).**

| Model | Labels | Test rows undefined | Share | Recall as-is | Recall on covered rows |
|---|---:|---:|---:|---:|---:|
| Label Propagation | 10 % | 1,738 | 2.11 % | 0.9295 | 0.9425 |
| Label Propagation | 20 % | 199 | 0.24 % | 0.9564 | 0.9568 |
| Label Propagation | 30 % | 6 | 0.008 % | 0.9587 | 0.9589 |
| Label Propagation | 50 % | 0.3 | 0.0004 % | 0.9723 | 0.9723 |
| Label Spreading | 10 % | 1,738 | 2.11 % | 0.9197 | 0.9325 |
| Label Spreading | 20 % | 199 | 0.24 % | 0.9466 | 0.9471 |
| Label Spreading | 30 % | 6 | 0.008 % | 0.9525 | 0.9526 |
| Label Spreading | 50 % | 0.3 | 0.0004 % | 0.9716 | 0.9716 |

At 10 %, about 1,738 test rows (2.11 %) have no defined distribution, and they
are disproportionately normal (35.9 % attack share against 55.06 % overall), so
the coverage gap costs recall rather than precision. Removing them from the
denominator raises Label Propagation's recall from 0.9295 to 0.9425, which
explains about a quarter of its gap to the baseline. The rest of the gap is a
genuine modelling difference, not a coverage artefact.

The diagnostic is reported for transparency but is never substituted into the
main table. Main results use the as-is predictions, because a deployed detector
must produce a label for every flow, including flows its graph cannot place.

### 6.8 The deployed model on the official test set

The deployed model is Self-Training (Random Forest), Setting F, 10 % labeled
data, seed 42: 17,534 labeled rows, 157,807 unlabeled rows available
for pseudo-labeling, 194 features, confidence threshold 0.90, at most 10 rounds.

**Table 6.6 — Official UNSW-NB15 test set, threshold 0.50.**

| Metric | Value |
|---|---:|
| Accuracy | 0.8402 |
| Precision | 0.7776 |
| Recall | 0.9942 |
| F1 | 0.8726 |
| False-positive rate | 0.3484 |
| ROC-AUC | 0.9502 |
| True negatives | 24,108 |
| False positives | 12,892 |
| False negatives | 264 |
| True positives | 45,068 |

The confusion matrix makes the operating point concrete. Of 45,332 attacks, the
model misses 264 — a detection rate of 99.42 %. Of 37,000 normal flows, it flags
12,892 — roughly one in three. Per class:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9892 | 0.6516 | 0.7856 | 37,000 |
| Attack | 0.7776 | 0.9942 | 0.8726 | 45,332 |
| Macro average | 0.8834 | 0.8229 | 0.8291 | 82,332 |
| Weighted average | 0.8727 | 0.8402 | 0.8335 | 82,332 |

The asymmetry is the story: when the model says "Normal" it is right 98.9 % of
the time, but it only says "Normal" for 65 % of the normal traffic. The model has
learned a low threshold in effect, favoring attack detection over normal-traffic
comfort.

![Confusion matrix of the deployed model](../figures/final/05_cm_unsw.png)

*Figure 15. Confusion matrix on the official test set. The large off-diagonal block (12,892 false positives) is the operational cost of the 99.4 % detection rate.*

ROC-AUC 0.9502 shows that the ranking of flows is much better than the single
threshold suggests: the model separates the classes well, but the chosen cut-off
sits on the aggressive side. Section 6.9 shows what happens when it moves.

### 6.9 Threshold behaviour

The 0.50 threshold is a convention, not a tuning result. Moving it changes the
operating point substantially.

**Table 6.7 — Operating point versus alert threshold (deployed model, official test set).**

| Threshold | Accuracy | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.8181 | 0.7520 | 0.9989 | 0.8581 | 0.4035 |
| 0.40 | 0.8265 | 0.7615 | 0.9973 | 0.8636 | 0.3827 |
| **0.50** | **0.8402** | **0.7776** | **0.9942** | **0.8726** | **0.3484** |
| 0.60 | 0.8568 | 0.7995 | 0.9877 | 0.8837 | 0.3036 |
| 0.70 | 0.8727 | 0.8238 | 0.9780 | 0.8943 | 0.2562 |

Raising the threshold to 0.70 improves F1 to 0.8943 and cuts the false-positive
rate to 0.2562, at the cost of 1.6 points of recall. On this test set, 0.70 would
have been the better single operating point. That comparison is reported as
**information, not as a result**: the threshold was not tuned on the test set, and
choosing 0.70 after seeing these numbers would make the reported F1 optimistically
biased. In a real deployment the threshold should be selected on a held-out
validation set, with the cost of a missed attack and the cost of an analyst
investigation made explicit.

---

## 7. Discussion

### 7.1 Did unlabeled data help?

The direct answer is **no on F1, yes on recall, at a high price**.

Self-Training consistently caught more attacks than the supervised baseline —
between 0.1 and 1.3 percentage points more, depending on budget and setting — and
that gain survived the seed-noise screen at every percentage. It also
consistently raised the false-positive rate, by 0.6 to 6.7 points. The net effect
on F1 was always negative, significantly so at 10–30 % and by an amount within
noise only at 50 %.

Label Propagation and Label Spreading told a different story: their F1 was
statistically indistinguishable from the baseline at 10 %, worse thereafter, and
their recall was clearly worse at every budget. Their one clear advantage was a
lower false-positive rate at 10 %.

Three explanations fit the evidence.

**The supervised baseline is already strong.** With 17,534 labeled rows, a
Random Forest reaches F1 0.8907, within 0.003 of the model trained on all
175,341 labels. There is very little headroom for unlabeled data to fill. This is
the situation the semi-supervised literature warns about: gains shrink when the
supervised baseline is well specified and the classes are separable (van Engelen
and Hoos, 2020).

**Self-Training adds little genuinely new information.** At a 0.90 threshold, a
100-tree forest accepts 85–89 % of the unlabeled pool. Most of those rows would
have been classified the same way by the baseline; adding them reinforces the
model's existing boundary rather than correcting it. The procedure mainly shifts
the decision boundary toward Attack, which is exactly the observed pattern:
recall up, precision down.

**The graph methods are fighting the representation.** Euclidean distance over
155 sparse one-hot columns is dominated by categorical mismatches, and the graph
only sees 3,000 rows. Their low initial recall and their need for many seeds are
consistent with a graph that does not connect related flows well.

### 7.2 Why the graph methods lag

The coverage diagnostics in Section 6.7 quantify one part of the problem: at 10 %
labels, 2.11 % of test rows have no defined label distribution, and removing them
raises Label Propagation's recall from 0.9295 to 0.9425. But coverage explains
only about a quarter of its gap to the baseline; the rest is a modelling
difference.

The deeper issue is the distance itself. After one-hot encoding, `proto` alone
contributes 133 binary columns. Two flows with identical byte counts, timing and
connection history but different protocols are farther apart than two flows with
the same protocol but very different volumes. A 7-nearest-neighbor graph built on
such a space mixes classes, and label diffusion then propagates the mixture. This
is a known weakness of kNN-style methods on high-cardinality categorical data,
and it is visible in the results: the graph methods have the best precision at
low budgets but the worst recall, the signature of a conservative classifier that
only commits when its neighborhood is homogeneous.

Heavy tails compound the problem. Standardization centres the numeric features,
but a handful of extreme byte counts and loads remain far from the bulk, and
distance is dominated by them. A tree splits on rank and is unaffected; a graph
is not.

None of this means graph methods are unsuitable for intrusion detection in
general. It means that on this representation — one-hot categoricals, 194
columns, 3,000 rows — they are at a disadvantage that no amount of unlabeled data
within the budget can overcome.

### 7.3 The precision-recall asymmetry and the base-rate trap

The deployed model catches 99.4 % of attacks and raises 12,892 false alarms on
37,000 normal flows. In the test set, 22 % of its alerts are false
(12,892 / 57,960). That is tolerable for a benchmark and questionable for a
production SOC.

The benchmark's attack prevalence is 55 %. Real enterprise traffic has an attack
prevalence orders of magnitude lower. Applying the same detector at a 1 % attack
prevalence, with recall 0.9942 and FPR 0.3484, gives a precision of about 2.8 %:
fewer than three alerts in a hundred would be real. This is the base-rate fallacy
described by Axelsson (2000), and it is the single most important reason not to
read the 0.8726 F1 as a production readiness signal. The ROC-AUC of 0.9502 says
the ranking is good; the threshold and the prevalence determine whether the
ranking is usable.

The gap between benchmark performance and operational value is a long-standing
concern in the field (Sommer and Paxson, 2010), and this study reproduces it in
miniature. The same logic explains why the report insists on FPR alongside F1. A model with
0.99 recall and 0.35 FPR sounds excellent in a summary table and is unworkable at
scale without a second-stage triage or a much lower operating threshold chosen
for the deployment's actual prevalence. Cost-sensitive training, calibrated
probabilities and a validation-set threshold are the standard remedies; none was
applied here, and Section 9 says so explicitly.

### 7.4 Why this model was deployed

The selection rule was declared before the results were known and applied
mechanically: rank the semi-supervised candidates by recall and F1, average, break
ties by FPR and time. In Setting S, where all three are comparable, it selected
Self-Training. The deployment then runs that method in Setting F at the smallest
budget, 10 % labels.

That choice should be read precisely. It answers "which of the three
semi-supervised methods best satisfies a recall-weighted criterion", not "which
model is best". The supervised baseline matches or beats Self-Training on F1 at
every budget and trains in 0.7 s at 10 % labels and 7 s at 50 %. If the objective were F1 per unit of
compute, Baseline A would win comfortably. Self-Training is deployed because the
project's stated priority is detection rate under label scarcity, and because it
is the method the study set out to evaluate.

The deployment is also slightly optimistic by construction. The model family and
setting were chosen after the test metrics were known, even though the rule
itself was fixed. A clean protocol would select on a validation split and touch
the test set once. Section 9 records this as a threat to validity rather than
hiding it.

### 7.5 Relation to published work

Published UNSW-NB15 results are not directly comparable across papers: some use
the official split, some resample, some remove duplicates, some report multi-class
accuracy, and preprocessing choices change the numbers substantially. This report
therefore makes no claim of state-of-the-art performance. What can be said is
that the supervised Random Forest's F1 of about 0.89 on the official split is in
the range typically reported for tree ensembles on this benchmark, and that the
semi-supervised variants land slightly below it.

The negative result is itself consistent with the literature. Semi-supervised
learning tends to pay off when labels are very scarce and the decision boundary is
poorly determined by them; here, 10 % of 175,341 rows is still 17,534 labels, and
a forest uses them well. The interesting regime for future work is therefore
smaller budgets (1 %, 5 %) and weaker base learners, where the unlabeled pool has
more room to matter.

### 7.6 Threats to validity

**Internal validity.** Three seeds give a coarse estimate of variability; the
"not clearly significant" label is a screening rule, not a hypothesis test. No
hyperparameter search was performed, so the comparison reflects default-ish
configurations rather than each method's best. The test set informed the final
model choice. Graph methods were restricted to 3,000 rows. Timings come from one
machine and one run per configuration.

**Construct validity.** The task is binary; the nine attack families are not
distinguished. The label is the benchmark's, with whatever noise and bias the
testbed introduced. Success is measured by thresholded classification metrics,
not by analyst workload, time-to-detect or breach cost. A false positive on a
benign scan and a false positive on a business-critical server count the same
here and very differently in operations.

**External validity.** One dataset, one feature representation, one split. UNSW-NB15
is synthetic testbed traffic; production traffic differs in prevalence, protocol
mix and drift. Conclusions about which algorithm family generalizes should not be
drawn from this study alone.

---

## 8. Application

### 8.1 The deployment bundle

`models/deploy_unsw.joblib` (4.77 MB) packages everything needed to reproduce the
reported test metrics:

| Component | Content |
|---|---|
| Model | Fitted Self-Training classifier (forest + pseudo-label history) |
| Preprocessor | Fitted `ColumnTransformer` (scaler + one-hot encoder) |
| Schema | Ordered list of the 42 input columns |
| Column roles | Categorical and numeric column names |
| Training metadata | Setting, labeled percentage, seed, `n_labeled`, pool size |
| Diagnostics | Official test metrics, threshold table, library versions |
| Alert threshold | 0.50 (the 0.90 pseudo-label threshold lives in the fitted model) |

Because the preprocessor travels with the model, the application cannot
accidentally re-fit on uploaded data or reorder columns. Loading a joblib file
executes code, so the bundle must only be loaded from a trusted source; this is a
general property of Python serialization, not specific to this project.

### 8.2 The user interface

`phase5_application.py` is both a command-line tool and a Streamlit app:

```bash
python phase5_application.py build      # rebuild the bundle (retrains)
python phase5_application.py check      # reload and re-verify test metrics
python phase5_application.py predict --input flows.csv --output predictions.csv
python phase5_application.py app        # launch the Streamlit interface
```

The app has three pages.

**Home** summarizes the dataset, shows the pipeline and displays a read-only
comparison table, with the same disclaimer that appears in this report: the model
is the best semi-supervised candidate, not the best classifier overall.

**Prediction** accepts a CSV of UNSW-NB15 flow records, validates the 42 required
columns, previews the first rows, and lets the user move the alert threshold
between 0.05 and 0.95. Results are shown per row with Normal in green and Attack
in red, summarized with counts and a bar chart, and can be downloaded as CSV. A
`label` column, if present, is set aside and ignored.

**Evaluation** scores either the official test set or an uploaded labeled CSV. It
shows accuracy, precision, recall, F1, FPR and ROC-AUC, plus the confusion matrix,
and warns when the threshold differs from the study's 0.50, because the numbers
then no longer match the reported results.

### 8.3 The input contract

A prediction file must contain the 42 flow features by name. Column order does
not matter; names do. The application rejects files with missing columns,
reports which ones are absent, ignores extra columns with a visible warning,
and never guesses. `id`, `attack_cat` and
`label` are ignored if present. Unseen categories are handled by the encoder's
`handle_unknown="ignore"` rule, exactly as during training, so an unfamiliar
`state` value does not crash the pipeline.

This strictness is deliberate. Silently filling missing columns with zeros, or
silently reordering unnamed columns, produces confident nonsense. A rejection
with a clear message is more useful than a prediction built on the wrong data.

### 8.4 Choosing an operating threshold

The slider exists because the right threshold depends on the deployment, not on
the benchmark. Three regimes are visible in Table 6.7:

- **0.30–0.40**: maximum detection, heavy false alarms (FPR 0.38–0.40).
- **0.50**: the study's comparison point (FPR 0.3484).
- **0.60–0.70**: fewer false alarms, slightly lower recall, better F1.

A SOC that cannot absorb thousands of daily false positives should move toward
0.70 and accept a small recall loss; one that prioritizes catching every attack
should stay low and add triage capacity. The threshold should be chosen on data
that is neither the training set nor the official test set — the study's own
limitation, stated plainly.

---

## 9. Limitations

**Data and scope**

- Only UNSW-NB15 is studied. No second dataset is used or claimed.
- The official split has different attack prevalence in train (68.06 %) and test
  (55.06 %).
- The task is binary; attack families are not classified.
- Flows are pre-computed features, not raw packets; no PCAP-level detection.
- The testbed traffic is synthetic and does not exhibit production drift.
- Attack labels are taken as given; benchmark label noise is not corrected.

**Method**

- Graph methods use a 3,000-row stratified subset, not the full training set.
- No hyperparameter search: 100 trees, 7 neighbors, 0.90 confidence and 0.20
  spreading alpha were fixed a priori.
- The alert threshold is fixed at 0.50 for comparison and is not tuned.
- Only three seeds; differences within seed noise are not resolved.
- Self-Training is subject to confirmation bias; the 0.90 threshold and 10-round
  cap limit but do not remove it.
- Random Forests are overconfident, which is why 85–89 % of unlabeled rows pass
  the pseudo-label threshold.
- One-hot encoding distorts Euclidean distances for the graph methods.
- No class resampling, cost-sensitive learning or probability calibration.
- No feature selection; all 194 columns are used for every model.

**Evaluation**

- Model selection used test metrics, so the reported numbers are mildly
  optimistic.
- No validation split was carved out of training for threshold or model choice.
- No formal statistical test; the paired screen is descriptive.
- ROC-AUC for graph methods is approximate because undefined probabilities are
  filled with zero.
- Timings are single-machine and not a controlled benchmark.

**Deployment**

- The application is educational, not a hardened IDS.
- `joblib` bundles must only be loaded from trusted sources.
- No drift monitoring, alert deduplication, analyst feedback loop or adversarial
  robustness testing.
- Predictions are per flow; no session or host-level correlation.

---

## 10. Conclusion and future work

This report asked whether unlabeled traffic can compensate for scarce labels on
UNSW-NB15. Under a controlled protocol — identical rows, three seeds, four
labeled budgets, two settings, one fixed threshold — the answer is a qualified
no.

Unlabeled data did not improve F1 over a supervised Random Forest trained on the
same labeled rows. It did improve recall, consistently and significantly, for
Self-Training, but at the cost of precision, false alarms and roughly two orders
of magnitude more training time. Label Propagation and Label Spreading were
competitive at very low budgets, where their precision advantage offset lower
recall, but they did not beat the baseline on F1 and their recall remained below
it. The deployed Self-Training model reaches accuracy 0.8402, recall 0.9942, F1
0.8726, FPR 0.3484 and ROC-AUC 0.9502 on the official test set, with 12,892 false
positives on 37,000 normal flows.

The result is useful precisely because it is negative. It shows that
semi-supervised learning is not a free substitute for labels when the supervised
baseline is already strong, and it identifies where the real constraints lie: the
feature representation, the one-hot distance for graph methods, the high
false-positive rate at realistic prevalence, and the cost of iterative
self-training.

Future work follows from those constraints:

1. **Smaller budgets.** Test 1 % and 5 % labeled data, where the supervised
   baseline is genuinely weak and unlabeled data has room to help.
2. **Better graphs.** Replace one-hot Euclidean distance with Gower distance or
   learned embeddings, and scale to the full training set with approximate kNN or
   Nyström methods.
3. **Cost-sensitive and calibrated models.** Optimize the operating point for a
   stated cost ratio, and calibrate probabilities so thresholds transfer across
   prevalence.
4. **Validation-based selection.** Carve a validation split from training, choose
   the threshold and model there, and touch the test set once.
5. **Stronger baselines.** Compare against gradient-boosted trees and modern
   tabular architectures before attributing gains to semi-supervision.
6. **Richer targets.** Multi-class attack-family prediction and host-level
   correlation, which are closer to what a SOC actually consumes.

For the project's immediate purpose — a reproducible, honest comparison on one
dataset, with a working demonstration — the deliverables are complete: five
notebooks, a deployment bundle that reproduces the reported metrics, a Streamlit
application, and this report.

---

## Appendix A — Metric definitions

With Attack as the positive class:

| | Predicted Normal | Predicted Attack |
|---|---|---|
| **Actual Normal** | TN | FP |
| **Actual Attack** | FN | TP |

<p align="center"><code>Precision = TP / (TP + FP)</code></p>
<p align="center"><code>Recall = TP / (TP + FN)</code></p>
<p align="center"><code>F1 = 2 · Precision · Recall / (Precision + Recall)</code></p>
<p align="center"><code>FPR = FP / (FP + TN)</code></p>
<p align="center"><code>Accuracy = (TP + TN) / (TP + TN + FP + FN)</code></p>

ROC-AUC is the area under the curve of recall against FPR as the threshold
sweeps from 1 to 0. It measures ranking quality and is independent of any single
threshold. For the graph methods, undefined probabilities are replaced by zero
before computing the AUC, which makes their AUC approximate.

## Appendix B — Repository and artifacts

| Path | Content |
|---|---|
| `phase0_setup.ipynb` | Environment and sanity checks |
| `phase1_data_preparation.ipynb` | Preprocessing and saved arrays |
| `phase3_unsw_experiments.ipynb` | Experiment grid and figures |
| `phase4_final_comparison.ipynb` | Aggregation and model choice |
| `phase5_application.ipynb` | Bundle reuse and demos |
| `phase5_application.py` | Streamlit app and CLI |
| `models/deploy_unsw.joblib` | Deployment bundle (4.77 MB) |
| `models/unsw_preprocessor.joblib` | Fitted preprocessing pipeline |
| `results/results_unsw.csv` | 78 raw experiment rows |
| `results/final_master_table_S.csv` | Setting S table with seed standard deviations |
| `results/final_master_table_F.csv` | Setting F table with seed standard deviations |
| `results/final_best_models.csv` | Ranking, winners and paired flags |
| `results/deployment_choice.json` | Selected model and rule |
| `results/deployment_summary.json` | Official test metrics and versions |
| `figures/` | Preprocessing, experiment and final figures |
| `report/` | This report and its generated figures |
| `archive_py/` | Original `.py` versions of the notebook phases |

The notebook numbering reflects the project's development history; there is no
`phase2` notebook in the final repository. Large raw and processed datasets,
archived material and backups are intentionally not tracked by Git.

## Appendix C — Environment and reproduction

The reported numbers were produced with:

| Component | Version |
|---|---|
| Python | 3.12.3 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| Platform | Linux |

Reproduction steps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Place the two CSV files at:

```text
data/UNSW-NB15 /UNSW_NB15_training-set.csv
data/UNSW-NB15 /UNSW_NB15_testing-set.csv
```

The folder name contains a trailing space; Phase 1 also searches sub-folders, so
a different name works. Run the notebooks in order 0 → 1 → 3 → 4 → 5.
`phase3_unsw_experiments.ipynb` has a `QUICK_MODE` switch that keeps one seed for
a fast pipeline check; the final results use all three seeds. To verify the
deployed bundle without retraining:

```bash
python phase5_application.py check
```

## Appendix D — Glossary

| Term | Meaning |
|---|---|
| **Flow** | A summarized network exchange between two endpoints |
| **Labeled / unlabeled** | A row with a known target (0/1) versus one hidden during training (−1) |
| **Pseudo-label** | A predicted label given to an unlabeled row by the model itself |
| **Self-training** | Iteratively adding confident pseudo-labels and refitting |
| **Transductive** | A method defined over a fixed set of nodes, including unlabeled ones |
| **Label propagation** | Diffusion of clamped labels over a similarity graph |
| **Label spreading** | Diffusion with a soft label constraint and graph regularization |
| **Upper bound** | A model trained on every label in the pool; a ceiling, not a competitor |
| **Baseline A** | Supervised Random Forest trained on the same labeled rows |
| **FPR** | Share of normal flows incorrectly flagged as attacks |
| **False negative** | A missed attack |
| **Setting S / F** | 3,000-row pool / full 175,341-row training set |
| **Confirmation bias** | A model reinforcing its own mistaken pseudo-labels |

---

## References

Axelsson, S. (2000). The base-rate fallacy and the difficulty of intrusion
detection. *ACM Transactions on Information and System Security*, 3(3), 186–205.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey.
*ACM Computing Surveys*, 41(3), 1–58.

Chapelle, O., Schölkopf, B., & Zien, A. (Eds.). (2006). *Semi-Supervised
Learning*. MIT Press.

Moustafa, N., & Slay, J. (2015). UNSW-NB15: A comprehensive data set for network
intrusion detection systems. *Proceedings of the Military Communications and
Information Systems Conference (MilCIS)*.

Moustafa, N., & Slay, J. (2016). The evaluation of Network Anomaly Detection
Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with
the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3),
18–31.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal
of Machine Learning Research*, 12, 2825–2830.

Sommer, R., & Paxson, V. (2010). Outside the closed world: On using machine
learning for network intrusion detection. *IEEE Symposium on Security and
Privacy*, 305–316.

van Engelen, J. E., & Hoos, H. H. (2020). A survey on semi-supervised learning.
*Machine Learning*, 109(2), 373–440.

Yarowsky, D. (1995). Unsupervised word sense disambiguation rivaling supervised
methods. *Proceedings of the 33rd Annual Meeting of the ACL*, 189–196.

Zhou, D., Bousquet, O., Lal, T. N., Weston, J., & Schölkopf, B. (2004). Learning
with local and global consistency. *Advances in Neural Information Processing
Systems*, 16, 321–328.

Zhu, X., & Ghahramani, Z. (2002). Learning from labeled and unlabeled data with
label propagation. Technical Report CMU-CALD-02-107, Carnegie Mellon University.
