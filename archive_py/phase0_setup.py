"""
Phase 0 - Environment, global configuration, results storage, helper functions
and sanity tests for the semi-supervised intrusion detection study.

Binary task: Normal = 0, Attack = 1.
Unknown / unlabeled labels are stored as -1. -1 is NEVER the Attack class.

This file prepares the environment only:
  * it does not load, download or reference any dataset;
  * it does not train any semi-supervised model;
  * the labels of the test set are never used for training or pseudo-labeling.

Run the whole file:
    python phase0_setup.py
or execute it cell by cell in an editor that understands the "# %%" markers.
"""

# %% [markdown]
# ## Step 0.1 - Imports and versions
#
# All libraries are imported once, grouped by purpose (standard library, data,
# models, preprocessing, metrics, plotting, persistence). A single imports cell
# avoids the classic "NameError in a later cell" problem.
#
# Printing a version block is not decoration: scikit-learn changes defaults
# between releases, so the report must state the exact environment that produced
# the numbers. Anyone can then reproduce them.

# %%
# --- Standard library -------------------------------------------------------
import os
import sys
import time
import random
import warnings

# --- Data handling ----------------------------------------------------------
import numpy as np
import pandas as pd

# --- scikit-learn: models (the study's algorithms, used from Phase 2 on) ----
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import (
    SelfTrainingClassifier,
    LabelPropagation,
    LabelSpreading,
)

# --- scikit-learn: preprocessing / model selection --------------------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_classification

# --- scikit-learn: metrics --------------------------------------------------
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# --- Plotting ---------------------------------------------------------------
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# --- Persistence ------------------------------------------------------------
import joblib

# Version block: paste this into the report appendix for reproducibility.
print("=" * 46)
print("ENVIRONMENT")
print("=" * 46)
print(f"Python      : {sys.version.split()[0]}")
print(f"numpy       : {np.__version__}")
print(f"pandas      : {pd.__version__}")
print(f"scikit-learn: {__import__('sklearn').__version__}")
print(f"matplotlib  : {matplotlib.__version__}")
print(f"seaborn     : {sns.__version__}")
print(f"joblib      : {joblib.__version__}")

# %% [markdown]
# ## Step 0.2 - Global configuration
#
# Every knob of the study lives here and only here: seeds, labeled fractions,
# hyper-parameters and folder paths.
#
# Why this makes the study reproducible:
#   * all experiments read the same constants, so a value cannot silently differ
#     between one notebook cell and another;
#   * changing SEEDS or LABELED_PERCENTS once updates the whole study;
#   * this block can be copied verbatim into the report as the exact setup;
#   * no later cell hard-codes a seed, a threshold or a path again.
#
# -1 means "unknown label", never Attack.

# %%
# --- Repetition over seeds: semi-supervised results depend on WHICH rows are
# --- labeled, so each configuration is repeated and reported as mean +/- std.
SEEDS = [42, 123, 2024]

# --- Fraction of the TRAINING set that keeps a true label -------------------
LABELED_PERCENTS = [0.10, 0.20, 0.30, 0.50]

# --- Self-Training (wrapper around RandomForest) ----------------------------
SELF_TRAIN_THRESHOLD = 0.90   # minimum confidence to accept a pseudo-label
SELF_TRAIN_MAX_ITER = 10      # maximum number of self-training rounds

# --- RandomForest base classifier (random_state is set from the seed) -------
RF_PARAMS = {
    "n_estimators": 100,
    "n_jobs": -1,             # use all CPU cores
}

# --- Label Propagation ------------------------------------------------------
LABEL_PROPAGATION_PARAMS = {
    "kernel": "knn",
    "n_neighbors": 7,
}

# --- Label Spreading --------------------------------------------------------
LABEL_SPREADING_PARAMS = {
    "kernel": "knn",
    "n_neighbors": 7,
    "alpha": 0.2,
}

# Graph methods build an n x n affinity matrix, which is infeasible on full
# datasets. They will run on a stratified subset of this size. To be tuned in
# Phase 1 once the real class distributions are known.
GRAPH_SUBSET_SIZE = 3000

# --- Folder layout ----------------------------------------------------------
# __file__ exists when run as a script; in Jupyter fall back to the cwd.
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

for _folder in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    os.makedirs(_folder, exist_ok=True)   # idempotent: safe to re-run

RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")

# --- Plot defaults ----------------------------------------------------------
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150})
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

print("\nPaths")
for _folder in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    print(f"  {_folder}")
print("\nSeeds            :", SEEDS)
print("Labeled percents :", LABELED_PERCENTS)
print("Graph subset     :", GRAPH_SUBSET_SIZE)

# %% [markdown]
# ## Step 0.3 - Results storage
#
# One row per experiment: 2 datasets x 3 models x 4 fractions x 3 seeds = 72
# rows in the end. Writing each row to CSV immediately means a crash costs at
# most one run, and the final tables are built from the file, not by hand.
#
# Precision / Recall / F1 always refer to the Attack class (label 1).

# %%
RESULT_COLUMNS = [
    "Dataset",
    "Model",
    "Labeled_Percent",
    "Seed",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "FPR",
    "Train_Time",
    "Train_Size",
]


def empty_results():
    """Return an empty results table with exactly the 12 required columns."""
    # dtype=object keeps the empty frame writable for mixed text/number rows.
    return pd.DataFrame(columns=RESULT_COLUMNS, dtype=object)


def add_result(results_df, dataset, model, labeled_percent, seed,
               metrics, train_time, train_size, csv_path=None):
    """
    Append ONE experiment row to `results_df`, save it to CSV, return the frame.

    Parameters
    ----------
    results_df : pandas.DataFrame
        The table being accumulated.
    dataset : str
        Dataset name, e.g. "UNSW-NB15" (Phase 1 onwards).
    model : str
        Algorithm name, e.g. "Self-Training (RF)".
    labeled_percent : float
        Fraction of the training set that was labeled (0.10 ... 0.50).
    seed : int
        Seed used for this run.
    metrics : dict
        Output of evaluate_model(); keys are "Accuracy", "Precision",
        "Recall", "F1", "ROC_AUC", "FPR", ...
    train_time : float
        Training time in seconds, output of train_and_time().
    train_size : int
        Number of rows the model was fitted on. For Self-Training this is the
        number of truly labeled rows; for graph methods it is the subset size.
    csv_path : str or None
        Destination CSV. Defaults to results/results.csv.

    Returns
    -------
    pandas.DataFrame
        The updated table (the row is also appended in place).
    """
    if csv_path is None:
        csv_path = RESULTS_CSV

    row = {
        "Dataset": dataset,
        "Model": model,
        "Labeled_Percent": float(labeled_percent),
        "Seed": int(seed),
        "Accuracy": float(metrics["Accuracy"]),
        "Precision": float(metrics["Precision"]),
        "Recall": float(metrics["Recall"]),
        "F1": float(metrics["F1"]),
        "ROC_AUC": np.nan if metrics["ROC_AUC"] is None else float(metrics["ROC_AUC"]),
        "FPR": float(metrics["FPR"]),
        "Train_Time": round(float(train_time), 4),
        "Train_Size": int(train_size),
    }

    results_df.loc[len(results_df)] = row   # append in place
    results_df.to_csv(csv_path, index=False)
    return results_df


# Create the file with header only (0 rows) on the very first run.
if not os.path.exists(RESULTS_CSV):
    empty_results().to_csv(RESULTS_CSV, index=False)

# Load whatever is already stored (useful when resuming later phases).
results = pd.read_csv(RESULTS_CSV)
print(f"\nresults.csv : {RESULTS_CSV}")
print(f"rows        : {len(results)}")
print(f"columns     : {len(results.columns)}")

# %% [markdown]
# ## Step 0.4 - Helper functions
#
# These five functions are the reusable core of every later phase. The most
# important is make_labeled_mask: it creates the semi-supervised situation ONCE
# per (seed, fraction), and its labeled_idx is reused by ALL three algorithms so
# that differences between models come from the algorithm, not the label mask.
#
# Test labels are never used for training or pseudo-labeling.

# %%
def set_seed(seed):
    """
    Seed Python's `random` and NumPy's global generator.

    Estimators created later still need random_state=seed explicitly; this
    function only makes un-seeded helpers (data shuffles, sampling) repeatable.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))


def make_labeled_mask(y_train, labeled_fraction, seed):
    """
    Hide a stratified fraction of the TRAINING labels.

    `labeled_fraction` of every class keeps its true 0/1 label; all other rows
    become -1 (unknown). Because sampling is done with stratification, the
    Normal/Attack ratio of the labeled part mirrors the original ratio.

    Parameters
    ----------
    y_train : array-like of int
        True labels of the TRAINING set only, values 0 (Normal) / 1 (Attack).
    labeled_fraction : float
        Fraction of rows to keep labeled, strictly between 0 and 1.
    seed : int
        Controls which rows are selected. Same inputs -> same mask.

    Returns
    -------
    y_semi : numpy.ndarray
        NEW array, same length as y_train, values in {-1, 0, 1}.
    labeled_idx : numpy.ndarray
        Sorted positional indices of the labeled rows, so every model in the
        same experiment can reuse exactly the same labeled records.

    Notes
    -----
    y_train is copied, never modified in place.
    """
    y = np.asarray(y_train).ravel()

    # --- validate inputs ----------------------------------------------------
    if y.size < 4:
        raise ValueError("y_train is too small for a stratified split.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_train must contain only 0 (Normal) and 1 (Attack).")
    if not 0.0 < labeled_fraction < 1.0:
        raise ValueError("labeled_fraction must be strictly between 0 and 1.")

    n = y.size
    n_labeled = int(round(labeled_fraction * n))
    if n_labeled < 2 or n_labeled >= n:
        raise ValueError(
            f"labeled_fraction={labeled_fraction} gives n_labeled={n_labeled}; "
            "need at least 2 labeled rows and at least 1 unlabeled row."
        )

    # --- stratified selection ----------------------------------------------
    # train_size as an INTEGER guarantees exactly n_labeled rows,
    # stratify=y preserves the Normal/Attack proportion.
    positions = np.arange(n)
    labeled_idx, _ = train_test_split(
        positions,
        train_size=n_labeled,
        stratify=y,
        random_state=int(seed),
        shuffle=True,
    )
    labeled_idx = np.sort(labeled_idx).astype(int)

    # Safety net for very imbalanced data: graph methods need a labeled seed in
    # both classes. If a class got none, swap one row so both are represented.
    rng = np.random.default_rng(int(seed))
    for cls in (0, 1):
        if not np.any(y[labeled_idx] == cls):
            candidates = np.setdiff1d(np.flatnonzero(y == cls), labeled_idx)
            if candidates.size:
                drop = rng.choice(labeled_idx[y[labeled_idx] != cls], size=1)[0]
                labeled_idx = np.sort(np.setdiff1d(labeled_idx, [drop]).tolist() + [candidates[0]])

    # --- build the semi-supervised labels ----------------------------------
    y_semi = y.astype(int).copy()          # copy: the original stays untouched
    unlabeled_mask = np.ones(n, dtype=bool)
    unlabeled_mask[labeled_idx] = False
    y_semi[unlabeled_mask] = -1            # -1 == unknown, NOT Attack

    return y_semi, labeled_idx


def evaluate_model(model, X_test, y_test):
    """
    Score a fitted binary classifier on unseen test data.

    Parameters
    ----------
    model : fitted estimator with .predict (and ideally .predict_proba)
    X_test : array-like of shape (n_samples, n_features)
    y_test : array-like of 0/1 true labels

    Returns
    -------
    dict with
        "Accuracy", "Precision", "Recall", "F1" : float (Attack = positive class)
        "ROC_AUC" : float, or None if predict_proba is unavailable
        "FPR" : float, FP / (FP + TN)
        "Confusion_Matrix" : 2x2 numpy array, rows = true, cols = predicted
        "Classification_Report" : str (formatted table)

    Only y_test is used here; it never influences training.
    """
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test).ravel()
    y_pred = model.predict(X_test)

    # labels=[0, 1] keeps the matrix 2x2 even if one class is not predicted.
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    # False-positive rate: false alarms on Normal traffic.
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")

    # ROC-AUC needs probabilities for the Attack class (column 1).
    roc_auc = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            pos_col = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
            roc_auc = float(roc_auc_score(y_test, proba[:, pos_col]))
        except ValueError:
            roc_auc = None   # e.g. only one class present in y_test

    return {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "ROC_AUC": roc_auc,
        "FPR": float(fpr),
        "Confusion_Matrix": np.array([[tn, fp], [fn, tp]], dtype=int),
        "Classification_Report": classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
            digits=4,
        ),
    }


def train_and_time(model, X, y):
    """
    Fit `model` on (X, y) and measure the training time.

    Returns
    -------
    fitted_model : the same estimator object, now fitted
    seconds : float, wall-clock seconds spent inside .fit() only

    Timing only .fit() keeps the measurement comparable: preprocessing and
    prediction are not part of "training".
    """
    start = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - start
    return model, float(elapsed)


def plot_confusion_matrix(cm, title, save_path, cmap="Blues"):
    """
    Draw a 2x2 confusion matrix, save it as PNG (dpi=150) and close the figure.

    Parameters
    ----------
    cm : 2x2 array-like, rows = true labels, columns = predicted labels
    title : str, figure title
    save_path : str, destination PNG (parent folders are created if missing)
    cmap : str, matplotlib colormap name
    """
    cm = np.asarray(cm)
    labels = ["Normal", "Attack"]

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)                 # free memory; no plt.show() in scripts


print("\nHelper functions defined: set_seed, make_labeled_mask, "
      "evaluate_model, train_and_time, plot_confusion_matrix")

# %% [markdown]
# ## Step 0.5 - Sanity tests (synthetic data only)
#
# ### Test A - make_labeled_mask
#
# 1,000 synthetic rows with a 70/30 Normal/Attack split, 10 % labeled, seed 42.
# The ten checks below cover the fraction, the -1 semantics, stratification,
# reproducibility, seed sensitivity and the "original untouched" guarantee.

# %%
set_seed(42)

n_samples = 1000
y_fake = np.array([0] * 700 + [1] * 300)   # 70 % Normal, 30 % Attack
y_fake_backup = y_fake.copy()              # used by check 6

FRACTION = 0.10
y_semi, labeled_idx = make_labeled_mask(y_fake, FRACTION, seed=42)
y_semi_same, idx_same = make_labeled_mask(y_fake, FRACTION, seed=42)
y_semi_other, idx_other = make_labeled_mask(y_fake, FRACTION, seed=123)

labeled_mask = y_semi != -1
n_labeled = int(labeled_mask.sum())
n_unlabeled = int((~labeled_mask).sum())

full_ratio = float((y_fake == 1).mean())
labeled_ratio = float((y_semi[labeled_mask] == 1).mean())

checks = [
    ("1.  number of labeled records == round(fraction * n)",
     n_labeled == int(round(FRACTION * n_samples))),
    ("2.  number of unlabeled records == n - labeled",
     n_unlabeled == n_samples - n_labeled),
    ("3.  len(labeled_idx) == number of labeled records",
     int(labeled_idx.size) == n_labeled),
    ("4.  every unlabeled entry equals -1",
     bool(np.all(y_semi[~labeled_mask] == -1))),
    ("5.  labeled entries equal the original labels",
     bool(np.array_equal(y_semi[labeled_idx], y_fake[labeled_idx]))),
    ("6.  original y_train is unchanged",
     bool(np.array_equal(y_fake, y_fake_backup))),
    ("7.  labeled class ratio within 1 percentage point of full ratio",
     abs(labeled_ratio - full_ratio) <= 0.01),
    ("8.  same seed gives an identical mask",
     bool(np.array_equal(y_semi, y_semi_same) and np.array_equal(labeled_idx, idx_same))),
    ("9.  a different seed gives a different mask",
     bool(not np.array_equal(labeled_idx, idx_other))),
    ("10. y_semi contains only values in {-1, 0, 1}",
     set(np.unique(y_semi).tolist()) <= {-1, 0, 1}),
]

check_table = pd.DataFrame({
    "Check": [name for name, _ in checks],
    "Passed": [bool(ok) for _, ok in checks],
})
print("\nTEST A - make_labeled_mask (1000 rows, 70/30, fraction=0.10, seed=42)")
print(check_table.to_string(index=False))

all_passed = all(ok for _, ok in checks)
if not all_passed:
    raise AssertionError("Test A failed: at least one check is False.")
print("ALL CHECKS PASSED.")

# %% [markdown]
# ### Test B - evaluate_model with a tiny RandomForest
#
# A synthetic imbalanced dataset (~1,000 rows), a train/test split, a small
# RandomForest (20 trees) trained through train_and_time, then evaluated.
# Test labels are used only for scoring.

# %%
X_syn, y_syn = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    n_redundant=0,
    n_clusters_per_class=2,
    weights=[0.8, 0.2],        # imbalanced, like real network traffic
    flip_y=0.01,
    class_sep=1.0,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X_syn, y_syn, test_size=0.30, stratify=y_syn, random_state=42
)

model = RandomForestClassifier(n_estimators=20, n_jobs=-1, random_state=42)
model, train_time = train_and_time(model, X_train, y_train)

# y_test is used here only, never in training.
metrics = evaluate_model(model, X_test, y_test)

print("\nTEST B - evaluate_model (RandomForest, 20 trees)")
print("=" * 46)
print(f"Accuracy : {metrics['Accuracy']:.4f}")
print(f"Precision: {metrics['Precision']:.4f}   (Attack)")
print(f"Recall   : {metrics['Recall']:.4f}   (Attack)")
print(f"F1       : {metrics['F1']:.4f}   (Attack)")
auc_text = "None" if metrics["ROC_AUC"] is None else f"{metrics['ROC_AUC']:.4f}"
print(f"ROC_AUC  : {auc_text}")
print(f"FPR      : {metrics['FPR']:.4f}")
print(f"Train_Time: {train_time:.4f} s")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(metrics["Confusion_Matrix"])
print()
print(metrics["Classification_Report"])

plot_confusion_matrix(
    metrics["Confusion_Matrix"],
    title="Sanity check: RandomForest on synthetic data",
    save_path=os.path.join(FIGURES_DIR, "00_sanity_confusion_matrix.png"),
)

# add_result is exercised on a temporary CSV so results/results.csv stays empty.
_tmp_csv = os.path.join(RESULTS_DIR, "_sanity_results.csv")
_sanity = add_result(
    empty_results(),
    dataset="SYNTHETIC",
    model="RandomForest (sanity)",
    labeled_percent=1.0,
    seed=42,
    metrics=metrics,
    train_time=train_time,
    train_size=len(X_train),
    csv_path=_tmp_csv,
)
assert len(_sanity) == 1
os.remove(_tmp_csv)

# --- metric range checks ----------------------------------------------------
metric_values = [
    metrics["Accuracy"], metrics["Precision"], metrics["Recall"],
    metrics["F1"], metrics["FPR"],
]
if metrics["ROC_AUC"] is not None:
    metric_values.append(metrics["ROC_AUC"])

ranges_ok = all(0.0 <= v <= 1.0 for v in metric_values if not np.isnan(v))
size_ok = int(metrics["Confusion_Matrix"].sum()) == len(y_test)

print(f"All metrics in [0, 1]      : {ranges_ok}")
print(f"Confusion matrix sums to n : {size_ok} "
      f"({int(metrics['Confusion_Matrix'].sum())} == {len(y_test)})")

if not (ranges_ok and size_ok):
    raise AssertionError("Test B failed: metrics out of range or matrix size mismatch.")
print("TEST B PASSED.")

# %% [markdown]
# ## Final cell - verification summary
#
# Confirms the deliverable state: results file with 12 columns and 0 rows, and
# the sanity figure saved on disk.

# %%
print("\n" + "=" * 46)
print("PHASE 0 VERIFICATION")
print("=" * 46)

results_check = pd.read_csv(RESULTS_CSV)
csv_exists = os.path.exists(RESULTS_CSV)
cols_ok = list(results_check.columns) == RESULT_COLUMNS
rows_ok = len(results_check) == 0
figure_path = os.path.join(FIGURES_DIR, "00_sanity_confusion_matrix.png")
figure_ok = os.path.exists(figure_path)

print(f"results/results.csv exists      : {csv_exists}")
print(f"results.csv has 12 columns      : {cols_ok} ({len(results_check.columns)})")
print(f"results.csv has 0 rows          : {rows_ok} ({len(results_check)})")
print(f"00_sanity_confusion_matrix.png  : {figure_ok}")

if not (csv_exists and cols_ok and rows_ok and figure_ok):
    raise AssertionError("Phase 0 verification failed.")
print("PHASE 0 COMPLETE.")
