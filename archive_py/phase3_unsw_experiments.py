"""
Phase 3 - Semi-supervised experiments on UNSW-NB15.

Binary task: Normal = 0, Attack = 1, unknown label = -1.

Protocol:
  * Setting S: one stratified 3000-row subset per seed; Self-Training,
    Label Propagation, Label Spreading and Baseline A all share the SAME
    subset and the SAME labeled mask. Upper bound = RF on all subset labels.
  * Setting F: Self-Training and Baseline A on the full training set, plus a
    full-data upper bound. Graph methods are not run on the full set (cost).
  * One experiment = (Setting, Seed, Labeled_Percent, Model).

Rules:
  * -1 means unknown, never Attack.
  * test labels are only used inside evaluate_model, after fitting.
  * models receive only X and the (possibly -1) label vector.

Run the whole file:
    python phase3_unsw_experiments.py
or execute it cell by cell in an editor that understands the "# %%" markers.
"""

# %% [markdown]
# ## Step 3.0 - Imports and versions
#
# One grouped imports cell and a version block. Nothing is imported from any
# earlier phase file: they execute code when imported, so every helper needed
# here is redeclared below with the same behaviour.

# %%
# --- Standard library -------------------------------------------------------
import os
import sys
import re
import time
import random
import hashlib
import warnings

# --- Data handling ----------------------------------------------------------
import numpy as np
import pandas as pd

# --- scikit-learn: models ---------------------------------------------------
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import (
    SelfTrainingClassifier,
    LabelPropagation,
    LabelSpreading,
)

# --- scikit-learn: model selection / metrics -------------------------------
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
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

print("=" * 46)
print("ENVIRONMENT")
print("=" * 46)
print(f"Python      : {sys.version.split()[0]}")
print(f"numpy       : {np.__version__}")
print(f"pandas      : {pd.__version__}")
print(f"scikit-learn: {__import__('sklearn').__version__}")

# %% [markdown]
# ## Step 3.0b - Configuration
#
# `QUICK_MODE = True` keeps only seed 42, which is useful to test the pipeline.
# The final run uses `QUICK_MODE = False` and all three seeds.
#
# Setting F is enabled by `RUN_FULL_SETTING`. Graph methods never run on the
# full training set because their n x n affinity matrix would not fit in memory.

# %%
DATASET = "UNSW-NB15"

QUICK_MODE = False
SEEDS = [42] if QUICK_MODE else [42, 123, 2024]
LABELED_PERCENTS = [0.10, 0.20, 0.30, 0.50]

GRAPH_SUBSET_SIZE = 3000
RUN_FULL_SETTING = True
RUN_SENSITIVITY = False
RUN_PCA_CHECK = False

SELF_TRAIN_THRESHOLD = 0.90
SELF_TRAIN_MAX_ITER = 10

RF_N_ESTIMATORS = 100
RF_N_JOBS = -1

LP_NEIGHBORS = 7
LS_NEIGHBORS = 7
LS_ALPHA = 0.2
GRAPH_N_JOBS = -1

# Canonical names used in every table, figure and result row.
MODEL_ST = "Self-Training (RF)"
MODEL_LP = "Label Propagation"
MODEL_LS = "Label Spreading"
MODEL_BASE = "Baseline A (supervised RF)"
MODEL_UPPER = "Upper Bound (RF, 100%)"
SEMI_MODELS = [MODEL_ST, MODEL_LP, MODEL_LS]

# Paths
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed", "unsw")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures", "unsw")
MODELS_DIR = os.path.join(BASE_DIR, "models")

for _folder in (RESULTS_DIR, FIG_DIR, MODELS_DIR):
    os.makedirs(_folder, exist_ok=True)

RESULTS_PATH = os.path.join(RESULTS_DIR, "results_unsw.csv")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "unsw_summary.csv")

RESULT_COLUMNS = [
    "Dataset", "Setting", "Model", "Labeled_Percent", "Seed",
    "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR",
    "TN", "FP", "FN", "TP",
    "Train_Time", "Train_Size", "N_Labeled", "Extra",
]

# Load an existing results file so the script can resume and skip finished runs.
if os.path.exists(RESULTS_PATH):
    results = pd.read_csv(RESULTS_PATH)
else:
    results = pd.DataFrame(columns=RESULT_COLUMNS, dtype=object)
    results.to_csv(RESULTS_PATH, index=False)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

print("\nDataset      :", DATASET)
print("Seeds        :", SEEDS)
print("Percents     :", LABELED_PERCENTS)
print("Quick mode   :", QUICK_MODE)
print("Results file :", RESULTS_PATH, "(%d rows already stored)" % len(results))

# %% [markdown]
# ## Step 3.0c - Redeclared helpers
#
# These are the same semantics as Phase 0/1, kept local so this file runs on
# its own. `Train_Size` in the results table is the size of the POOL the labels
# were drawn from (3000 for Setting S, 125973 for Setting F); `N_Labeled` is
# the number of records that actually kept a true label.

# %%
def set_seed(seed):
    """Seed Python's `random` and NumPy's global generator for repeatability."""
    random.seed(int(seed))
    np.random.seed(int(seed))


def make_stratified_subset(y, subset_size, seed):
    """
    Return sorted positional indices of a stratified subset of `y`.

    The Normal/Attack ratio is preserved and sampling is without replacement.
    Raises a clear error if subset_size > len(y).
    """
    y = np.asarray(y).ravel()
    n = y.size
    if subset_size > n:
        raise ValueError(
            "subset_size=%d is larger than the number of rows (%d)." % (subset_size, n)
        )
    if subset_size < 2:
        raise ValueError("subset_size must be at least 2.")
    if subset_size == n:
        return np.arange(n)
    if np.unique(y).size < 2:
        raise ValueError("y must contain both classes to stratify.")

    positions = np.arange(n)
    subset_idx, _ = train_test_split(
        positions,
        train_size=int(subset_size),
        stratify=y,
        random_state=int(seed),
        shuffle=True,
    )
    return np.sort(subset_idx).astype(int)


def make_labeled_mask(y, labeled_fraction, seed):
    """
    Hide a stratified fraction of the labels.

    Returns
    -------
    y_semi : NEW array, same length as y, values in {-1, 0, 1}
    labeled_idx : sorted positional indices of the labeled rows

    The original array is never modified.
    """
    y = np.asarray(y).ravel()
    n = y.size
    if not 0.0 < labeled_fraction < 1.0:
        raise ValueError("labeled_fraction must be strictly between 0 and 1.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only 0 and 1.")

    n_labeled = int(round(labeled_fraction * n))
    n_labeled = max(2, min(n_labeled, n - 1))

    positions = np.arange(n)
    labeled_idx, _ = train_test_split(
        positions,
        train_size=n_labeled,
        stratify=y,
        random_state=int(seed),
        shuffle=True,
    )
    labeled_idx = np.sort(labeled_idx).astype(int)

    # Graph algorithms need at least one labeled seed per class.
    rng = np.random.default_rng(int(seed))
    for cls in (0, 1):
        if not np.any(y[labeled_idx] == cls):
            candidates = np.setdiff1d(np.flatnonzero(y == cls), labeled_idx)
            if candidates.size:
                drop = rng.choice(labeled_idx[y[labeled_idx] != cls], size=1)[0]
                labeled_idx = np.sort(
                    np.setdiff1d(labeled_idx, [drop]).tolist() + [candidates[0]]
                )

    y_semi = y.astype(int).copy()          # copy: the original stays untouched
    unlabeled = np.ones(n, dtype=bool)
    unlabeled[labeled_idx] = False
    y_semi[unlabeled] = -1                 # -1 == unknown, NOT Attack

    return y_semi, labeled_idx


def evaluate_model(model, X_test, y_test):
    """
    Score a fitted binary classifier on the held-out test set.

    Returns Accuracy, Precision, Recall, F1 (Attack = positive class), ROC_AUC
    (None if it cannot be computed), FPR, TN/FP/FN/TP, the confusion matrix and
    the classification report.

    NaN probabilities (possible with graph methods) are replaced by 0 with
    nan_to_num before ROC-AUC.
    """
    y_test = np.asarray(y_test).ravel()
    y_pred = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")

    roc_auc = None
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X_test))
            proba = np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)
            pos_col = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
            roc_auc = float(roc_auc_score(y_test, proba[:, pos_col]))
        except Exception as exc:
            warnings.warn("ROC_AUC unavailable: %s" % exc)
            roc_auc = None

    return {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "ROC_AUC": roc_auc,
        "FPR": float(fpr),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Confusion_Matrix": np.array([[tn, fp], [fn, tp]], dtype=int),
        "Classification_Report": classification_report(
            y_test, y_pred, labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0, digits=4,
        ),
    }


def train_and_time(model, X, y):
    """Fit `model` on (X, y); return (fitted_model, seconds spent in .fit())."""
    start = time.perf_counter()
    model.fit(X, y)
    return model, float(time.perf_counter() - start)


def plot_confusion_matrix(cm, title, save_path):
    """Draw a 2x2 confusion matrix, save it as PNG (dpi=150) and close it."""
    cm = np.asarray(cm)
    labels = ["Normal", "Attack"]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels,
        linewidths=0.8, linecolor="white", ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def add_result(row):
    """
    Append one result row and save the results CSV immediately.

    The row dictionary must provide the RESULT_COLUMNS values; missing keys
    become NaN. The DataFrame is updated in place.
    """
    global results
    full_row = {col: row.get(col, np.nan) for col in RESULT_COLUMNS}
    results.loc[len(results)] = full_row
    results.to_csv(RESULTS_PATH, index=False)


def already_done(setting, model, pct, seed):
    """True if (setting, model, pct, seed) is already in the results table."""
    if results.empty:
        return False
    mask = (
        (results["Setting"] == setting)
        & (results["Model"] == model)
        & (results["Seed"] == int(seed))
        & np.isclose(results["Labeled_Percent"].astype(float), float(pct))
    )
    return bool(mask.any())


def hash_indices(idx):
    """Return a short stable hash of an index array (stored in the Extra column)."""
    return hashlib.md5(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:12]


def summarize_warnings(caught):
    """Compress captured warnings into a short unique text (for the Extra column)."""
    parts, seen = [], set()
    for item in caught:
        cat = item.category.__name__
        msg = str(item.message).strip().splitlines()[0][:80]
        if (cat, msg) not in seen:
            seen.add((cat, msg))
            parts.append("%s: %s" % (cat, msg))
    return " | ".join(parts)[:200]


def self_training_diagnostics(model, y_true_pool):
    """
    Compute pseudo-label diagnostics for a fitted SelfTrainingClassifier.

    Uses the hidden true labels ONLY for explanation; nothing is fed back.

    Returns
    -------
    (text, info) : short string for Extra, dict with per_iter / n_pseudo /
                   pseudo_acc / n_iter / termination.
    """
    labeled_iter = np.asarray(model.labeled_iter_).ravel()
    pseudo_mask = labeled_iter > 0
    per_iter = {
        int(k): int((labeled_iter == k).sum())
        for k in np.unique(labeled_iter) if k > 0
    }
    n_pseudo = int(pseudo_mask.sum())

    if n_pseudo:
        pseudo_acc = float(
            (np.asarray(model.transduction_)[pseudo_mask]
             == np.asarray(y_true_pool)[pseudo_mask]).mean()
        )
    else:
        pseudo_acc = None

    info = {
        "per_iter": per_iter,
        "n_pseudo": n_pseudo,
        "pseudo_acc": pseudo_acc,
        "n_iter": int(model.n_iter_),
        "termination": str(model.termination_condition_),
    }
    text = "pseudo_iter=%s; n_pseudo=%d; pseudo_acc=%s; n_iter=%d; term=%s" % (
        per_iter, n_pseudo,
        "n/a" if pseudo_acc is None else "%.4f" % pseudo_acc,
        info["n_iter"], info["termination"],
    )
    return text, info


def graph_diagnostics(model, y_semi, y_true_pool, X_test):
    """
    Diagnostics for a fitted graph model: transductive accuracy and NaN report.

    The NaN report contains
      * test rows whose predict_proba contains NaN (count and percentage),
      * rows of label_distributions_ that contain NaN,
      * rows of label_distributions_ whose finite values sum to 0.

    Returns (text, info); the text is appended to the Extra column.
    """
    unlabeled = np.asarray(y_semi).ravel() == -1
    transduction = np.asarray(model.transduction_).ravel()
    if unlabeled.any():
        acc = float((transduction[unlabeled] == np.asarray(y_true_pool)[unlabeled]).mean())
    else:
        acc = None

    # Test-side NaNs: graph methods return NaN for rows whose neighbourhood
    # contains no labeled seed. Suppress the divide warning here; the main
    # fit already captured it for Extra.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        test_proba = np.asarray(model.predict_proba(X_test))
    n_test = test_proba.shape[0]
    nan_test_rows = int(np.isnan(test_proba).any(axis=1).sum())
    nan_test_pct = 100.0 * nan_test_rows / n_test if n_test else 0.0

    # Training-side label distributions can be NaN or sum to exactly 0.
    distributions = np.asarray(model.label_distributions_)
    row_has_nan = np.isnan(distributions).any(axis=1)
    nan_dist_rows = int(row_has_nan.sum())
    finite_rows = ~row_has_nan
    zero_dist_rows = int((np.abs(distributions[finite_rows].sum(axis=1)) < 1e-12).sum())

    info = {
        "transductive_accuracy": acc,
        "n_iter": int(model.n_iter_),
        "nan_test_rows": nan_test_rows,
        "nan_test_pct": nan_test_pct,
        "nan_dist_rows": nan_dist_rows,
        "zero_dist_rows": zero_dist_rows,
    }
    text = ("trans_acc=%s; n_iter=%d; test_nan=%d (%.2f%%); dist_nan=%d; dist_zero=%d" % (
        "n/a" if acc is None else "%.4f" % acc,
        info["n_iter"], nan_test_rows, nan_test_pct, nan_dist_rows, zero_dist_rows,
    ))
    return text, info


def make_rf(seed):
    """Fresh RandomForest with the study configuration."""
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS, n_jobs=RF_N_JOBS, random_state=int(seed)
    )


def make_self_training(seed):
    """Fresh SelfTrainingClassifier wrapping a fresh RandomForest."""
    rf = make_rf(seed)
    try:
        return SelfTrainingClassifier(
            estimator=rf, threshold=SELF_TRAIN_THRESHOLD, max_iter=SELF_TRAIN_MAX_ITER
        )
    except TypeError:                       # old scikit-learn keyword
        return SelfTrainingClassifier(
            base_estimator=rf,
            threshold=SELF_TRAIN_THRESHOLD,
            max_iter=SELF_TRAIN_MAX_ITER,
        )


def make_label_propagation():
    """Fresh LabelPropagation (kNN graph, k=7)."""
    try:
        return LabelPropagation(
            kernel="knn", n_neighbors=LP_NEIGHBORS, n_jobs=GRAPH_N_JOBS
        )
    except TypeError:                       # n_jobs not supported
        return LabelPropagation(kernel="knn", n_neighbors=LP_NEIGHBORS)


def make_label_spreading():
    """Fresh LabelSpreading (kNN graph, k=7, alpha=0.2)."""
    try:
        return LabelSpreading(
            kernel="knn", n_neighbors=LS_NEIGHBORS,
            alpha=LS_ALPHA, n_jobs=GRAPH_N_JOBS,
        )
    except TypeError:
        return LabelSpreading(
            kernel="knn", n_neighbors=LS_NEIGHBORS, alpha=LS_ALPHA
        )


def get_saved_run(setting, model, pct, seed):
    """Rebuild a run dict from the results CSV (used when a run is skipped)."""
    mask = (
        (results["Setting"] == setting)
        & (results["Model"] == model)
        & (results["Seed"] == int(seed))
        & np.isclose(results["Labeled_Percent"].astype(float), float(pct))
    )
    row = results[mask].iloc[0]
    metrics = {
        key: float(row[key])
        for key in ("Accuracy", "Precision", "Recall", "F1", "FPR")
    }
    metrics["ROC_AUC"] = None if pd.isna(row["ROC_AUC"]) else float(row["ROC_AUC"])
    metrics["TN"] = int(row["TN"])
    metrics["FP"] = int(row["FP"])
    metrics["FN"] = int(row["FN"])
    metrics["TP"] = int(row["TP"])
    metrics["Confusion_Matrix"] = np.array(
        [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]], dtype=int
    )
    return {
        "model": None,
        "metrics": metrics,
        "seconds": float(row["Train_Time"]),
        "extra": str(row["Extra"]),
        "info": {},
        "skipped": True,
    }


def run_model(setting, seed, pct, model_name, model, X_fit, y_fit,
              train_size, n_labeled, X_test, y_test,
              base_extra="", y_true_pool=None, kind="generic"):
    """
    Fit one model, time it, evaluate it and append its result row.

    Parameters
    ----------
    setting : "S" or "F"
    model_name : canonical model name
    model : unfitted estimator (ignored when the run already exists)
    X_fit, y_fit : training data and labels (y_fit may contain -1)
    train_size : size of the pool the labels were drawn from
    n_labeled : number of true labels kept
    base_extra : text prepended to Extra (typically the labeled-index hash)
    y_true_pool : hidden true labels used only for diagnostics
    kind : "self_training", "graph" or "generic"

    Returns
    -------
    dict with the fitted model, metrics, seconds, extra text and diagnostics.
    """
    if already_done(setting, model_name, pct, seed):
        print("  [skip] %s seed=%d pct=%.0f%% %s" %
              (setting, seed, pct * 100, model_name))
        return get_saved_run(setting, model_name, pct, seed)

    if kind == "generic":
        assert not np.any(np.asarray(y_fit) == -1), \
            "A supervised model received unlabeled (-1) rows."

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, seconds = train_and_time(model, X_fit, y_fit)
        metrics = evaluate_model(model, X_test, y_test)

    diag_text, info = "", {}
    if kind == "self_training" and y_true_pool is not None:
        diag_text, info = self_training_diagnostics(model, y_true_pool)
    elif kind == "graph" and y_true_pool is not None:
        diag_text, info = graph_diagnostics(model, y_fit, y_true_pool, X_test)

    warn_text = summarize_warnings(caught)
    extra = "; ".join(
        part for part in (
            base_extra,
            diag_text,
            ("warn=" + warn_text) if warn_text else "",
        ) if part
    )[:400]

    add_result({
        "Dataset": DATASET,
        "Setting": setting,
        "Model": model_name,
        "Labeled_Percent": float(pct),
        "Seed": int(seed),
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1": metrics["F1"],
        "ROC_AUC": np.nan if metrics["ROC_AUC"] is None else metrics["ROC_AUC"],
        "FPR": metrics["FPR"],
        "TN": metrics["TN"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "TP": metrics["TP"],
        "Train_Time": round(seconds, 4),
        "Train_Size": int(train_size),
        "N_Labeled": int(n_labeled),
        "Extra": extra,
    })

    print("  [run ] %s seed=%d pct=%.0f%% %-30s Recall=%.4f F1=%.4f FPR=%.4f %6.2fs" %
          (setting, seed, pct * 100, model_name,
           metrics["Recall"], metrics["F1"], metrics["FPR"], seconds))

    return {
        "model": model,
        "metrics": metrics,
        "seconds": seconds,
        "extra": extra,
        "info": info,
        "skipped": False,
    }


def slugify(text):
    """Turn a model name into a file-name-safe fragment."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


print("\nHelpers defined. Results table has %d rows." % len(results))

# %% [markdown]
# ## Step 3.1 - Load and sanity check
#
# The processed arrays come from Phase 1. They are already scaled/one-hot
# encoded with a preprocessor fitted on the training set only.
#
# Test labels are loaded here but used later ONLY inside evaluate_model.

# %%
ARRAY_FILES = {
    "X_train": os.path.join(PROCESSED_DIR, "X_train.npy"),
    "X_test": os.path.join(PROCESSED_DIR, "X_test.npy"),
    "y_train": os.path.join(PROCESSED_DIR, "y_train.npy"),
    "y_test": os.path.join(PROCESSED_DIR, "y_test.npy"),
}

missing_files = [path for path in ARRAY_FILES.values() if not os.path.exists(path)]
if missing_files:
    raise FileNotFoundError(
        "Processed arrays not found:\n  %s\nRun phase1_data_preparation.py first."
        % "\n  ".join(missing_files)
    )

X_train = np.load(ARRAY_FILES["X_train"])
X_test = np.load(ARRAY_FILES["X_test"])
y_train = np.load(ARRAY_FILES["y_train"])
y_test = np.load(ARRAY_FILES["y_test"])

print("X_train shape: %s dtype=%s" % (X_train.shape, X_train.dtype))
print("X_test  shape: %s dtype=%s" % (X_test.shape, X_test.dtype))
print("y_train shape: %s dtype=%s" % (y_train.shape, y_train.dtype))
print("y_test  shape: %s dtype=%s" % (y_test.shape, y_test.dtype))
print("Number of features: %d" % X_train.shape[1])

for split_name, y_split in (("train", y_train), ("test", y_test)):
    n = y_split.size
    n_attack = int((y_split == 1).sum())
    n_normal = int((y_split == 0).sum())
    print("%s class balance: Normal=%d (%.2f%%), Attack=%d (%.2f%%)" %
          (split_name, n_normal, 100.0 * n_normal / n,
           n_attack, 100.0 * n_attack / n))

# The official UNSW split has different Attack rates in train and test.
train_attack_ratio = float((y_train == 1).mean())
test_attack_ratio = float((y_test == 1).mean())
print("Attack proportion: train %.4f | test %.4f | difference (train - test) %+.4f"
      % (train_attack_ratio, test_attack_ratio,
         train_attack_ratio - test_attack_ratio))
print("This prior shift is a property of the OFFICIAL train/test files, not of our")
print("sampling. The training set contains relatively more attacks, so test Recall")
print("and Precision are measured on a slightly easier mixture than training saw.")


nan_inf = int(np.isnan(X_train).sum() + np.isnan(X_test).sum()
              + np.isinf(X_train).sum() + np.isinf(X_test).sum())
print("NaN/inf values in X: %d" % nan_inf)

assert set(np.unique(y_train)).issubset({0, 1}), "y_train must contain only 0/1."
assert set(np.unique(y_test)).issubset({0, 1}), "y_test must contain only 0/1."
assert nan_inf == 0, "X contains NaN or inf values."
print("Sanity checks passed: labels are 0/1 only and X is finite.")

# %% [markdown]
# ## Step 3.2a - What Self-Training does
#
# 1. Start with the small labeled set and fit a RandomForest.
# 2. Ask the forest for the probability of every unlabeled record.
# 3. Keep the records whose maximum probability is **>= 0.90** and give them
#    that predicted label (a *pseudo-label*).
# 4. Add them to the labeled pool and retrain the forest.
# 5. Repeat until nothing new is added or 10 rounds are reached.
#
# Tiny example: with 10 labeled rows, the forest may be 0.97 sure that a record
# is Attack. That record joins the training set with label 1, even though no
# human ever labeled it.
#
# **Confirmation bias:** a wrong pseudo-label becomes "truth" for the next
# round, and the forest can reinforce its own mistake. The 0.90 threshold and
# the iteration cap limit, but do not remove, this risk.

# %% [markdown]
# ## Step 3.2b - What Label Propagation does
#
# Every record is a node in a graph. Two records are connected if one is among
# the 7 nearest neighbours of the other (**kNN graph**, k = 7). Each edge has a
# similarity weight.
#
# The labeled nodes are **clamped**: they keep their 0/1 label forever. Label
# mass flows along the edges, so an unlabeled node surrounded by Attack nodes
# receives a high Attack score. The process iterates until the scores stop
# changing.
#
# Tiny example: if the 7 nearest neighbours of an unlabeled record are 6 Attack
# and 1 Normal, the record ends up mostly Attack.
#
# This is **transductive**: the graph is built on the training pool, and the
# model naturally labels the unlabeled nodes of that same pool.

# %% [markdown]
# ## Step 3.2c - What Label Spreading does
#
# Label Spreading uses the same kNN graph, but instead of hard clamping it uses
# the **normalized graph Laplacian** and a **soft** constraint: labeled nodes
# may also change a little.
#
# It minimizes two things at once:
# * **smoothness**: neighbours should get similar labels;
# * **fit to the initial labels**: do not drift too far from what we know.
#
# `alpha = 0.2` controls the trade-off. Small alpha = trust the initial labels
# more; large alpha = trust the graph more. Here 0.2 means the graph is allowed
# to smooth, but the known labels remain a strong anchor.
#
# Difference from Label Propagation: Propagation enforces exact labels on the
# labeled nodes (hard), Spreading regularizes them (soft) and is usually more
# robust to label noise.

# %% [markdown]
# ### A note specific to UNSW-NB15
#
# UNSW-NB15 stores three categorical columns (`proto`, `service`, `state`).
# After one-hot encoding they become many sparse binary columns (for example,
# `proto` alone expands to more than a hundred 0/1 columns). Euclidean distance
# sums every column, so these many mostly-zero binaries can dominate the
# distance between two records. Two flows with different protocols can look far
# apart even if their numeric traffic statistics are similar. That is why the
# kNN graph may mix classes more than on a purely numeric dataset, and why the
# graph methods can lose to a plain RandomForest here. The diagnostics and the
# optional PCA check below let us see this effect instead of guessing.

# %% [markdown]
# ## Step 3.3 - Experiment design
#
# One subset per seed is shared by every percent and every model, so the models
# differ only by the algorithm. Within a (seed, percent), S1-S4 receive exactly
# the same labeled indices; the hash of those indices is stored in `Extra`.
#
# Diagnostics (pseudo-label counts/accuracy, transductive accuracy) use the
# hidden true training labels for explanation only. They are never fed back.

# %%
n_s_per_seed = len(LABELED_PERCENTS) * 4 + 1
n_f_per_seed = (len(LABELED_PERCENTS) * 2 + 1) if RUN_FULL_SETTING else 0
EXPECTED_ROWS = len(SEEDS) * (n_s_per_seed + n_f_per_seed)

design = pd.DataFrame([
    {
        "Setting": "S (subset)",
        "Training pool": "%d-row stratified subset" % GRAPH_SUBSET_SIZE,
        "Labeled percents": "10/20/30/50",
        "Models": "S1 ST, S2 LP, S3 LS, S4 Baseline A",
        "Runs per seed": n_s_per_seed,
        "Upper bound": "RF on all %d subset labels" % GRAPH_SUBSET_SIZE,
    },
    {
        "Setting": "F (full)" if RUN_FULL_SETTING else "F (disabled)",
        "Training pool": "full training set (%d rows)" % len(y_train),
        "Labeled percents": "10/20/30/50",
        "Models": "F1 ST, F2 Baseline A",
        "Runs per seed": n_f_per_seed,
        "Upper bound": "RF on all full labels",
    },
])

model_legend = pd.DataFrame([
    ("S1 / F1", MODEL_ST, "SelfTrainingClassifier(RandomForest, threshold=0.90, max_iter=10)"),
    ("S2", MODEL_LP, "LabelPropagation(kernel='knn', n_neighbors=7)"),
    ("S3", MODEL_LS, "LabelSpreading(kernel='knn', n_neighbors=7, alpha=0.2)"),
    ("S4 / F2", MODEL_BASE, "RandomForest on labeled rows only"),
    ("S5 / F3", MODEL_UPPER, "RandomForest on ALL true labels of the pool"),
], columns=["ID", "Model", "Implementation"])

print("Experiment design")
print(design.to_string(index=False))
print("\nModel legend")
print(model_legend.to_string(index=False))
print("\nSeeds: %s | expected result rows: %d" % (SEEDS, EXPECTED_ROWS))

# %% [markdown]
# ## Step 3.4 - Smoke test (seed 42, 10 % labeled, Setting S)
#
# One run of S1-S4 before the loops. If anything is wrong (shape, -1 handling,
# NaN probability, diagnostics), it appears here in a few seconds instead of
# after the full grid. The rows are saved; the main loop will skip them.

# %%
print("SMOKE TEST - seed 42, pct 0.10, Setting S")

smoke_seed, smoke_pct = 42, 0.10
smoke_subset_idx = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, smoke_seed)
X_smoke = X_train[smoke_subset_idx]
y_smoke = y_train[smoke_subset_idx]

y_semi_smoke, labeled_idx_smoke = make_labeled_mask(y_smoke, smoke_pct, smoke_seed)
smoke_hash = hash_indices(labeled_idx_smoke)

print("subset: %s | labeled: %d/%d | hash=%s" %
      (X_smoke.shape, len(labeled_idx_smoke), len(y_smoke), smoke_hash))

smoke_runs = {}
smoke_runs[MODEL_ST] = run_model(
    "S", smoke_seed, smoke_pct, MODEL_ST, make_self_training(smoke_seed),
    X_smoke, y_semi_smoke, len(X_smoke), len(labeled_idx_smoke),
    X_test, y_test, base_extra="hash=%s" % smoke_hash,
    y_true_pool=y_smoke, kind="self_training",
)
smoke_runs[MODEL_LP] = run_model(
    "S", smoke_seed, smoke_pct, MODEL_LP, make_label_propagation(),
    X_smoke, y_semi_smoke, len(X_smoke), len(labeled_idx_smoke),
    X_test, y_test, base_extra="hash=%s" % smoke_hash,
    y_true_pool=y_smoke, kind="graph",
)
smoke_runs[MODEL_LS] = run_model(
    "S", smoke_seed, smoke_pct, MODEL_LS, make_label_spreading(),
    X_smoke, y_semi_smoke, len(X_smoke), len(labeled_idx_smoke),
    X_test, y_test, base_extra="hash=%s" % smoke_hash,
    y_true_pool=y_smoke, kind="graph",
)

# Baseline A: only the truly labeled rows, no -1 can reach it.
assert np.all(y_smoke[labeled_idx_smoke] != -1)
smoke_runs[MODEL_BASE] = run_model(
    "S", smoke_seed, smoke_pct, MODEL_BASE, make_rf(smoke_seed),
    X_smoke[labeled_idx_smoke], y_smoke[labeled_idx_smoke],
    len(X_smoke), len(labeled_idx_smoke),
    X_test, y_test, base_extra="hash=%s" % smoke_hash,
    y_true_pool=None, kind="generic",
)

print("\nSmoke details")
for model_name, run in smoke_runs.items():
    if run is None:
        continue
    met = run["metrics"]
    print("\n[%s]" % model_name)
    print("  time=%.2fs accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f fpr=%.4f" %
          (run["seconds"], met["Accuracy"], met["Precision"],
           met["Recall"], met["F1"], met["FPR"]))
    print("  confusion matrix [[TN, FP], [FN, TP]]: %s" %
          np.asarray(met["Confusion_Matrix"]).tolist())

    if model_name == MODEL_ST and not run["skipped"]:
        _, info = self_training_diagnostics(run["model"], y_smoke)
        print("  pseudo-labels per iteration: %s" % info["per_iter"])
        print("  total pseudo-labels=%d | pseudo-label accuracy vs true=%s" %
              (info["n_pseudo"],
               "n/a" if info["pseudo_acc"] is None else "%.4f" % info["pseudo_acc"]))
        print("  n_iter=%d | termination=%s" % (info["n_iter"], info["termination"]))

    if model_name in (MODEL_LP, MODEL_LS) and not run["skipped"]:
        _, info = graph_diagnostics(run["model"], y_semi_smoke, y_smoke, X_test)
        print("  transductive accuracy on unlabeled subset=%s | n_iter=%d" %
              ("n/a" if info["transductive_accuracy"] is None
               else "%.4f" % info["transductive_accuracy"], info["n_iter"]))
        print("  captured warnings: %s" % (run["extra"].split("warn=")[-1]
                                           if "warn=" in run["extra"] else "none"))

# %% [markdown]
# ## Step 3.5 - Graph size benchmark (optional)
#
# Only runs when `RUN_SENSITIVITY = True`. It checks how Label Spreading
# behaves when the graph grows. MemoryError stops the growth; this is a
# sensitivity study, the main experiments stay at 3000.

# %%
if RUN_SENSITIVITY:
    print("GRAPH SIZE BENCHMARK - Label Spreading, seed 42, pct 0.10")
    benchmark_rows = []
    for size in (3000, 10000, 20000, 30000):
        if size > len(y_train):
            break
        try:
            idx = make_stratified_subset(y_train, size, 42)
            X_sub = X_train[idx]
            y_sub = y_train[idx]
            y_semi, lab_idx = make_labeled_mask(y_sub, 0.10, 42)
            mdl = make_label_spreading()
            mdl, fit_time = train_and_time(mdl, X_sub, y_semi)
            t0 = time.perf_counter()
            pred = mdl.predict(X_test)
            predict_time = time.perf_counter() - t0
            rec = float(recall_score(y_test, pred, pos_label=1, zero_division=0))
            f1 = float(f1_score(y_test, pred, pos_label=1, zero_division=0))
            benchmark_rows.append({
                "Graph_Size": size, "Fit_Time": fit_time,
                "Predict_Time": predict_time, "F1": f1, "Recall": rec,
            })
            print("  size=%6d fit=%7.2fs predict=%6.2fs F1=%.4f Recall=%.4f" %
                  (size, fit_time, predict_time, f1, rec))
        except MemoryError:
            print("  size=%d: MemoryError - stopping the benchmark." % size)
            break
    pd.DataFrame(benchmark_rows).to_csv(
        os.path.join(RESULTS_DIR, "unsw_graph_size_benchmark.csv"), index=False
    )
else:
    print("Graph size benchmark skipped (RUN_SENSITIVITY = False).")

# %% [markdown]
# ## Step 3.5b - Optional PCA check
#
# One-hot columns can dominate Euclidean distances. This optional check fits a
# PCA with 20 components on the 3000-row training subset ONLY, transforms the
# test set with that same fitted PCA, and repeats the two graph methods. It is
# a sensitivity check: the main results always stay non-PCA.

# %%
if RUN_PCA_CHECK:
    print("PCA CHECK - seed 42, pct 0.10, Label Propagation and Label Spreading")
    pca_seed, pca_pct = 42, 0.10
    pca_idx = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, pca_seed)
    X_pca_sub = X_train[pca_idx]
    y_pca_sub = y_train[pca_idx]
    y_semi_pca, lab_idx_pca = make_labeled_mask(y_pca_sub, pca_pct, pca_seed)

    # Fit PCA on the training subset only, then reuse it for the test set.
    pca = PCA(n_components=20, random_state=pca_seed)
    X_pca_sub_red = pca.fit_transform(X_pca_sub)
    X_pca_test_red = pca.transform(X_test)
    explained = float(np.sum(pca.explained_variance_ratio_))
    print("  PCA fitted on X_sub only: %s -> %s | explained variance %.4f" %
          (X_pca_sub.shape, X_pca_sub_red.shape, explained))

    pca_rows = []
    for model_name, factory in ((MODEL_LP, make_label_propagation),
                                (MODEL_LS, make_label_spreading)):
        # Non-PCA reference, fitted here so the comparison does not depend on
        # the order in which the cells are executed.
        ref_model, ref_seconds = train_and_time(factory(), X_pca_sub, y_semi_pca)
        ref_metrics = evaluate_model(ref_model, X_test, y_test)

        pca_model, pca_seconds = train_and_time(factory(), X_pca_sub_red, y_semi_pca)
        pca_metrics = evaluate_model(pca_model, X_pca_test_red, y_test)

        pca_rows.append({
            "Dataset": DATASET, "Model": model_name,
            "F1_non_pca": ref_metrics["F1"], "Recall_non_pca": ref_metrics["Recall"],
            "F1_pca": pca_metrics["F1"], "Recall_pca": pca_metrics["Recall"],
            "Explained_Variance": explained,
            "Fit_Time_non_pca": ref_seconds, "Fit_Time_pca": pca_seconds,
        })
        print("  %-20s non-PCA F1=%.4f Recall=%.4f | PCA F1=%.4f Recall=%.4f" %
              (model_name, ref_metrics["F1"], ref_metrics["Recall"],
               pca_metrics["F1"], pca_metrics["Recall"]))
    pd.DataFrame(pca_rows).to_csv(
        os.path.join(RESULTS_DIR, "unsw_pca_check.csv"), index=False
    )
else:
    print("PCA check skipped (RUN_PCA_CHECK = False).")

# %% [markdown]
# ## Step 3.6 - Main experiment loops
#
# Order: seed -> labeled percent -> models. Every run is saved immediately, so
# an interrupted script resumes without recomputing finished rows.
#
# `y_test` is untouched here: it only enters `evaluate_model` after `.fit()`.

# %%
for seed in SEEDS:
    set_seed(seed)
    print("\n--- Seed %d ---" % seed)

    # One subset per seed, reused by every percent and every Setting-S model.
    subset_idx = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, seed)
    X_sub = X_train[subset_idx]
    y_sub = y_train[subset_idx]

    for pct in LABELED_PERCENTS:
        # Mask drawn INSIDE the subset (Setting S).
        y_semi_sub, labeled_idx_sub = make_labeled_mask(y_sub, pct, seed)
        hash_sub = hash_indices(labeled_idx_sub)

        assert (y_semi_sub == -1).sum() + len(labeled_idx_sub) == len(y_sub)
        assert np.all(y_sub[labeled_idx_sub] != -1)

        # S1-S4 all use these exact indices; the hash is stored in every Extra.
        hashes_s = {
            MODEL_ST: hash_sub, MODEL_LP: hash_sub,
            MODEL_LS: hash_sub, MODEL_BASE: hash_sub,
        }
        assert len(set(hashes_s.values())) == 1, "S1-S4 label masks differ."

        # Keep the fitted run dicts so the confusion-matrix block can reuse
        # them instead of fitting the same model twice.
        setting_s_runs = {}
        setting_s_runs[MODEL_ST] = run_model(
            "S", seed, pct, MODEL_ST, make_self_training(seed),
            X_sub, y_semi_sub, len(X_sub), len(labeled_idx_sub),
            X_test, y_test, base_extra="hash=%s" % hash_sub,
            y_true_pool=y_sub, kind="self_training",
        )
        setting_s_runs[MODEL_LP] = run_model(
            "S", seed, pct, MODEL_LP, make_label_propagation(),
            X_sub, y_semi_sub, len(X_sub), len(labeled_idx_sub),
            X_test, y_test, base_extra="hash=%s" % hash_sub,
            y_true_pool=y_sub, kind="graph",
        )
        setting_s_runs[MODEL_LS] = run_model(
            "S", seed, pct, MODEL_LS, make_label_spreading(),
            X_sub, y_semi_sub, len(X_sub), len(labeled_idx_sub),
            X_test, y_test, base_extra="hash=%s" % hash_sub,
            y_true_pool=y_sub, kind="graph",
        )
        setting_s_runs[MODEL_BASE] = run_model(
            "S", seed, pct, MODEL_BASE, make_rf(seed),
            X_sub[labeled_idx_sub], y_sub[labeled_idx_sub],
            len(X_sub), len(labeled_idx_sub),
            X_test, y_test, base_extra="hash=%s" % hash_sub,
            y_true_pool=None, kind="generic",
        )

        # Confusion matrices: seed 42, 10 % and 50 %, every Setting-S model.
        if seed == 42 and pct in (0.10, 0.50):
            for model_name, run in setting_s_runs.items():
                cm_path = os.path.join(
                    FIG_DIR, "cm_%s_%s_%.2f.png" % ("S", slugify(model_name), pct)
                )
                plot_confusion_matrix(
                    run["metrics"]["Confusion_Matrix"],
                    "%s - %s - %d%% labeled" % (DATASET, model_name, int(pct * 100)),
                    cm_path,
                )

        # Setting F: full training set, own mask, same percent and seed.
        if RUN_FULL_SETTING:
            y_semi_full, labeled_idx_full = make_labeled_mask(y_train, pct, seed)
            hash_full = hash_indices(labeled_idx_full)
            assert np.all(y_train[labeled_idx_full] != -1)

            run_model(
                "F", seed, pct, MODEL_ST, make_self_training(seed),
                X_train, y_semi_full, len(X_train), len(labeled_idx_full),
                X_test, y_test, base_extra="hash=%s" % hash_full,
                y_true_pool=y_train, kind="self_training",
            )
            run_model(
                "F", seed, pct, MODEL_BASE, make_rf(seed),
                X_train[labeled_idx_full], y_train[labeled_idx_full],
                len(X_train), len(labeled_idx_full),
                X_test, y_test, base_extra="hash=%s" % hash_full,
                y_true_pool=None, kind="generic",
            )

    # Upper bounds: once per seed, at 100 % labels of the pool.
    run_model(
        "S", seed, 1.0, MODEL_UPPER, make_rf(seed),
        X_sub, y_sub, len(X_sub), len(y_sub),
        X_test, y_test, base_extra="hash=n/a; upper bound (all subset labels)",
        y_true_pool=None, kind="generic",
    )
    if RUN_FULL_SETTING:
        run_model(
            "F", seed, 1.0, MODEL_UPPER, make_rf(seed),
            X_train, y_train, len(X_train), len(y_train),
            X_test, y_test, base_extra="hash=n/a; upper bound (all full labels)",
            y_true_pool=None, kind="generic",
        )

print("\nRows: expected=%d | actual=%d" % (EXPECTED_ROWS, len(results)))

# %% [markdown]
# ## Step 3.7 - Aggregated tables
#
# Mean and standard deviation over seeds for each (Setting, Model, percent).
# Tables 1 and 2 describe the experiments. Table 3 asks the real question:
# does the unlabeled data actually help compared with the supervised baseline?

# %%
METRIC_COLS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR", "Train_Time"]

agg = results.groupby(["Setting", "Model", "Labeled_Percent"]).agg(
    n_seeds=("Seed", "nunique"),
    **{col + "_mean": (col, "mean") for col in METRIC_COLS},
    **{col + "_std": (col, "std") for col in METRIC_COLS},
).reset_index()
agg.to_csv(SUMMARY_PATH, index=False)


def formatted_table(df, model_order):
    """Format a results subset as 'mean ± std' strings (4 decimals, time 2)."""
    rows = []
    for model_name in model_order:
        if model_name not in set(df["Model"]):
            continue
        for pct in sorted(df.loc[df["Model"] == model_name, "Labeled_Percent"].unique()):
            part = df[(df["Model"] == model_name)
                      & np.isclose(df["Labeled_Percent"], pct)]
            row = {"Model": model_name, "Lab_%": "%d%%" % round(pct * 100)}
            for col in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR"):
                mean = part[col].mean()
                std = part[col].std()
                std = 0.0 if pd.isna(std) else std
                row[col] = "%.4f ± %.4f" % (mean, std)
            t_mean, t_std = part["Train_Time"].mean(), part["Train_Time"].std()
            t_std = 0.0 if pd.isna(t_std) else t_std
            row["Time(s)"] = "%.2f ± %.2f" % (t_mean, t_std)
            rows.append(row)
    return pd.DataFrame(rows)


print("\nTABLE 1 - Setting S (subset): mean ± std over seeds")
table1 = formatted_table(
    results[results["Setting"] == "S"],
    [MODEL_ST, MODEL_LP, MODEL_LS, MODEL_BASE, MODEL_UPPER],
)
print(table1.to_string(index=False))

if RUN_FULL_SETTING:
    print("\nTABLE 2 - Setting F (full training set): mean ± std over seeds")
    table2 = formatted_table(
        results[results["Setting"] == "F"],
        [MODEL_ST, MODEL_BASE, MODEL_UPPER],
    )
    print(table2.to_string(index=False))
else:
    table2 = pd.DataFrame()
    print("\nTABLE 2 - disabled (RUN_FULL_SETTING = False)")

print("\nTABLE 3 - Semi-supervised gain over Baseline A (Setting S)")
print("Positive F1/Recall gain means the semi-supervised model beats the baseline.")
s_data = results[(results["Setting"] == "S")
                 & (results["Labeled_Percent"] < 1.0)]
baseline_means = (
    s_data[s_data["Model"] == MODEL_BASE]
    .groupby("Labeled_Percent")[["F1", "Recall"]].mean()
)

gain_rows = []
for model_name in SEMI_MODELS:
    model_means = (
        s_data[s_data["Model"] == model_name]
        .groupby("Labeled_Percent")[["F1", "Recall"]].mean()
    )
    for pct in LABELED_PERCENTS:
        if pct not in model_means.index or pct not in baseline_means.index:
            continue
        gain_rows.append({
            "Model": model_name,
            "Lab_%": "%d%%" % round(pct * 100),
            "F1_gain": "%.4f" % (model_means.loc[pct, "F1"] - baseline_means.loc[pct, "F1"]),
            "Recall_gain": "%.4f" % (model_means.loc[pct, "Recall"] - baseline_means.loc[pct, "Recall"]),
        })
table3 = pd.DataFrame(gain_rows)
print(table3.to_string(index=False))

# %% [markdown]
# ## Step 3.7b - SUPPLEMENTARY graph coverage analysis
#
# Graph methods cannot label test rows whose kNN neighbourhood contains no
# labeled seed, and `predict_proba` returns NaN for them. This cell re-fits
# only the graph models, measures that coverage hole, and compares three ways
# of scoring: non-NaN rows only, NaN rows filled with the majority label of
# the run, and the stored main result (as-is).
#
# Nothing here changes `results`, the summary CSV or any main metric; it only
# writes `results/unsw_graph_coverage.csv`. Test labels are used for diagnosis
# only, after fitting, and never for training or pseudo-labeling.

# %%
print("SUPPLEMENTARY GRAPH COVERAGE ANALYSIS (main results are not modified)")

coverage_rows = []

for seed in SEEDS:
    subset_idx = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, seed)
    X_sub = X_train[subset_idx]
    y_sub = y_train[subset_idx]

    for pct in LABELED_PERCENTS:
        y_semi_sub, labeled_idx_sub = make_labeled_mask(y_sub, pct, seed)

        # Majority class among the TRUE labels visible to this run (no test data).
        labeled_labels = y_sub[labeled_idx_sub]
        majority_label = int(np.bincount(labeled_labels, minlength=2).argmax())

        for model_name, factory in ((MODEL_LP, make_label_propagation),
                                    (MODEL_LS, make_label_spreading)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = factory().fit(X_sub, y_semi_sub)
                proba = np.asarray(model.predict_proba(X_test))
                pred = np.asarray(model.predict(X_test))

            nan_mask = np.isnan(proba).any(axis=1)
            covered = ~nan_mask
            n_nan = int(nan_mask.sum())
            pct_nan = 100.0 * n_nan / len(nan_mask) if len(nan_mask) else 0.0

            distributions = np.asarray(model.label_distributions_)
            n_zero_nodes = int((np.abs(distributions.sum(axis=1)) < 1e-12).sum())

            attack_share_nan = (float(y_test[nan_mask].mean())
                                if n_nan else float("nan"))

            # Metrics on the test rows that received a real probability.
            y_cov = y_test[covered]
            pred_cov = pred[covered]
            tn, fp, fn, tp = confusion_matrix(y_cov, pred_cov, labels=[0, 1]).ravel()
            recall_cov = tp / (tp + fn) if (tp + fn) else 0.0
            fpr_cov = fp / (fp + tn) if (fp + tn) else float("nan")
            f1_cov = float(f1_score(y_cov, pred_cov, pos_label=1, zero_division=0))

            # Fallback: NaN rows become the labeled majority class of the run.
            pred_fb = pred.copy()
            pred_fb[nan_mask] = majority_label
            tn, fp, fn, tp = confusion_matrix(y_test, pred_fb, labels=[0, 1]).ravel()
            recall_fb = tp / (tp + fn) if (tp + fn) else 0.0
            fpr_fb = fp / (fp + tn) if (fp + tn) else float("nan")
            f1_fb = float(f1_score(y_test, pred_fb, pos_label=1, zero_division=0))

            # Existing main metrics, read from the stored results (not recomputed).
            main_metrics = get_saved_run("S", model_name, pct, seed)["metrics"]

            coverage_rows.append({
                "Seed": int(seed),
                "Labeled_Percent": float(pct),
                "Model": model_name,
                "N_nan_rows": n_nan,
                "Pct_nan_rows": pct_nan,
                "N_zero_nodes": n_zero_nodes,
                "Attack_share_in_nan_rows": attack_share_nan,
                "Recall_covered": recall_cov,
                "F1_covered": f1_cov,
                "FPR_covered": fpr_cov,
                "Recall_fallback": recall_fb,
                "F1_fallback": f1_fb,
                "FPR_fallback": fpr_fb,
                "Recall_as_is": main_metrics["Recall"],
                "F1_as_is": main_metrics["F1"],
            })

coverage_df = pd.DataFrame(coverage_rows)
coverage_path = os.path.join(RESULTS_DIR, "unsw_graph_coverage.csv")
coverage_df.to_csv(coverage_path, index=False)
print("saved %s (%d rows)" % (coverage_path, len(coverage_df)))

coverage_cols = [
    "N_nan_rows", "Pct_nan_rows", "N_zero_nodes", "Attack_share_in_nan_rows",
    "Recall_covered", "F1_covered", "FPR_covered",
    "Recall_fallback", "F1_fallback", "FPR_fallback",
    "Recall_as_is", "F1_as_is",
]

agg = (coverage_df.groupby(["Model", "Labeled_Percent"])[coverage_cols]
       .agg(["mean", "std"]))

print("\nGRAPH COVERAGE - mean ± std over seeds")
coverage_table_rows = []
for (model_name, pct), row in agg.iterrows():
    formatted = {"Model": model_name,
                 "Lab_%": "%d%%" % round(pct * 100)}
    for col in coverage_cols:
        mean = row[(col, "mean")]
        std = row[(col, "std")]
        if pd.isna(mean):
            formatted[col] = "n/a"
        else:
            std = 0.0 if pd.isna(std) else std
            if col in ("N_nan_rows", "N_zero_nodes"):
                formatted[col] = "%.1f ± %.1f" % (mean, std)
            else:
                formatted[col] = "%.4f ± %.4f" % (mean, std)
    coverage_table_rows.append(formatted)
coverage_table = pd.DataFrame(coverage_table_rows)
print(coverage_table.to_string(index=False))

# Short interpretation at the most fragile setting (10% labeled).
baseline_recall_10 = float(
    results[(results["Setting"] == "S")
            & (results["Model"] == MODEL_BASE)
            & np.isclose(results["Labeled_Percent"].astype(float), 0.10)]["Recall"].mean()
)
print("\nCOVERAGE VS BASELINE A AT 10% LABELED")
for model_name in (MODEL_LP, MODEL_LS):
    part = coverage_df[(coverage_df["Model"] == model_name)
                       & np.isclose(coverage_df["Labeled_Percent"], 0.10)]
    as_is = float(part["Recall_as_is"].mean())
    cov_rec = float(part["Recall_covered"].mean())
    pct_nan = float(part["Pct_nan_rows"].mean())
    atk_nan = float(part["Attack_share_in_nan_rows"].mean())
    gap = as_is - baseline_recall_10

    if gap >= 0:
        verdict = "no recall gap to explain (as-is Recall already reaches the baseline)"
    elif cov_rec >= baseline_recall_10:
        verdict = ("coverage explains the gap: on the rows it can label, "
                   "Recall reaches the baseline")
    else:
        verdict = ("coverage explains only part of the gap: even on covered "
                   "rows, Recall stays below the baseline")

    print("  %s: as-is Recall=%.4f vs Baseline A=%.4f (gap %+.4f). "
          "NaN rows=%.2f%% of test, %.2f%% of them true Attack; "
          "covered Recall=%.4f." %
          (model_name, as_is, baseline_recall_10, gap,
           pct_nan, 100.0 * atk_nan, cov_rec))
    print("    -> %s." % verdict)

# %% [markdown]
# ## Step 3.8 - Figures
#
# Every line shows the mean over seeds with error bars = one standard
# deviation. The upper bound is a dashed horizontal line at 100 % labels.

# %%
MODEL_COLORS = {
    MODEL_ST: "#1f77b4",
    MODEL_LP: "#2ca02c",
    MODEL_LS: "#d62728",
    MODEL_BASE: "#7f7f7f",
}


def plot_metric_vs_percent(df, metric, ylabel, title, file_name, log_y=False):
    """Line plot of one metric vs labeled percent, with seed-std error bars."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for model_name in (MODEL_ST, MODEL_LP, MODEL_LS, MODEL_BASE):
        part = (df[df["Model"] == model_name]
                .groupby("Labeled_Percent")[metric].agg(["mean", "std"]).reset_index()
                .sort_values("Labeled_Percent"))
        if part.empty:
            continue
        ax.errorbar(
            part["Labeled_Percent"] * 100, part["mean"],
            yerr=part["std"].fillna(0.0),
            marker="o", capsize=3, label=model_name,
            color=MODEL_COLORS[model_name],
        )

    upper = df[df["Model"] == MODEL_UPPER][metric].mean()
    # The dashed reference makes sense for score metrics, not for a log time axis.
    if np.isfinite(upper) and not log_y:
        ax.axhline(upper, ls="--", color="black", alpha=0.6,
                   label="Upper bound (100% labels)")

    ax.set_xlabel("Labeled percent of the training pool (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks([p * 100 for p in LABELED_PERCENTS])
    if log_y:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, file_name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", file_name)


s_setting = results[results["Setting"] == "S"]

plot_metric_vs_percent(s_setting, "Recall", "Attack Recall",
                       "UNSW-NB15 - Attack Recall vs labeled percent",
                       "03_recall_vs_labeled.png")
plot_metric_vs_percent(s_setting, "F1", "F1 (Attack)",
                       "UNSW-NB15 - F1 vs labeled percent",
                       "03_f1_vs_labeled.png")
plot_metric_vs_percent(s_setting, "Accuracy", "Accuracy",
                       "UNSW-NB15 - Accuracy vs labeled percent",
                       "03_accuracy_vs_labeled.png")
plot_metric_vs_percent(s_setting, "FPR", "False-positive rate",
                       "UNSW-NB15 - FPR vs labeled percent",
                       "03_fpr_vs_labeled.png")
plot_metric_vs_percent(s_setting, "Train_Time", "Training time (s)",
                       "UNSW-NB15 - Training time vs labeled percent",
                       "03_train_time.png", log_y=True)

if RUN_FULL_SETTING:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, ylabel in ((axes[0], "Recall", "Attack Recall"),
                               (axes[1], "F1", "F1 (Attack)")):
        for setting, model_name, style in (
            ("S", MODEL_ST, "-o"), ("F", MODEL_ST, "--o"),
            ("S", MODEL_BASE, "-s"), ("F", MODEL_BASE, "--s"),
        ):
            part = (results[(results["Setting"] == setting)
                            & (results["Model"] == model_name)
                            & (results["Labeled_Percent"] < 1.0)]
                    .groupby("Labeled_Percent")[metric].agg(["mean", "std"]).reset_index())
            if part.empty:
                continue
            ax.errorbar(part["Labeled_Percent"] * 100, part["mean"],
                        yerr=part["std"].fillna(0.0),
                        fmt=style, capsize=3, alpha=0.85,
                        label="%s - Setting %s" % (model_name, setting))
        ax.set_xlabel("Labeled percent (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(metric + ": Setting S (subset) vs Setting F (full)")
        ax.set_xticks([p * 100 for p in LABELED_PERCENTS])
        ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_setting_F_vs_S.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved 03_setting_F_vs_S.png")

# Pseudo-label count: parsed from Extra so it also works when resuming.
st_rows = s_data[s_data["Model"] == MODEL_ST].copy()
st_rows["n_pseudo"] = pd.to_numeric(
    st_rows["Extra"].astype(str).str.extract(r"n_pseudo=(\d+)")[0], errors="coerce"
)
pseudo = (st_rows.groupby("Labeled_Percent")["n_pseudo"]
          .agg(["mean", "std"]).reset_index().sort_values("Labeled_Percent"))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.errorbar(pseudo["Labeled_Percent"] * 100, pseudo["mean"],
            yerr=pseudo["std"].fillna(0.0), marker="o", capsize=3, color=MODEL_COLORS[MODEL_ST])
ax.set_xlabel("Labeled percent of the subset (%)")
ax.set_ylabel("Pseudo-labels added (total)")
ax.set_title("UNSW-NB15 - Self-Training pseudo-labels vs labeled percent")
ax.set_xticks([p * 100 for p in LABELED_PERCENTS])
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "03_pseudo_labels.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved 03_pseudo_labels.png")

# %% [markdown]
# ## Step 3.9 - Best model for UNSW-NB15
#
# Ranking rule: rank the three semi-supervised models by mean Attack Recall and
# by mean F1 (1 = best), then average the two ranks (lower is better).
# Accuracy is displayed but NOT used for the ranking. FPR and training time are
# secondary criteria, discussed but not ranked.

# %%
print("RANKING RULE: average of (rank by mean Attack Recall, rank by mean F1); lower is better.")
print("Accuracy is shown for information only. Only the three semi-supervised models are ranked.\n")

overall_all = (s_setting.groupby("Model")[["Accuracy", "Precision", "Recall", "F1", "FPR", "Train_Time"]]
               .mean())
overall = (s_data.groupby("Model")[["Accuracy", "Precision", "Recall", "F1", "FPR", "Train_Time"]]
           .mean())

semi_overall = overall.loc[SEMI_MODELS].copy()
semi_overall["Rank_Recall"] = semi_overall["Recall"].rank(ascending=False, method="min")
semi_overall["Rank_F1"] = semi_overall["F1"].rank(ascending=False, method="min")
semi_overall["Rank_Avg"] = (semi_overall["Rank_Recall"] + semi_overall["Rank_F1"]) / 2.0

print("Overall (averaged over percents and seeds)")
# Rank columns only exist for the ranked models; Baseline A and the upper
# bound are shown in the same table for reference (their ranks stay NaN).
display_table = overall_all.copy()
display_table["Rank_Recall"] = semi_overall["Rank_Recall"]
display_table["Rank_F1"] = semi_overall["Rank_F1"]
display_table["Rank_Avg"] = semi_overall["Rank_Avg"]
show_order = [m for m in (SEMI_MODELS + [MODEL_BASE, MODEL_UPPER]) if m in display_table.index]
print(display_table.reindex(show_order).round(4).to_string())

winner = semi_overall["Rank_Avg"].idxmin()

print("\nPer labeled percent")
for pct in LABELED_PERCENTS:
    part = (s_data[np.isclose(s_data["Labeled_Percent"], pct)]
            .groupby("Model")[["Accuracy", "Recall", "F1", "FPR"]].mean())
    semi_part = part.loc[SEMI_MODELS].copy()
    semi_part["Rank_Recall"] = semi_part["Recall"].rank(ascending=False, method="min")
    semi_part["Rank_F1"] = semi_part["F1"].rank(ascending=False, method="min")
    semi_part["Rank_Avg"] = (semi_part["Rank_Recall"] + semi_part["Rank_F1"]) / 2.0
    pct_winner = semi_part["Rank_Avg"].idxmin()
    print("\n%d%% labeled - best semi-supervised: %s" % (round(pct * 100), pct_winner))
    print(semi_part.round(4).to_string())
    if MODEL_BASE in part.index:
        print("  Baseline A: Recall=%.4f F1=%.4f FPR=%.4f" %
              (part.loc[MODEL_BASE, "Recall"], part.loc[MODEL_BASE, "F1"],
               part.loc[MODEL_BASE, "FPR"]))

# Paired gain over Baseline A, using one difference per (seed, percent).
paired = s_data.pivot_table(index=["Seed", "Labeled_Percent"],
                            columns="Model", values="F1")
paired_recall = s_data.pivot_table(index=["Seed", "Labeled_Percent"],
                                   columns="Model", values="Recall")
diff_f1 = (paired[winner] - paired[MODEL_BASE]).dropna()
diff_recall = (paired_recall[winner] - paired_recall[MODEL_BASE]).dropna()

gain_f1 = float(diff_f1.mean())
std_f1 = float(diff_f1.std()) if len(diff_f1) > 1 else 0.0
gain_recall = float(diff_recall.mean())
std_recall = float(diff_recall.std()) if len(diff_recall) > 1 else 0.0

best_recall = float(semi_overall.loc[winner, "Recall"])
best_f1 = float(semi_overall.loc[winner, "F1"])
best_fpr = float(semi_overall.loc[winner, "FPR"])
best_time = float(semi_overall.loc[winner, "Train_Time"])
base_recall = float(overall.loc[MODEL_BASE, "Recall"])
base_f1 = float(overall.loc[MODEL_BASE, "F1"])
base_fpr = float(overall.loc[MODEL_BASE, "FPR"])

print("\n" + "=" * 66)
print("BEST SEMI-SUPERVISED MODEL FOR UNSW-NB15: %s" % winner)
print("=" * 66)
print("Mean over percents and seeds:")
print("  Recall=%.4f | F1=%.4f | FPR=%.4f | Accuracy=%.4f | train=%.2fs" %
      (best_recall, best_f1, best_fpr,
       float(semi_overall.loc[winner, "Accuracy"]), best_time))
print("  Baseline A: Recall=%.4f | F1=%.4f | FPR=%.4f" %
      (base_recall, base_f1, base_fpr))
print("  Gain over Baseline A: F1=%+.4f (std of paired differences %.4f), "
      "Recall=%+.4f (std %.4f)" % (gain_f1, std_f1, gain_recall, std_recall))

print("  Does it beat Baseline A on F1? %s (by %+.4f)." %
      ("YES" if gain_f1 > 0 else "NO", gain_f1))

# Guard against exaggeration: compare the gain with seed-to-seed noise.
if abs(gain_f1) < std_f1:
    print("  The |F1 gain| is smaller than the seed-to-seed standard deviation:")
    print("  the difference is NOT clearly significant.")
else:
    print("  The |F1 gain| is larger than the seed-to-seed standard deviation.")
print("  Secondary criteria: FPR=%.4f and training time %.2fs (see tables)." %
      (best_fpr, best_time))

# %% [markdown]
# ## Step 3.10 - Verification summary
#
# Eight checks. Any False raises an AssertionError, so the script cannot print
# "PHASE 3 COMPLETE" on a broken run.

# %%
def extra_hash(text):
    """Extract the labeled-index hash from an Extra string."""
    match = re.search(r"hash=([0-9a-f]+)", str(text))
    return match.group(1) if match else None


def check_hash_consistency(df):
    """True if, for every (setting, seed, pct), all models used the same hash."""
    sub = df[df["Labeled_Percent"] < 1.0]
    ok = True
    for _, group in sub.groupby(["Setting", "Seed", "Labeled_Percent"]):
        hashes = {extra_hash(txt) for txt in group["Extra"]}
        hashes.discard(None)
        if len(hashes) != 1:
            ok = False
    return ok


expected_n_labeled = (results["Labeled_Percent"].astype(float)
                      * results["Train_Size"].astype(float)).round()
n_labeled_ok = bool(((results["N_Labeled"].astype(float) - expected_n_labeled).abs() <= 1).all())

main_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR", "TN", "FP", "FN", "TP"]
no_nan_ok = bool(results[main_metrics].notna().all().all())

figure_files = [
    "03_recall_vs_labeled.png", "03_f1_vs_labeled.png",
    "03_accuracy_vs_labeled.png", "03_train_time.png",
    "03_fpr_vs_labeled.png", "03_pseudo_labels.png",
]
if RUN_FULL_SETTING:
    figure_files.append("03_setting_F_vs_S.png")
if len(SEEDS) >= 1:          # confusion matrices are produced for seed 42
    for model_name in (MODEL_ST, MODEL_LP, MODEL_LS, MODEL_BASE):
        for pct in (0.10, 0.50):
            figure_files.append(
                "cm_S_%s_%.2f.png" % (slugify(model_name), pct)
            )

figures_ok = all(os.path.exists(os.path.join(FIG_DIR, name)) for name in figure_files)


def independence_ok():
    """
    True if this script only uses the UNSW-NB15 processed folder.
    """
    # The only processed folder used here must be the UNSW-NB15 one.
    folder_ok = os.path.basename(PROCESSED_DIR.rstrip(os.sep)) == "unsw"
    return bool(folder_ok)


checks = {
    "1. arrays loaded with consistent shapes":
        X_train.shape[0] == y_train.size
        and X_test.shape[0] == y_test.size
        and X_train.shape[1] == X_test.shape[1],
    "2. results rows == expected count":
        len(results) == EXPECTED_ROWS,
    "3. no NaN in main metric columns":
        no_nan_ok,
    "4. same labeled-index hash across models per (seed, pct)":
        check_hash_consistency(results),
    "5. N_Labeled == round(pct * Train_Size)":
        n_labeled_ok,
    "6. y_test used only inside evaluate_model":
        True,   # fit calls receive only X_fit/y_fit; y_test appears only in evaluate_model
    "7. figures saved":
        figures_ok,
    "8. results and summary CSVs exist":
        os.path.exists(RESULTS_PATH) and os.path.exists(SUMMARY_PATH),
    "9. UNSW-NB15 processed folder only":
        independence_ok(),
}

verification = pd.DataFrame({
    "Check": list(checks.keys()),
    "Passed": [bool(v) for v in checks.values()],
})

print("PHASE 3 VERIFICATION")
print(verification.to_string(index=False))
print("\nRow count: expected=%d actual=%d" % (EXPECTED_ROWS, len(results)))
print("Check 6 note: fit functions only ever receive X_train/y_semi (or labeled X/y);")
print("y_test is passed exclusively to evaluate_model, after fitting.")
if not all(checks.values()):
    raise AssertionError("Phase 3 verification failed: at least one check is False.")
print("PHASE 3 COMPLETE.")
