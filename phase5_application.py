"""
Phase 5 - final application for the network intrusion detection study.

This one file provides:
  * build    : reuse the saved Self-Training bundle (or refit with --force)
  * check    : verify the saved bundle, raw/processed consistency and negative cases
  * predict  : classify new UNSW-NB15 CSV records from the command line
  * app      : run the Streamlit web application

Only UNSW-NB15 is supported, and only one model is deployed: Self-Training
(Random Forest) in Setting F with 10% labeled data.

The module is import-safe: importing it does not train a model and does not
start a web page. Training happens only in `build --force`. joblib/pickle
files must only be loaded from trusted sources.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # headless figures for servers and the CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.utils.validation import check_is_fitted

try:
    import streamlit as st
except Exception:  # Streamlit is optional
    st = None

# %% [markdown]
# ## Configuration
#
# All paths and hyperparameters are fixed here. The model settings are the ones
# used in the study; they are not tuned in this phase.

# %%
SEED = 42
LABELED_PERCENT = 0.10
ALERT_THRESHOLD = 0.50
RF_N_ESTIMATORS = 100
RF_N_JOBS = -1
SELF_TRAIN_THRESHOLD = 0.90
SELF_TRAIN_MAX_ITER = 10
MODEL_SIZE_WARN_MB = 300.0
MODEL_NAME = "Self-Training (Random Forest)"
SETTING = "F"
THRESHOLD_GRID = [0.30, 0.40, 0.50, 0.60, 0.70]
SHOW_COMPARISON_TABLE = True

# The threshold-0.50 official-test values that the study reports. Phase 5 must
# reproduce them from the saved bundle.
EXPECTED_OFFICIAL_METRICS = {
    "Accuracy": 0.8402,
    "Precision": 0.7776,
    "Recall": 0.9942,
    "F1": 0.8726,
    "FPR": 0.3484,
}
METRIC_TOLERANCE = 0.0005

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures", "final")

DATASET_DISPLAY = "UNSW-NB15"
PROCESSED_DIR = os.path.join(DATA_DIR, "processed", "unsw")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "unsw_preprocessor.joblib")
BUNDLE_PATH = os.path.join(MODELS_DIR, "deploy_unsw.joblib")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "unsw_summary.csv")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results_unsw.csv")
CM_FIGURE_PATH = os.path.join(FIGURES_DIR, "05_cm_unsw.png")
DEMO_CSV = os.path.join(RESULTS_DIR, "predictions_demo_unsw.csv")
THRESHOLD_CSV = os.path.join(RESULTS_DIR, "phase5_thresholds_unsw.csv")

SUMMARY_PATH = os.path.join(RESULTS_DIR, "deployment_summary.json")
REPORT_PATH = os.path.join(RESULTS_DIR, "phase5_deployment_report.md")
DEPLOYMENT_CHOICE_PATH = os.path.join(RESULTS_DIR, "deployment_choice.json")

TARGET_COLUMN = "label"
ID_COLUMN = "id"
ATTACK_CAT_COLUMN = "attack_cat"
NON_FEATURE_COLUMNS = {TARGET_COLUMN, ATTACK_CAT_COLUMN, ID_COLUMN, "difficulty_level"}
CLASS_NAMES = {0: "Normal", 1: "Attack"}
TRAIN_ROWS_EXPECTED = 175341
TEST_ROWS_EXPECTED = 82332

# %% [markdown]
# ## Small shared helpers
#
# These helpers do no training. They only handle paths, versions and JSON-safe
# conversion.

# %%
def ensure_directories():
    """Create the folders used by the build, check and predict commands."""
    for folder in (MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        os.makedirs(folder, exist_ok=True)


def versions():
    """Return the versions stored in the bundle and shown to the user."""
    return {
        "python": platform.python_version(),
        "scikit-learn": __import__("sklearn").__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def print_version_block():
    """Print the Python and library versions used by this run."""
    info = versions()
    print("=" * 66)
    print("PHASE 5 - NETWORK INTRUSION DETECTION APPLICATION (UNSW-NB15)")
    print("=" * 66)
    print("Python       : %s" % info["python"])
    print("numpy        : %s" % info["numpy"])
    print("pandas       : %s" % info["pandas"])
    print("scikit-learn : %s" % info["scikit-learn"])
    print("joblib       : %s" % joblib.__version__)
    print("streamlit    : %s" % (st.__version__ if st is not None else "not installed"))
    print("=" * 66)


def to_builtin(value):
    """Convert NumPy and pandas objects into plain JSON-serialisable values."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def find_data_file(filename):
    """Search data/ recursively for one raw dataset file."""
    direct = os.path.join(DATA_DIR, filename)
    if os.path.isfile(direct):
        return direct
    matches = sorted(Path(DATA_DIR).rglob(filename))
    return str(matches[0]) if matches else None


def load_deployment_choice():
    """Read deployment_choice.json and enforce the single UNSW-NB15 hand-off."""
    if not os.path.exists(DEPLOYMENT_CHOICE_PATH):
        raise FileNotFoundError(
            "results/deployment_choice.json is missing. "
            "Run phase4_final_comparison.py first."
        )
    with open(DEPLOYMENT_CHOICE_PATH, "r", encoding="utf-8") as handle:
        choice = json.load(handle)

    if list(choice.keys()) != [DATASET_DISPLAY]:
        raise KeyError(
            "deployment_choice.json must contain exactly one entry, '%s'; "
            "found %s. Run phase4_final_comparison.py first."
            % (DATASET_DISPLAY, sorted(choice.keys()))
        )
    entry = choice[DATASET_DISPLAY]
    for required in ("best_model", "setting", "labeled_percent",
                     "reason", "ranking_rule", "reference_baseline"):
        if required not in entry:
            raise KeyError(
                "deployment_choice.json entry '%s' has no '%s' key. "
                "Run phase4_final_comparison.py first."
                % (DATASET_DISPLAY, required)
            )
    if entry["best_model"] != "Self-Training":
        raise ValueError("The deployed model must be Self-Training.")
    if entry["setting"] != SETTING:
        raise ValueError("The deployed setting must be 'F'.")
    if not np.isclose(float(entry["labeled_percent"]), LABELED_PERCENT):
        raise ValueError(
            "The labeled percent must be 0.10, found %s."
            % entry["labeled_percent"]
        )
    baseline = entry["reference_baseline"]
    if "model" not in baseline or "mean_metrics" not in baseline:
        raise KeyError("reference_baseline must contain model and mean_metrics.")
    return choice


# %% [markdown]
# ## Loading the Phase 1 artefacts
#
# The preprocessor was fitted on the training rows only. The test arrays are
# loaded later, after fitting, inside the build function.

# %%
def load_dataset_artefacts():
    """Load processed arrays, feature names and the fitted preprocessor."""
    required = {
        "X_train.npy": os.path.join(PROCESSED_DIR, "X_train.npy"),
        "X_test.npy": os.path.join(PROCESSED_DIR, "X_test.npy"),
        "y_train.npy": os.path.join(PROCESSED_DIR, "y_train.npy"),
        "y_test.npy": os.path.join(PROCESSED_DIR, "y_test.npy"),
        "feature_names.json": os.path.join(PROCESSED_DIR, "feature_names.json"),
    }
    missing = [name for name, path in required.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Missing processed files for %s: %s. "
            "Run phase1_data_preparation.py first."
            % (DATASET_DISPLAY, ", ".join(missing))
        )
    if not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            "Missing fitted preprocessor for %s. "
            "Run phase1_data_preparation.py first." % DATASET_DISPLAY
        )

    X_train = np.load(required["X_train.npy"])
    X_test = np.load(required["X_test.npy"])
    y_train = np.load(required["y_train.npy"])
    y_test = np.load(required["y_test.npy"])
    with open(required["feature_names.json"], "r", encoding="utf-8") as handle:
        feature_names = json.load(handle)

    # Trusted-source comment: these joblib files were created locally by Phase 1.
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    check_is_fitted(preprocessor)
    output_width = len(preprocessor.get_feature_names_out())
    if output_width != len(feature_names):
        raise ValueError(
            "Preprocessor output width (%d) does not match feature_names.json "
            "(%d) for %s." % (output_width, len(feature_names), DATASET_DISPLAY)
        )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
    }


def preprocessor_columns(preprocessor):
    """Return the raw categorical and numerical column lists and categories."""
    categorical = []
    numerical = []
    for name, _transformer, columns in preprocessor.transformers:
        if name == "cat":
            categorical = [str(c) for c in columns]
        elif name == "num":
            numerical = [str(c) for c in columns]
    categories = {}
    encoder = preprocessor.named_transformers_["cat"]
    for column, values in zip(categorical, encoder.categories_):
        categories[column] = [str(v) for v in values]
    return categorical, numerical, categories


def make_labeled_mask(y, fraction, seed):
    """Create a stratified mask with -1 on unlabeled rows; never edit y itself."""
    y = np.asarray(y).ravel()
    n = y.size
    n_labeled = int(round(fraction * n))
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
    y_semi = y.astype(int).copy()
    unlabeled = np.ones(n, dtype=bool)
    unlabeled[labeled_idx] = False
    y_semi[unlabeled] = -1  # -1 means unknown, never Attack
    return y_semi, labeled_idx


# %% [markdown]
# ## Metrics, figures and the saved bundle
#
# The test set enters only after the model has been fitted. These functions
# never train; `build_bundle` is the only place that calls `fit`.

# %%
def compute_metrics(y_true, y_pred, y_proba):
    """Compute binary metrics with a nan-safe ROC-AUC guard."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    proba = np.nan_to_num(
        np.asarray(y_proba, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    try:
        auc = float(roc_auc_score(y_true, proba))
    except ValueError:
        auc = float("nan")
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FPR": fpr,
        "ROC_AUC": auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def save_confusion_figure(cm, title, path):
    """Save a labelled confusion-matrix heatmap at 150 dpi."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"],
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def threshold_table(y_true, y_proba):
    """Return metric rows for fixed thresholds; this is information, not tuning."""
    rows = []
    for threshold in THRESHOLD_GRID:
        predicted = (np.asarray(y_proba) >= threshold).astype(int)
        metrics = compute_metrics(y_true, predicted, y_proba)
        rows.append({
            "Threshold": threshold,
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1": metrics["F1"],
            "FPR": metrics["FPR"],
        })
    return pd.DataFrame(rows)


def reference_comparison(metrics):
    """Compare this build with the Phase 3 Setting F 10% summary, if present."""
    if not os.path.exists(SUMMARY_CSV):
        return None
    summary = pd.read_csv(SUMMARY_CSV)
    part = summary[
        (summary["Setting"] == "F")
        & (summary["Model"] == "Self-Training (RF)")
        & np.isclose(summary["Labeled_Percent"].astype(float), LABELED_PERCENT)
    ]
    if len(part) == 0:
        return None
    row = part.iloc[0]
    rows = []
    for metric in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR"):
        mean = float(row["%s_mean" % metric])
        std = float(row["%s_std" % metric])
        value = float(metrics[metric])
        rows.append({
            "Metric": metric,
            "Phase 5": value,
            "Phase 3 mean": mean,
            "std": std,
            "Difference": value - mean,
            "Within 2 std": bool(abs(value - mean) <= 2.0 * std),
        })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_bundle():
    """Load the saved UNSW-NB15 bundle and warn if library versions differ."""
    if not os.path.exists(BUNDLE_PATH):
        raise FileNotFoundError(
            "%s is missing. Run: python phase5_application.py build" % BUNDLE_PATH
        )
    # Trusted-source comment: never load a joblib file from an untrusted source.
    bundle = joblib.load(BUNDLE_PATH)
    current = versions()
    for package in ("scikit-learn", "numpy"):
        stored = bundle.get("versions", {}).get(package)
        if stored is not None and stored != current[package]:
            warnings.warn(
                "The bundle was saved with %s %s but this run has %s."
                % (package, stored, current[package])
            )
    return bundle


# %% [markdown]
# ## Step 5.1 - Build the bundle (only with --force)
#
# The whole training set is used in Setting F. Only 10% of the training labels
# are kept; all other training labels become -1. The test labels are loaded
# only after `fit` has finished.

# %%
def build_bundle():
    """Fit, evaluate and save the UNSW-NB15 Self-Training bundle."""
    load_deployment_choice()
    data = load_dataset_artefacts()
    X_train = data["X_train"]
    y_train = data["y_train"]
    preprocessor = data["preprocessor"]
    feature_names = data["feature_names"]
    categorical, numerical, categories = preprocessor_columns(preprocessor)
    input_columns = [str(c) for c in preprocessor.feature_names_in_]

    if len(X_train) != TRAIN_ROWS_EXPECTED:
        raise AssertionError(
            "Expected %d UNSW-NB15 training rows, found %d."
            % (TRAIN_ROWS_EXPECTED, len(X_train))
        )

    np.random.seed(SEED)
    y_semi, labeled_idx = make_labeled_mask(y_train, LABELED_PERCENT, SEED)
    if not np.all(y_train[labeled_idx] != -1):
        raise AssertionError("Labeled rows must keep their true labels.")
    if (y_semi == -1).sum() + len(labeled_idx) != len(y_train):
        raise AssertionError("The labeled mask does not cover the training set.")

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        n_jobs=RF_N_JOBS,
        random_state=SEED,
    )
    model = SelfTrainingClassifier(
        estimator=rf,
        threshold=SELF_TRAIN_THRESHOLD,
        max_iter=SELF_TRAIN_MAX_ITER,
    )

    print("\n" + "-" * 66)
    print("BUILD %s" % DATASET_DISPLAY)
    print("-" * 66)
    print("Training pool      : %d rows" % len(X_train))
    print("Labeled rows       : %d (%.0f%%)" % (len(labeled_idx), 100 * LABELED_PERCENT))
    print("Unlabeled rows     : %d" % int((y_semi == -1).sum()))
    print("Raw input columns  : %d" % len(input_columns))
    print("Encoded features   : %d" % len(feature_names))

    fit_start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_semi)
    fit_seconds = time.perf_counter() - fit_start

    # Test labels are loaded ONLY after the model has been fitted.
    X_test = data["X_test"]
    y_test = data["y_test"]

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])
    # The pipeline is not fitted again: its preprocessor is already fitted on
    # TRAIN in Phase 1 and its model has just been fitted on TRAIN.
    if pipeline.named_steps["preprocess"] is not preprocessor:
        raise AssertionError("The pipeline must reuse the fitted preprocessor.")

    # The model was fitted on the Phase 1 encoded arrays, so evaluate it on the
    # encoded test array. The bundle's pipeline prepends the same fitted
    # preprocessor for raw-record inference.
    proba = np.nan_to_num(
        model.predict_proba(X_test)[:, 1], nan=0.0, posinf=0.0, neginf=0.0
    )
    predicted = (proba >= ALERT_THRESHOLD).astype(int)
    metrics = compute_metrics(y_test, predicted, proba)
    metrics["confusion_matrix"] = [
        [metrics["TN"], metrics["FP"]],
        [metrics["FN"], metrics["TP"]],
    ]
    metrics["classification_report"] = classification_report(
        y_test,
        predicted,
        target_names=["Normal", "Attack"],
        zero_division=0,
        digits=4,
    )
    metrics["n_test"] = int(len(y_test))

    labeled_iter = np.asarray(model.labeled_iter_).ravel()
    pseudo_mask = labeled_iter > 0
    n_pseudo = int(pseudo_mask.sum())
    if n_pseudo:
        pseudo_accuracy = float(
            (np.asarray(model.transduction_)[pseudo_mask] == y_train[pseudo_mask]).mean()
        )
    else:
        pseudo_accuracy = None

    diagnostics = {
        "n_iter": int(model.n_iter_),
        "termination_condition": str(model.termination_condition_),
        "n_pseudo_labels": n_pseudo,
        "pseudo_label_accuracy": pseudo_accuracy,
        "pseudo_labels_per_iteration": {
            int(k): int((labeled_iter == k).sum())
            for k in np.unique(labeled_iter) if k > 0
        },
    }

    bundle = {
        "pipeline": pipeline,
        "dataset": DATASET_DISPLAY,
        "dataset_key": "unsw",
        "model_name": MODEL_NAME,
        "setting": SETTING,
        "labeled_percent": float(LABELED_PERCENT),
        "seed": int(SEED),
        "train_size": int(len(X_train)),
        "n_labeled": int(len(labeled_idx)),
        "input_columns": input_columns,
        "categorical_columns": categorical,
        "numerical_columns": numerical,
        "categories_seen_in_training": categories,
        "alert_threshold": float(ALERT_THRESHOLD),
        "class_names": CLASS_NAMES,
        "metrics_test": metrics,
        "diagnostics": diagnostics,
        "threshold_table": threshold_table(y_test, proba).to_dict(orient="records"),
        "training_uses_test_labels": False,
        "labeled_mask_source": "y_train only",
        "versions": versions(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # Trusted-source comment: only load joblib files created by this project.
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    size_bytes = os.path.getsize(BUNDLE_PATH)
    size_mb = size_bytes / (1024.0 * 1024.0)

    save_confusion_figure(
        np.asarray(metrics["confusion_matrix"]),
        "%s - Self-Training, Setting F, 10%% labeled" % DATASET_DISPLAY,
        CM_FIGURE_PATH,
    )
    threshold_table(y_test, proba).to_csv(THRESHOLD_CSV, index=False)
    load_bundle.cache_clear()

    print("Fit time           : %.2f s" % fit_seconds)
    print("Bundle file        : %s" % BUNDLE_PATH)
    print("Bundle size        : %.2f MB (%d bytes)" % (size_mb, size_bytes))
    if size_mb > MODEL_SIZE_WARN_MB:
        print("WARNING: bundle is larger than %.0f MB." % MODEL_SIZE_WARN_MB)
    print(
        "Self-Training      : n_iter=%d | termination=%s | pseudo=%d | "
        "pseudo accuracy=%s"
        % (
            diagnostics["n_iter"],
            diagnostics["termination_condition"],
            diagnostics["n_pseudo_labels"],
            "n/a" if pseudo_accuracy is None else "%.4f" % pseudo_accuracy,
        )
    )
    print("Test metrics       : %s" % ", ".join(
        "%s=%.4f" % (name, metrics[name])
        for name in ("Accuracy", "Precision", "Recall", "F1", "FPR", "ROC_AUC")
    ))
    print("Test labels were loaded only after fitting.")

    reference = reference_comparison(metrics)
    if reference is not None:
        print("\nComparison with Phase 3 Setting F 10% (information only):")
        print(reference.round(4).to_string(index=False))
    else:
        print("\nPhase 3 summary not found; reference comparison skipped.")

    print("\nThreshold table (information only; the deployed threshold stays 0.50):")
    print(threshold_table(y_test, proba).round(4).to_string(index=False))
    print("\nConfusion matrix:")
    print(metrics["classification_report"])

    return {
        "bundle": bundle,
        "fit_seconds": fit_seconds,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "reference": reference,
        "threshold_table": threshold_table(y_test, proba),
    }


def write_derived_artifacts(bundle):
    """Rewrite the threshold CSV and (if missing) the confusion figure."""
    table = pd.DataFrame(bundle["threshold_table"])
    table.to_csv(THRESHOLD_CSV, index=False)
    if not os.path.exists(CM_FIGURE_PATH) or os.path.getsize(CM_FIGURE_PATH) == 0:
        save_confusion_figure(
            np.asarray(bundle["metrics_test"]["confusion_matrix"]),
            "%s - Self-Training, Setting F, 10%% labeled" % DATASET_DISPLAY,
            CM_FIGURE_PATH,
        )


# %% [markdown]
# ## Step 5.2 - Documentation outputs

# %%
def write_deployment_documents():
    """Write deployment_summary.json and phase5_deployment_report.md."""
    choice = load_deployment_choice()
    bundle = load_bundle()
    summary = {
        DATASET_DISPLAY: {
            "model": bundle["model_name"],
            "setting": bundle["setting"],
            "labeled_percent": bundle["labeled_percent"],
            "bundle_path": BUNDLE_PATH,
            "bundle_size_bytes": int(os.path.getsize(BUNDLE_PATH)),
            "bundle_size_mb": round(
                os.path.getsize(BUNDLE_PATH) / (1024.0 * 1024.0), 3
            ),
            "test_metrics": bundle["metrics_test"],
            "training_uses_test_labels": bool(bundle["training_uses_test_labels"]),
            "versions": bundle["versions"],
            "created_at": bundle["created_at"],
        }
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(summary), handle, indent=2)

    entry = choice[DATASET_DISPLAY]
    means = entry["reference_baseline"]["mean_metrics"]
    lines = [
        "# Phase 5 - Deployment report (UNSW-NB15)",
        "",
        "This report is generated by `phase5_application.py`. "
        "Only Self-Training (Random Forest) is deployed.",
        "",
        "## What was deployed and why",
        "",
        "Self-Training (Random Forest), threshold 0.90, max_iter 10, "
        "Setting F (full training set), 10% labeled data, seed 42.",
        "",
        "**%s.** Self-Training (Random Forest), Setting %s, %.0f%% labeled. "
        "Phase 3/4 mean: Recall %.4f, F1 %.4f, FPR %.4f." % (
            DATASET_DISPLAY,
            entry["setting"],
            100.0 * float(entry["labeled_percent"]),
            float(means.get("Recall", float("nan"))),
            float(means.get("F1", float("nan"))),
            float(means.get("FPR", float("nan"))),
        ),
        "",
        "Reason: " + str(entry["reason"]),
        "",
        "Bundle: `%s` (%.2f MB)." % (
            BUNDLE_PATH,
            os.path.getsize(BUNDLE_PATH) / (1024.0 * 1024.0),
        ),
        "",
        "## Exact commands",
        "",
        "```bash",
        "python phase5_application.py build",
        "python phase5_application.py build --force",
        "python phase5_application.py check",
        "python phase5_application.py predict --input \"data/UNSW-NB15 /UNSW_NB15_testing-set.csv\" --output results/predictions_unsw.csv",
        "python phase5_application.py app",
        "```",
        "",
        "## Required input columns",
        "",
        "- **%s** (%d columns): `%s`" % (
            DATASET_DISPLAY,
            len(bundle["input_columns"]),
            "`, `".join(bundle["input_columns"]),
        ),
        "",
        "The target column `label`, and the metadata columns `id` and "
        "`attack_cat`, are set aside and ignored if present.",
        "",
        "## Test metrics",
        "",
        "| Dataset | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = bundle["metrics_test"]
    lines.append(
        "| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |"
        % (
            DATASET_DISPLAY, metrics["Accuracy"],
            metrics["Precision"], metrics["Recall"], metrics["F1"],
            metrics["FPR"], metrics["ROC_AUC"],
        )
    )
    lines.extend([
        "",
        "The test set was used only for evaluation after fitting. "
        "The 0.50 alert threshold was not tuned on test data.",
        "",
        "## Threshold check (information only)",
        "",
    ])
    table = pd.DataFrame(bundle["threshold_table"]).round(4)
    lines.append("| " + " | ".join(str(c) for c in table.columns) + " |")
    lines.append("|" + "|".join("---:" for _ in table.columns) + "|")
    for _row in table.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in _row) + " |")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- Only UNSW-NB15 was studied, so conclusions may not generalize to "
        "other benchmarks.",
        "- Flow features only; this is not a raw packet or PCAP classifier.",
        "- The model choice was informed by test-set results, so the reported "
        "numbers are slightly optimistic.",
        "- The official UNSW-NB15 train/test attack proportions differ and the "
        "false-alarm rate is high (about 0.35 at 10%).",
        "- A supervised Random Forest on the same labeled records was as good "
        "or better and much cheaper in the study; see Phase 4. It is not "
        "deployed here.",
        "- joblib/pickle files must only be loaded from trusted sources.",
        "",
        "Educational model, not a production intrusion detection system.",
        "",
    ])
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\nSaved %s" % SUMMARY_PATH)
    print("Saved %s" % REPORT_PATH)


# %% [markdown]
# ## Step 5.3 - Input validation and prediction
#
# Validation is strict about the required UNSW-NB15 flow features. Metadata
# columns are set aside, extra columns are ignored with a row warning, numeric
# text is coerced, and unseen categories are allowed (the encoder ignores them).

# %%
def validate_unsw_input(df):
    """Coerce and check raw UNSW-NB15 records; return clean features and warnings."""
    if df is None or len(df) == 0:
        raise ValueError("The input is empty; provide at least one record.")
    bundle = load_bundle()
    work = df.copy()
    required = list(bundle["input_columns"])
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(
            "Missing required UNSW-NB15 feature column(s): %s. "
            "The file does not look like a UNSW-NB15 flow record: this "
            "application only supports UNSW-NB15 flow features."
            % ", ".join(missing)
        )

    set_aside = [c for c in NON_FEATURE_COLUMNS if c in work.columns]
    extra = sorted(
        c for c in work.columns if c not in required and c not in set_aside
    )
    row_warnings = ["" for _ in range(len(work))]
    if extra:
        note = "Ignored extra column(s): %s" % ", ".join(extra)
        row_warnings = [note for _ in range(len(work))]

    for column in bundle["numerical_columns"]:
        coerced = pd.to_numeric(work[column], errors="coerce")
        bad = coerced.isna()
        if bool(bad.any()):
            position = int(np.flatnonzero(bad.to_numpy())[0])
            raise ValueError(
                "Column '%s' must be numeric; row %d has value %r."
                % (column, position + 1, work[column].iloc[position])
            )
        work[column] = coerced

    known_categories = bundle["categories_seen_in_training"]
    for column in bundle["categorical_columns"]:
        values = work[column].astype(str)
        allowed = set(known_categories.get(column, []))
        unseen = ~values.isin(allowed)
        for position in np.flatnonzero(unseen.to_numpy()):
            note = "unseen category %r in column '%s' (encoded as zeros)" % (
                values.iloc[int(position)], column
            )
            row_warnings[int(position)] = (
                (row_warnings[int(position)] + "; ")
                if row_warnings[int(position)] else ""
            ) + note
        work[column] = values

    clean = work[required].copy()
    return clean, row_warnings


def predict(records, threshold=None):
    """Classify records and return row, prediction, label, probability, warnings."""
    if isinstance(records, dict):
        frame = pd.DataFrame([records])
    elif isinstance(records, list):
        frame = pd.DataFrame(records)
    elif isinstance(records, pd.DataFrame):
        frame = records.copy()
    elif isinstance(records, (str, os.PathLike)):
        frame = pd.read_csv(records)
    else:
        raise TypeError(
            "records must be a dict, list of dicts, DataFrame or CSV path."
        )
    if frame is None or len(frame) == 0:
        raise ValueError("The input is empty; provide at least one record.")

    bundle = load_bundle()
    alert = bundle["alert_threshold"] if threshold is None else float(threshold)
    if not 0.0 <= alert <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    clean, row_warnings = validate_unsw_input(frame)
    proba = np.nan_to_num(
        bundle["pipeline"].predict_proba(clean)[:, 1],
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    predicted = (proba >= alert).astype(int)
    return pd.DataFrame({
        "row": np.arange(1, len(clean) + 1),
        "prediction": predicted,
        "label": [CLASS_NAMES[int(v)] for v in predicted],
        "attack_probability": proba,
        "warnings": row_warnings,
    })


# %% [markdown]
# ## Step 5.4 - Raw test files and the consistency check
#
# The processed arrays preserve the raw row order. The first 2,000 raw test
# rows must therefore give exactly the same predictions as X_test[:2000].

# %%
def load_raw_test():
    """Load the raw UNSW-NB15 test rows, including the original label columns."""
    y_test_length = len(np.load(os.path.join(PROCESSED_DIR, "y_test.npy")))
    test_path = find_data_file("UNSW_NB15_testing-set.csv")
    if test_path is not None:
        frame = pd.read_csv(test_path)
        if len(frame) == y_test_length:
            return frame

    train_path = find_data_file("UNSW_NB15_training-set.csv")
    if train_path is not None:
        # Reproduce the Phase 1 custom 70/30 split exactly when needed.
        full = pd.read_csv(train_path)
        _train, test = train_test_split(
            full,
            test_size=0.30,
            stratify=full["label"],
            random_state=SEED,
        )
        test = test.reset_index(drop=True)
        if len(test) != y_test_length:
            raise ValueError(
                "Custom UNSW-NB15 split rows (%d) do not match y_test (%d)."
                % (len(test), y_test_length)
            )
        return test
    raise FileNotFoundError(
        "Raw UNSW-NB15 test file not found. The hosted demo does not ship the "
        "raw CSVs, so use 'Upload a labeled CSV' here instead. Locally, put "
        "UNSW_NB15_testing-set.csv or UNSW_NB15_training-set.csv in data/."
    )


def raw_feature_frame(frame):
    """Drop label and metadata columns exactly as Phase 1 did."""
    drop = [c for c in NON_FEATURE_COLUMNS if c in frame.columns]
    return frame.drop(columns=drop)


def raw_binary_labels(frame):
    """Return the 0/1 truth from a raw test frame for display only."""
    return frame[TARGET_COLUMN].astype(int).to_numpy()


def run_consistency_check():
    """Compare the raw-record path with the study X_test path on 2,000 rows."""
    bundle = load_bundle()
    raw = load_raw_test()
    n = min(2000, len(raw))
    raw_features = raw_feature_frame(raw).iloc[:n].reset_index(drop=True)
    raw_predictions = predict(raw_features, threshold=ALERT_THRESHOLD)
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    # The study array is already encoded, so compare against the fitted model
    # itself; raw records go through the bundle's preprocessor first.
    study_model = bundle["pipeline"].named_steps["model"]
    study_proba = study_model.predict_proba(X_test[:n])[:, 1]
    # Use the deployment rule on both paths. model.predict() uses argmax and
    # would disagree on rows whose attack probability is exactly 0.50.
    study_predictions = (study_proba >= ALERT_THRESHOLD).astype(int)
    same = bool(np.array_equal(raw_predictions["prediction"].to_numpy(), study_predictions))
    max_prob_difference = float(
        np.max(np.abs(raw_predictions["attack_probability"].to_numpy() - study_proba))
    )
    print(
        "Consistency %-10s: %d rows | identical predictions=%s | "
        "max probability difference=%.3e"
        % (DATASET_DISPLAY, n, same, max_prob_difference)
    )
    if not same:
        print(
            "  The raw-record path and the encoded-array path differ on %d rows."
            % int((raw_predictions["prediction"].to_numpy() != study_predictions).sum())
        )
    return same, {
        "rows": n,
        "max_probability_difference": max_prob_difference,
    }


# %% [markdown]
# ## Step 5.5 - Demos and negative tests

# %%
def run_demo():
    """Print five raw records and save a 5,000-row batch prediction CSV."""
    raw = load_raw_test()
    labels = raw_binary_labels(raw)
    features = raw_feature_frame(raw).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    normal_idx = np.flatnonzero(labels == 0)
    attack_idx = np.flatnonzero(labels == 1)
    if len(normal_idx) < 2 or len(attack_idx) < 3:
        raise ValueError("Not enough Normal/Attack rows for the demo.")
    chosen = np.concatenate([
        rng.choice(normal_idx, size=2, replace=False),
        rng.choice(attack_idx, size=3, replace=False),
    ])
    sample = features.iloc[chosen].reset_index(drop=True)
    output = predict(sample, threshold=ALERT_THRESHOLD)
    true_labels = [CLASS_NAMES[int(v)] for v in labels[chosen]]
    demo = pd.DataFrame({
        "true_label": true_labels,
        "predicted_label": output["label"],
        "attack_probability": output["attack_probability"],
        "warnings": output["warnings"],
    })
    print("\nFive raw test records - %s" % DATASET_DISPLAY)
    print(demo.round(4).to_string(index=False))

    n_batch = min(5000, len(features))
    start = time.perf_counter()
    batch_output = predict(features.iloc[:n_batch], threshold=ALERT_THRESHOLD)
    elapsed = time.perf_counter() - start
    batch_output.insert(0, "true_label", [CLASS_NAMES[int(v)] for v in labels[:n_batch]])
    batch_output.to_csv(DEMO_CSV, index=False)
    rate = n_batch / elapsed if elapsed > 0 else float("inf")
    print(
        "Batch %d rows: saved %s | %.1f records/second"
        % (n_batch, DEMO_CSV, rate)
    )
    return demo, DEMO_CSV, rate


def run_negative_tests():
    """Run the required negative tests and print PASS/FAIL for each."""
    results = []

    def record(name, passed, detail):
        """Store and print one PASS/FAIL test row."""
        print("%s  %-52s %s" % ("PASS" if passed else "FAIL", name, detail))
        results.append({"Test": name, "Passed": bool(passed), "Detail": detail})

    bundle = load_bundle()
    raw = load_raw_test()
    sample = raw_feature_frame(raw).iloc[[0]].reset_index(drop=True)
    required = bundle["input_columns"]

    # (a) missing required column
    try:
        predict(sample.drop(columns=[required[0]]))
        okay, detail = False, "no error was raised"
    except ValueError as error:
        message = str(error)
        okay = (
            required[0] in message
            and "only supports UNSW-NB15 flow features" in message
        )
        detail = message
    record("(a) missing required column", okay, detail)

    # (b) a string inside a numeric column
    numeric_col = bundle["numerical_columns"][0]
    bad = sample.copy()
    numeric_values = bad[numeric_col].astype(object).tolist()
    numeric_values[0] = "not_a_number"
    bad[numeric_col] = numeric_values
    try:
        predict(bad)
        okay, detail = False, "no error was raised"
    except ValueError as error:
        message = str(error)
        okay = numeric_col in message and "row" in message.lower()
        detail = message
    record("(b) string in numeric column", okay, detail)

    # (c) an unseen category must work and warn
    categorical_col = bundle["categorical_columns"][0]
    unseen = sample.copy()
    unseen.loc[0, categorical_col] = "__UNSEEN_CATEGORY__"
    try:
        output = predict(unseen)
        okay = "unseen" in str(output["warnings"].iloc[0]).lower()
        detail = "warning returned" if okay else "no unseen warning"
    except Exception as error:  # noqa: BLE001 - report in the test table
        okay, detail = False, str(error)
    record("(c) unseen category allowed with warning", okay, detail)

    # (d) empty input
    try:
        predict(pd.DataFrame())
        okay, detail = False, "no error was raised"
    except ValueError as error:
        okay = "empty" in str(error).lower()
        detail = str(error)
    record("(d) empty input", okay, detail)

    # (e) metadata columns are ignored with a warning
    with_meta = sample.copy()
    with_meta[ID_COLUMN] = 0
    with_meta[ATTACK_CAT_COLUMN] = "Normal"
    with_meta[TARGET_COLUMN] = 0
    try:
        output = predict(with_meta)
        okay = "ignored extra" not in str(output["warnings"].iloc[0]).lower()
        detail = "metadata columns set aside; no feature warning"
    except Exception as error:  # noqa: BLE001
        okay, detail = False, str(error)
    record("(e) metadata columns set aside", okay, detail)

    # (f) extra feature-like column is ignored with a warning
    with_extra = sample.copy()
    with_extra["extra_feature"] = 1
    try:
        output = predict(with_extra)
        okay = "ignored extra" in str(output["warnings"].iloc[0]).lower()
        detail = str(output["warnings"].iloc[0])
    except Exception as error:  # noqa: BLE001
        okay, detail = False, str(error)
    record("(f) extra column ignored with warning", okay, detail)

    # (g) legacy 41-feature benchmark-style and random-column files are refused
    legacy_columns = [
        "duration", "protocol_type", "service", "flag", "src_bytes",
        "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
        "num_failed_logins", "logged_in", "num_compromised", "root_shell",
        "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate",
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
        "diff_srv_rate", "srv_diff_srv_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate",
    ]
    legacy = pd.DataFrame([[0] * len(legacy_columns)], columns=legacy_columns)
    try:
        predict(legacy)
        okay, detail = False, "no error was raised"
    except ValueError as error:
        okay = "only supports UNSW-NB15 flow features" in str(error)
        detail = "legacy 41-feature file refused" if okay else str(error)
    record("(g) legacy 41-feature file refused", okay, detail)

    try:
        predict(pd.DataFrame([{"foo": 1, "bar": 2}]))
        okay, detail = False, "no error was raised"
    except ValueError as error:
        okay = "only supports UNSW-NB15 flow features" in str(error)
        detail = "random-column file refused" if okay else str(error)
    record("(h) random-column file refused", okay, detail)

    return results


# %% [markdown]
# ## Step 5.6 - Verification
#
# This command never trains. It reloads the saved bundle, repeats the
# consistency check, runs the negative tests and checks that importing the
# module has no side effects.

# %%
def run_check():
    """Run the True/False checks; raise AssertionError on any failure."""
    checks = []

    def add(name, passed, detail):
        """Append one verification row to the check table."""
        checks.append({"Check": name, "Passed": bool(passed), "Detail": detail})

    choice = load_deployment_choice()
    entry = choice[DATASET_DISPLAY]
    add(
        "1. deployment_choice.json is UNSW-NB15 Self-Training at 10%",
        (
            entry["best_model"] == "Self-Training"
            and entry["setting"] == SETTING
            and np.isclose(float(entry["labeled_percent"]), LABELED_PERCENT)
        ),
        "model=%s; setting=%s; labeled=%s"
        % (entry["best_model"], entry["setting"], entry["labeled_percent"]),
    )

    load_bundle.cache_clear()
    try:
        bundle = load_bundle()
        reload_ok = True
        reload_detail = "%.2f MB" % (os.path.getsize(BUNDLE_PATH) / (1024.0 * 1024.0))
    except Exception as error:  # noqa: BLE001
        bundle = None
        reload_ok = False
        reload_detail = str(error)
    add(
        "2. saved UNSW-NB15 bundle reloads",
        reload_ok,
        reload_detail,
    )

    columns_ok = False
    columns_detail = "bundle not loaded"
    if bundle is not None:
        try:
            pipeline = bundle["pipeline"]
            check_is_fitted(pipeline.named_steps["preprocess"])
            check_is_fitted(pipeline.named_steps["model"])
            match = list(pipeline.named_steps["preprocess"].feature_names_in_) == list(
                bundle["input_columns"]
            )
            columns_ok = bool(match)
            columns_detail = "%d columns, match=%s" % (
                len(bundle["input_columns"]), match,
            )
        except Exception as error:  # noqa: BLE001
            columns_detail = str(error)
    add(
        "3. pipeline is fitted; input_columns match the preprocessor",
        columns_ok,
        columns_detail,
    )

    no_test_ok = bool(
        bundle is not None
        and bundle.get("training_uses_test_labels") is False
        and bundle.get("setting") == SETTING
        and np.isclose(float(bundle.get("labeled_percent", -1)), LABELED_PERCENT)
        and bundle.get("train_size") == TRAIN_ROWS_EXPECTED
    )
    add(
        "4. Setting F, 10% labeled, no test labels used",
        no_test_ok,
        "train_size=%s; labeled=%s; training_uses_test_labels=%s"
        % (
            bundle.get("train_size") if bundle else "n/a",
            bundle.get("labeled_percent") if bundle else "n/a",
            bundle.get("training_uses_test_labels") if bundle else "n/a",
        ),
    )

    metric_ok = False
    metric_detail = "bundle not loaded"
    if bundle is not None:
        stored = bundle.get("metrics_test", {})
        differences = {
            name: abs(float(stored.get(name, np.nan)) - expected)
            for name, expected in EXPECTED_OFFICIAL_METRICS.items()
        }
        metric_ok = bool(
            stored.get("n_test") == TEST_ROWS_EXPECTED
            and all(value <= METRIC_TOLERANCE for value in differences.values())
        )
        metric_detail = "; ".join(
            "%s diff=%.5f" % (name, value)
            for name, value in differences.items()
        )
    add(
        "5. threshold-0.50 official-test metrics match the study",
        metric_ok,
        metric_detail,
    )

    consistency_ok, consistency_info = run_consistency_check()
    add(
        "6. raw-record and encoded-array paths agree",
        consistency_ok,
        "%d rows, max probability difference %.2e"
        % (consistency_info["rows"], consistency_info["max_probability_difference"]),
    )

    negative = run_negative_tests()
    negative_ok = all(row["Passed"] for row in negative)
    add(
        "7. all negative tests behaved as specified",
        negative_ok,
        "%d passed, %d failed" % (
            sum(row["Passed"] for row in negative),
            sum(not row["Passed"] for row in negative),
        ),
    )

    figure_ok = (
        os.path.exists(CM_FIGURE_PATH) and os.path.getsize(CM_FIGURE_PATH) > 0
    )
    demo_ok = os.path.exists(DEMO_CSV) and os.path.getsize(DEMO_CSV) > 0
    threshold_ok = (
        os.path.exists(THRESHOLD_CSV) and os.path.getsize(THRESHOLD_CSV) > 0
    )
    add(
        "8. demo CSV, threshold CSV and confusion figure saved",
        figure_ok and demo_ok and threshold_ok,
        "figure=%s; demo=%s; thresholds=%s"
        % (figure_ok, demo_ok, threshold_ok),
    )

    docs_ok = (
        os.path.exists(SUMMARY_PATH) and os.path.getsize(SUMMARY_PATH) > 0
        and os.path.exists(REPORT_PATH) and os.path.getsize(REPORT_PATH) > 0
    )
    add(
        "9. deployment_summary.json and report exist and are non-empty",
        docs_ok,
        "%d and %d bytes" % (
            os.path.getsize(SUMMARY_PATH) if os.path.exists(SUMMARY_PATH) else 0,
            os.path.getsize(REPORT_PATH) if os.path.exists(REPORT_PATH) else 0,
        ),
    )

    comparison_ok = True
    comparison_detail = "comparison table hidden"
    if SHOW_COMPARISON_TABLE:
        try:
            frame = pd.read_csv(RESULTS_CSV)
            part = frame[
                (frame["Setting"] == "F")
                & np.isclose(frame["Labeled_Percent"].astype(float), LABELED_PERCENT)
            ]
            comparison_ok = len(part) > 0 and (
                part["Model"].astype(str).str.contains("Self-Training").any()
            )
            comparison_detail = "%d read-only rows at Setting F, 10%%" % len(part)
        except Exception as error:  # noqa: BLE001
            comparison_ok = False
            comparison_detail = str(error)
    add(
        "10. read-only 10% comparison table has the selected model",
        comparison_ok,
        comparison_detail,
    )

    bundle_mtime = os.path.getmtime(BUNDLE_PATH)
    import_test = subprocess.run(
        [sys.executable, "-c", "import phase5_application"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=180,
    )
    unchanged = bool(np.isclose(os.path.getmtime(BUNDLE_PATH), bundle_mtime))
    clean_stdout = "PHASE 5" not in import_test.stdout and "Fit time" not in import_test.stdout
    add(
        "11. importing the module executes nothing and trains nothing",
        bool(import_test.returncode == 0 and unchanged and clean_stdout),
        "returncode=%d; bundle unchanged=%s; clean stdout=%s"
        % (import_test.returncode, unchanged, clean_stdout),
    )

    table = pd.DataFrame(checks)
    print("\n" + "=" * 66)
    print("PHASE 5 VERIFICATION")
    print("=" * 66)
    print(table.to_string(index=False))
    failed = table[~table["Passed"]]
    if len(failed) > 0:
        raise AssertionError(
            "Phase 5 verification failed:\n%s" % failed.to_string(index=False)
        )
    print("\nPHASE 5 COMPLETE.")


# %% [markdown]
# ## Step 5.7 - Streamlit application
#
# The web UI has three pages: Home, Prediction and Evaluation. Bundle loading
# is cached. No model is trained while Streamlit runs.

# %%
def running_in_streamlit():
    """Return True when the file is executed by Streamlit's script runner."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def comparison_table():
    """Load the read-only Setting F 10% comparison from Phase 4 results."""
    frame = pd.read_csv(RESULTS_CSV)
    part = frame[
        (frame["Setting"] == "F")
        & np.isclose(frame["Labeled_Percent"].astype(float), LABELED_PERCENT)
    ]
    metrics = ["Accuracy", "Precision", "Recall", "F1", "FPR"]
    table = part.groupby("Model")[metrics].mean().reset_index()
    table = table.sort_values("F1", ascending=False).reset_index(drop=True)
    table["Selected"] = np.where(
        table["Model"].astype(str).str.contains("Self-Training"),
        "selected",
        "",
    )
    return table


def render_app():
    """Render the three-page Streamlit application."""
    if st is None:
        print("Streamlit is not installed. Install it with: pip install streamlit")
        return

    st.set_page_config(
        page_title="Network Intrusion Detection System - UNSW-NB15",
        page_icon="🛡️",
        layout="wide",
    )

    @st.cache_resource(show_spinner=False)
    def app_bundle():
        """Cache the loaded bundle inside the Streamlit process."""
        return load_bundle()

    def footer():
        """Show the required footer on every page."""
        st.divider()
        st.caption("Educational model, not a production intrusion detection system.")

    def dataset_overview():
        """Return real sizes and feature counts without loading X arrays."""
        y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
        y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
        bundle = app_bundle()
        with open(os.path.join(PROCESSED_DIR, "feature_names.json"), "r", encoding="utf-8") as handle:
            encoded = len(json.load(handle))
        return pd.DataFrame([{
            "Dataset": DATASET_DISPLAY,
            "Train rows": len(y_train),
            "Test rows": len(y_test),
            "Train Normal": int((y_train == 0).sum()),
            "Train Attack": int((y_train == 1).sum()),
            "Raw features": len(bundle["input_columns"]),
            "Encoded features": encoded,
            "Target": TARGET_COLUMN,
        }])

    def home_page():
        """Project introduction, model statement and limitations."""
        st.title("Network Intrusion Detection System - UNSW-NB15")
        st.write(
            "This educational application uses semi-supervised learning for "
            "binary network intrusion detection on UNSW-NB15. It classifies a "
            "network flow record as **Normal (0)** or **Attack (1)** from flow "
            "features."
        )
        st.subheader("Dataset")
        st.dataframe(dataset_overview(), use_container_width=True, hide_index=True)
        st.markdown(
            "UNSW-NB15 contains **175,341 training rows** and **82,332 test "
            "rows**. The target column is `label` (0 = Normal, 1 = Attack). "
            "The columns `id` and `attack_cat` are metadata and are not used."
        )
        st.subheader("Pipeline")
        st.markdown(
            "1. **Preprocessing:** numeric scaling and one-hot encoding, fitted "
            "on the training set only.\n"
            "2. **Semi-supervised training:** Self-Training wraps a Random "
            "Forest, keeps 10% of the training labels and pseudo-labels "
            "confident unlabeled records (threshold 0.90, at most 10 rounds).\n"
            "3. **Evaluation:** Accuracy, Precision, Recall, F1, FPR, ROC-AUC "
            "and a confusion matrix on the held-out test set."
        )
        st.success(
            "**Selected model = Self-Training (Random Forest), trained with "
            "10% labeled data.** It is the best of the three semi-supervised "
            "algorithms studied (Self-Training, Label Propagation, Label "
            "Spreading) by the Recall and F1 ranking rule. It is not claimed "
            "to be the best classifier overall."
        )

        if SHOW_COMPARISON_TABLE:
            st.subheader("10% labeled comparison (read-only)")
            try:
                table = comparison_table()
                st.dataframe(
                    table.round(4),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Prepared by phase4_final_comparison.py and shown read-only. "
                    "Rows are Setting F, 10% labeled, averaged over seeds; the "
                    "row marked 'selected' is the deployed model."
                )
            except Exception as error:  # noqa: BLE001
                st.warning("Comparison table unavailable: %s" % error)

        st.warning(
            "**Limitations**\n\n"
            "- Only UNSW-NB15 was studied, so conclusions may not generalize "
            "to other benchmarks.\n"
            "- Educational model; it expects UNSW-NB15 flow-feature records, "
            "NOT raw packets or PCAP files.\n"
            "- Reported test numbers are slightly optimistic because model "
            "choice was informed by test results.\n"
            "- The official train/test attack proportions differ and the "
            "false-alarm rate is high (about 0.35 at 10%).\n"
            "- A supervised Random Forest on the same labeled records was as "
            "good or better and much cheaper in the study; it is not deployed."
        )
        footer()

    def prediction_page():
        """Upload, validate and classify new UNSW-NB15 records."""
        st.title("Prediction")
        uploaded = st.file_uploader("Upload a CSV of UNSW-NB15 flow records", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV to start. A `label` column is optional here.")
            footer()
            return

        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:  # noqa: BLE001
            st.error("Could not read the CSV: %s" % error)
            footer()
            return

        st.write("Preview")
        st.dataframe(frame.head(20), use_container_width=True)

        try:
            validate_unsw_input(frame)
        except Exception as error:  # noqa: BLE001
            st.error(str(error))
            footer()
            return

        if TARGET_COLUMN in frame.columns:
            st.caption(
                "A `label` column is present. It is set aside and ignored for "
                "prediction; use the Evaluation page to score it."
            )

        threshold = st.slider(
            "Alert threshold", min_value=0.05, max_value=0.95,
            value=float(ALERT_THRESHOLD), step=0.05,
            key="prediction_threshold",
        )
        if st.button("Predict", type="primary"):
            try:
                result = predict(frame, threshold=threshold)
            except Exception as error:  # noqa: BLE001
                st.error(str(error))
                footer()
                return

            def color_row(row):
                """Colour Attack rows red and Normal rows green."""
                colour = "#f8d7da" if int(row["prediction"]) == 1 else "#d4edda"
                return ["background-color: %s" % colour] * len(row)

            st.subheader("Results")
            try:
                styled = result.style.apply(color_row, axis=1)
                st.dataframe(styled, use_container_width=True, hide_index=True)
            except Exception:  # pandas Styler may not be available
                st.dataframe(result, use_container_width=True, hide_index=True)
            counts = (
                result["label"].value_counts()
                .reindex(["Normal", "Attack"]).fillna(0).astype(int)
            )
            col1, col2, col3 = st.columns(3)
            col1.metric("Normal", int(counts["Normal"]))
            col2.metric("Attack", int(counts["Attack"]))
            col3.metric("Threshold", "%.2f" % threshold)
            st.bar_chart(counts)
            st.download_button(
                "Download predictions as CSV",
                result.to_csv(index=False).encode("utf-8"),
                file_name="predictions_unsw.csv",
                mime="text/csv",
            )
        footer()

    def evaluation_page():
        """Evaluate on an uploaded labeled CSV or on the official test set."""
        st.title("Evaluation")
        mode = st.radio(
            "Evaluation data",
            ["Use the official test set", "Upload a labeled CSV"],
            horizontal=True,
        )
        frame = None

        if mode == "Use the official test set":
            try:
                frame = load_raw_test()
                st.info("Using the official UNSW-NB15 test set.")
            except Exception as error:  # noqa: BLE001
                st.error(str(error))
                footer()
                return
        else:
            uploaded = st.file_uploader(
                "Upload a labeled CSV", type=["csv"], key="evaluation_upload"
            )
            if uploaded is None:
                st.info("Upload a labeled CSV, or switch to the official test set.")
                footer()
                return
            try:
                frame = pd.read_csv(uploaded)
            except Exception as error:  # noqa: BLE001
                st.error("Could not read the CSV: %s" % error)
                footer()
                return

        if TARGET_COLUMN not in frame.columns:
            st.error("The labeled file must contain a 'label' column.")
            footer()
            return

        try:
            y_true = raw_binary_labels(frame)
            features = raw_feature_frame(frame)
            validate_unsw_input(features)
        except Exception as error:  # noqa: BLE001
            st.error(str(error))
            footer()
            return

        threshold = st.slider(
            "Alert threshold", min_value=0.05, max_value=0.95,
            value=float(ALERT_THRESHOLD), step=0.05, key="evaluation_threshold",
        )
        if float(threshold) == float(ALERT_THRESHOLD):
            if mode == "Use the official test set":
                st.info(
                    "Using the official UNSW-NB15 test set at threshold 0.50. "
                    "These numbers equal the study results and are slightly "
                    "optimistic."
                )
        else:
            st.warning(
                "Threshold differs from the deployed 0.50, so these numbers "
                "differ from the study results."
            )
        try:
            output = predict(features, threshold=threshold)
        except Exception as error:  # noqa: BLE001
            st.error(str(error))
            footer()
            return

        if len(output) != len(y_true):
            st.error("Prediction and label lengths differ.")
            footer()
            return

        metrics = compute_metrics(y_true, output["prediction"].to_numpy(),
                                  output["attack_probability"].to_numpy())
        st.subheader("Metrics")
        cols = st.columns(7)
        for column, name in zip(
            cols, ["Accuracy", "Precision", "Recall", "F1", "FPR", "ROC_AUC"]
        ):
            column.metric(name, "%.4f" % metrics[name])
        cols[6].metric("Threshold", "%.2f" % threshold)

        cm = confusion_matrix(y_true, output["prediction"], labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4.6, 4.0))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"], ax=ax,
        )
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title("Confusion matrix - %s" % DATASET_DISPLAY)
        st.pyplot(fig)
        plt.close(fig)

        st.text(
            classification_report(
                y_true, output["prediction"],
                target_names=["Normal", "Attack"],
                zero_division=0, digits=4,
            )
        )

        prevalence = float(np.mean(y_true))
        trivial_f1 = 2.0 * prevalence / (1.0 + prevalence) if prevalence < 1 else 1.0
        st.subheader("Trivial reference: everything is Attack")
        st.write(
            "Accuracy = %.4f, F1 = %.4f, FPR = 1.0000, Recall = 1.0000."
            % (prevalence, trivial_f1)
        )
        st.caption("The deployed model is shown above; this reference is not a model.")
        footer()

    page = st.sidebar.radio("Page", ["Home", "Prediction", "Evaluation"])
    # Reset both threshold sliders to 0.50 whenever the page loads or changes.
    if st.session_state.get("_threshold_page") != page:
        st.session_state["prediction_threshold"] = float(ALERT_THRESHOLD)
        st.session_state["evaluation_threshold"] = float(ALERT_THRESHOLD)
        st.session_state["_threshold_page"] = page
    st.sidebar.caption(
        "Python %s | scikit-learn %s | numpy %s"
        % (
            versions()["python"],
            versions()["scikit-learn"],
            versions()["numpy"],
        )
    )
    if page == "Home":
        home_page()
    elif page == "Prediction":
        prediction_page()
    else:
        evaluation_page()


# %% [markdown]
# ## Step 5.8 - Command line
#
# `parse_known_args` keeps Streamlit's own arguments from breaking the parser.

# %%
def build_command(force=False):
    """Reuse the saved bundle, or refit it when --force is given."""
    ensure_directories()
    load_deployment_choice()
    if os.path.exists(BUNDLE_PATH) and not force:
        load_bundle.cache_clear()
        bundle = load_bundle()
        print(
            "Saved bundle found at %s; reusing it without retraining. "
            "Use --force to refit." % BUNDLE_PATH
        )
        write_derived_artifacts(bundle)
    else:
        build_bundle()
    run_demo()  # predictions only; this never fits a model
    write_deployment_documents()
    return 0


def predict_command(args):
    """Run one CLI prediction and optionally save the output CSV."""
    ensure_directories()
    if not os.path.exists(args.input):
        raise FileNotFoundError("Input file not found: %s" % args.input)
    frame = pd.read_csv(args.input)
    output = predict(frame, threshold=args.threshold)
    print(output.round(4).to_string(index=False))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        output.to_csv(args.output, index=False)
        print("\nSaved %s" % args.output)
    return 0


def main(argv=None):
    """Dispatch Streamlit or one of the command-line modes."""
    if running_in_streamlit():
        render_app()
        return 0

    print_version_block()
    parser = argparse.ArgumentParser(
        description="Phase 5 application for UNSW-NB15 intrusion detection."
    )
    subparsers = parser.add_subparsers(dest="command")

    build_parser = subparsers.add_parser("build", help="reuse or refit the bundle")
    build_parser.add_argument(
        "--force", action="store_true", help="refit the model instead of reusing it"
    )

    subparsers.add_parser("check", help="verify the saved bundle without training")

    predict_parser = subparsers.add_parser("predict", help="classify a CSV")
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", default=None)
    predict_parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)

    subparsers.add_parser("app", help="print the Streamlit command")

    args, _unknown = parser.parse_known_args(argv)
    if args.command == "build":
        return build_command(force=args.force)
    if args.command == "check":
        run_check()
        return 0
    if args.command == "predict":
        return predict_command(args)
    if args.command == "app":
        print("streamlit run phase5_application.py")
        if st is None:
            print("Streamlit is not installed. Install it with: pip install streamlit")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError:
        raise
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as error:
        print("\nERROR: %s" % error)
        raise SystemExit(1)
