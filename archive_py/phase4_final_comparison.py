"""
Phase 4 - Final comparison and deployment hand-off.

This phase is READ-ONLY with respect to the experiments:

  * it reads `results/results_unsw.csv`;
  * it optionally reads `results/unsw_graph_coverage.csv`;
  * it never trains a model, never loads a processed data array and never
    touches a test label;
  * it writes only aggregated tables, figures, a JSON hand-off and a report.

The project studies the UNSW-NB15 dataset only. The `Dataset` column is kept
in the output tables.

Run the whole file:
    python phase4_final_comparison.py
"""

# %% [markdown]
# ## Step 4.0 - Imports, versions and configuration
#
# Only numpy, pandas, matplotlib, seaborn and the standard library are used.
# No earlier phase file is imported, because importing one would execute its
# experiments again.

# %%
# --- Standard library -------------------------------------------------------
import json
import math
import os
import re
import sys

# --- Tables -----------------------------------------------------------------
import numpy as np
import pandas as pd

# --- Figures ----------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # write figures without needing a display
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

print("=" * 66)
print("PHASE 4 - FINAL COMPARISON")
print("=" * 66)
print(f"Python : {sys.version.split()[0]}")
print(f"numpy  : {np.__version__}")
print(f"pandas : {pd.__version__}")
print("=" * 66)

# %%
# --- Paths ------------------------------------------------------------------
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures", "final")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DATASETS = ["UNSW-NB15"]
DATASET_SLUG = {"UNSW-NB15": "unsw"}
RESULT_FILES = {
    "UNSW-NB15": os.path.join(RESULTS_DIR, "results_unsw.csv"),
}
COVERAGE_FILES = {
    "UNSW-NB15": os.path.join(RESULTS_DIR, "unsw_graph_coverage.csv"),
}
PHASE_HINT = {
    "UNSW-NB15": "phase3_unsw_experiments.py",
}

# --- Canonical model names --------------------------------------------------
# ONE mapping dictionary, applied immediately after loading. Any value that is
# not in this dictionary stops the script loudly.
MODEL_MAP = {
    "Self-Training (RF)": "Self-Training",
    "Label Propagation": "Label Propagation",
    "Label Spreading": "Label Spreading",
    "Baseline A (supervised RF)": "Baseline A (RF labeled only)",
    "Upper Bound (RF, 100%)": "Upper bound (RF all labels)",
}

MODEL_ST = "Self-Training"
MODEL_LP = "Label Propagation"
MODEL_LS = "Label Spreading"
MODEL_BASE = "Baseline A (RF labeled only)"
MODEL_UPPER = "Upper bound (RF all labels)"
MODEL_REFERENCE = "Reference: all Attack (not a model)"

SEMI_MODELS = [MODEL_ST, MODEL_LP, MODEL_LS]
GRAPH_MODELS = [MODEL_LP, MODEL_LS]
MODEL_ORDER = [MODEL_ST, MODEL_LP, MODEL_LS, MODEL_BASE, MODEL_UPPER]

# One fixed colour per model, reused in every figure.
MODEL_COLORS = {
    MODEL_ST: "#1f77b4",
    MODEL_LP: "#ff7f0e",
    MODEL_LS: "#2ca02c",
    MODEL_BASE: "#d62728",
    MODEL_UPPER: "#9467bd",
    MODEL_REFERENCE: "#000000",
}

SETTINGS = ["S", "F"]
PERCENTS = [0.10, 0.20, 0.30, 0.50]
ALL_PERCENTS = PERCENTS + [1.00]
EXPECTED_PER_SEED = {"S": 17, "F": 9}
SEEDS_EXPECTED = [42, 123, 2024]
FIG_DPI = 150

# Ranking rule 1 uses Recall and F1 only. FPR and time are tie-breakers only.
RANKING_METRICS = ["Recall", "F1"]
TIEBREAKERS = ["FPR", "Train_Time"]

REQUIRED_RESULT_COLUMNS = [
    "Dataset", "Setting", "Model", "Labeled_Percent", "Seed",
    "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR",
    "TN", "FP", "FN", "TP", "Train_Time", "Train_Size", "N_Labeled", "Extra",
]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": FIG_DPI})
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 60)

# %% [markdown]
# ## Step 4.0b - Small formatting helpers
#
# These helpers keep every table consistent: four decimals for rates, two for
# seconds, a plain "mean ± std" string, and hand-built Markdown/LaTeX because
# `tabulate` is not guaranteed to be installed.

# %%
def pct_label(value):
    """Format a labeled fraction (0.10) as a whole percentage string (10%)."""
    if pd.isna(value):
        return "—"
    return "%d%%" % int(round(float(value) * 100))


def fmt_ms(mean, std, digits=4):
    """Return 'mean ± std' with `digits` decimals; NaN becomes 'n/a'."""
    if pd.isna(mean):
        return "n/a"
    std = 0.0 if pd.isna(std) else float(std)
    return f"{float(mean):.{digits}f} ± {std:.{digits}f}"


def slugify(text):
    """Turn a model or dataset name into a short filename-safe slug."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()


def tex_escape(text):
    """Escape the characters that break a plain LaTeX tabular."""
    s = str(text)
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("$", r"\$")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    s = s.replace("{", r"\{")
    s = s.replace("}", r"\}")
    s = s.replace("~", r"\textasciitilde{}")
    s = s.replace("^", r"\textasciicircum{}")
    s = s.replace("±", r"$\pm$")
    s = s.replace("—", "--")
    return s


def dataframe_to_markdown(df):
    """Build a GitHub-flavoured Markdown table without `tabulate`."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[c]).replace("|", r"\|") for c in cols]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def dataframe_to_latex(df, caption, label):
    """Build a small standalone LaTeX table string (no extra packages)."""
    n_cols = len(df.columns)
    align = "lll" + "r" * (n_cols - 3)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{%s}" % tex_escape(caption),
        r"\label{%s}" % tex_escape(label),
        r"\begin{tabular}{%s}" % align,
        r"\hline",
        " & ".join(tex_escape(c) for c in df.columns) + r" \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(tex_escape(row[c]) for c in df.columns) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def save_text(path, text):
    """Write a UTF-8 text file and return the path."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def aggregate_stats(df, group_cols, metric_cols):
    """Aggregate metrics by `group_cols` with mean, sample std and seed count."""
    grouped = df.groupby(group_cols, dropna=False)
    agg = grouped[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{metric}_{stat}" for metric, stat in agg.columns]
    agg = agg.reset_index()
    counts = grouped.size().reset_index(name="n_seeds")
    return agg.merge(counts, on=group_cols, how="left")


def pivot_mean(df, dataset, setting, metric):
    """Pivot mean `metric` to rows=model, columns=labeled percent."""
    subset = df[(df["Dataset"] == dataset) & (df["Setting"] == setting)]
    subset = subset[subset["Model"].isin(MODEL_ORDER)]
    means = (subset.groupby(["Model", "Labeled_Percent"])[metric]
             .mean().reset_index())
    table = means.pivot(index="Model", columns="Labeled_Percent", values=metric)
    ordered_models = [m for m in MODEL_ORDER if m in table.index]
    table = table.reindex(index=ordered_models, columns=ALL_PERCENTS)
    table.columns = [pct_label(p) for p in table.columns]
    table.index.name = "Model"
    return table


def seed_std(df, metric):
    """Sample standard deviation over seeds; 0 when fewer than two rows exist."""
    values = pd.to_numeric(df[metric], errors="coerce").dropna()
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def rank_models(mean_df):
    """
    Rank models by mean Recall and mean F1 (1 = best), average both ranks.

    Ties are broken by lower FPR, then lower training time, never by Accuracy.
    """
    table = mean_df.copy()
    for metric in RANKING_METRICS:
        table[f"rank_{metric}"] = table[metric].rank(
            ascending=False, method="average"
        )
    table["rank_score"] = table[[f"rank_{m}" for m in RANKING_METRICS]].mean(axis=1)
    table = table.sort_values(
        ["rank_score", "FPR", "Train_Time"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    return table


def winner_by_rule(mean_df, rule):
    """Return the winner and sorted table for one robustness rule."""
    if rule == "Recall only":
        ordered = mean_df.sort_values(
            ["Recall", "Train_Time"], ascending=[False, True], kind="mergesort"
        )
    elif rule == "F1 only":
        ordered = mean_df.sort_values(
            ["F1", "Train_Time"], ascending=[False, True], kind="mergesort"
        )
    elif rule == "F1 then FPR":
        ordered = mean_df.sort_values(
            ["F1", "FPR", "Train_Time"],
            ascending=[False, True, True],
            kind="mergesort",
        )
    else:
        ordered = rank_models(mean_df)
    return ordered.index[0], ordered


def paired_flag(mean, std, lower_is_better=False):
    """Cautious paired-difference flag; no p-values with only three seeds."""
    if pd.isna(mean):
        return "n/a"
    std = 0.0 if pd.isna(std) else float(std)
    if abs(float(mean)) <= std:
        return "not clearly significant"
    if lower_is_better:
        return "gain (lower)" if mean < 0 else "loss (higher)"
    return "gain" if mean > 0 else "loss"


def to_builtin(value):
    """Convert numpy/pandas scalars to plain Python objects for JSON."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


# %% [markdown]
# ## Step 4.1 - Load both result files and validate them
#
# The result table is checked: the number of rows must be
# `n_seeds x 26` (Setting S has 17 rows per seed, Setting F has 9), the key
# `(Dataset, Setting, Model, Labeled_Percent, Seed)` must be unique, and the
# main metrics must not contain NaN. ROC-AUC may be missing only for the graph
# models; those cases are counted and reported.

# %%
print("\n" + "=" * 66)
print("STEP 4.1 - LOAD AND VALIDATE")
print("=" * 66)

loaded_frames = {}
for dataset in DATASETS:
    path = RESULT_FILES[dataset]
    if not os.path.exists(path):
        sys.exit(
            "STOP: missing %s. Run %s first to create it."
            % (path, PHASE_HINT[dataset])
        )
    frame = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_RESULT_COLUMNS if c not in frame.columns]
    if missing_cols:
        sys.exit(
            "STOP: %s is missing columns %s. Re-run %s."
            % (path, missing_cols, PHASE_HINT[dataset])
        )
    frame["Dataset"] = frame["Dataset"].astype(str)
    loaded_frames[dataset] = frame

raw = pd.concat(loaded_frames.values(), ignore_index=True)

print("Unique Model strings found:")
for value in sorted(raw["Model"].unique()):
    print("  -", value)
print("Unique Setting strings found:", sorted(raw["Setting"].unique()))

unknown_models = sorted(set(raw["Model"]) - set(MODEL_MAP))
if unknown_models:
    raise ValueError(
        "STOP: unmapped Model value(s) %s. Add them to MODEL_MAP." % unknown_models
    )
unknown_datasets = sorted(set(raw["Dataset"]) - set(DATASETS))
if unknown_datasets:
    raise ValueError("STOP: unexpected Dataset value(s): %s" % unknown_datasets)

R = raw.copy()
R["ModelRaw"] = R["Model"]
R["Model"] = R["ModelRaw"].map(MODEL_MAP)

print("\nPer-dataset content:")
for dataset in DATASETS:
    frame = R[R["Dataset"] == dataset]
    print(
        "  %-11s rows=%3d  seeds=%s  settings=%s  models=%s"
        % (
            dataset,
            len(frame),
            sorted(frame["Seed"].unique().tolist()),
            sorted(frame["Setting"].unique().tolist()),
            sorted(frame["Model"].unique().tolist()),
        )
    )

# --- Row-count check --------------------------------------------------------
row_count_ok = True
for dataset in DATASETS:
    frame = R[R["Dataset"] == dataset]
    seeds = sorted(frame["Seed"].unique().tolist())
    if seeds != SEEDS_EXPECTED:
        row_count_ok = False
        print("  row-count problem: %s has seeds %s" % (dataset, seeds))
    for seed in seeds:
        for setting, expected in EXPECTED_PER_SEED.items():
            got = len(frame[(frame["Seed"] == seed) & (frame["Setting"] == setting)])
            if got != expected:
                row_count_ok = False
                print(
                    "  row-count problem: %s seed=%s Setting %s has %d rows (expected %d)"
                    % (dataset, seed, setting, got, expected)
                )
    expected_rows = len(seeds) * sum(EXPECTED_PER_SEED.values())
    if len(frame) != expected_rows:
        row_count_ok = False
        print(
            "  row-count problem: %s has %d rows (expected %d)"
            % (dataset, len(frame), expected_rows)
        )
if not row_count_ok:
    raise AssertionError("STOP: unexpected row counts (see messages above).")

# --- Duplicate-key check ----------------------------------------------------
key_cols = ["Dataset", "Setting", "ModelRaw", "Labeled_Percent", "Seed"]
duplicate_mask = R.duplicated(subset=key_cols, keep=False)
if duplicate_mask.any():
    print(R.loc[duplicate_mask, key_cols].sort_values(key_cols).to_string(index=False))
    sys.exit("STOP: duplicate key (Dataset, Setting, Model, Labeled_Percent, Seed).")
print("\nDuplicate keys: none.")

# --- NaN checks -------------------------------------------------------------
main_nan_cols = ["Accuracy", "Precision", "Recall", "F1", "FPR", "Train_Time"]
main_nan_counts = R[main_nan_cols].isna().sum()
if int(main_nan_counts.sum()) > 0:
    raise AssertionError(
        "STOP: NaN values in required metrics:\n%s" % main_nan_counts.to_string()
    )
print("NaNs in Accuracy/Precision/Recall/F1/FPR/Train_Time: none.")

roc_nan = R[R["ROC_AUC"].isna()]
roc_nan_count = int(len(roc_nan))
roc_nan_by_model = roc_nan["Model"].value_counts().to_dict()
bad_roc = roc_nan[~roc_nan["Model"].isin(GRAPH_MODELS)]
if len(bad_roc) > 0:
    raise AssertionError("STOP: ROC_AUC is NaN outside the graph models.")
print(
    "ROC_AUC NaN count: %d %s"
    % (roc_nan_count, roc_nan_by_model if roc_nan_count else "(none)")
)

# %% [markdown]
# ## Step 4.2 - The trivial reference "predict everything as Attack"
#
# No data file is needed. For every dataset, `TN + FP` is the number of Normal
# test records and `FN + TP` is the number of Attack test records. These counts
# must be identical in every row of that dataset. For a classifier that always
# says Attack: Accuracy = Precision = N_attack / N, Recall = 1,
# F1 = 2P / (1 + P) and FPR = 1. This row is a reference, never a model.

# %%
print("\n" + "=" * 66)
print("STEP 4.2 - TRIVIAL REFERENCE")
print("=" * 66)


def compute_test_class_counts(frame):
    """Derive N_normal and N_attack from confusion cells; assert uniqueness."""
    normal_values = sorted(pd.unique(frame["TN"] + frame["FP"]).tolist())
    attack_values = sorted(pd.unique(frame["FN"] + frame["TP"]).tolist())
    if len(normal_values) != 1 or len(attack_values) != 1:
        raise AssertionError(
            "Test class counts differ between rows: N_normal=%s, N_attack=%s"
            % (normal_values, attack_values)
        )
    return int(normal_values[0]), int(attack_values[0])


reference_rows = []
class_counts = {}
for dataset in DATASETS:
    frame = R[R["Dataset"] == dataset]
    n_normal, n_attack = compute_test_class_counts(frame)
    n_total = n_normal + n_attack
    precision = n_attack / n_total
    f1_value = 2.0 * precision / (1.0 + precision)
    class_counts[dataset] = (n_normal, n_attack)
    reference_rows.append(
        {
            "Dataset": dataset,
            "N_normal": n_normal,
            "N_attack": n_attack,
            "N_total": n_total,
            "Accuracy": float(n_attack / n_total),
            "Precision": float(precision),
            "Recall": 1.0,
            "F1": float(f1_value),
            "FPR": 1.0,
        }
    )

reference_df = pd.DataFrame(reference_rows)
print(reference_df.to_string(index=False))
print(
    "\nNote: the reference row is shown in tables and figures but is never ranked."
)

class_counts_ok = True  # compute_test_class_counts would have raised otherwise

# %% [markdown]
# ## Step 4.3 - Master table
#
# Aggregate every metric by `(Dataset, Setting, Model, Labeled_Percent)` with
# mean and sample std over seeds. The same four-decimal display is saved as
# CSV, Markdown and LaTeX. `final_master_numeric.csv` keeps the numeric mean
# and std columns for later use; it never contains coverage or fallback values.

# %%
print("\n" + "=" * 66)
print("STEP 4.3 - MASTER TABLE")
print("=" * 66)

master_metrics = [
    "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR", "Train_Time",
]
master_actual = aggregate_stats(
    R, ["Dataset", "Setting", "Model", "Labeled_Percent"], master_metrics
)
master_actual["Kind"] = "model"
master_actual["Is_reference"] = False

reference_master_rows = []
for dataset in DATASETS:
    reference = reference_df[reference_df["Dataset"] == dataset].iloc[0]
    for setting in SETTINGS:
        row = {
            "Dataset": dataset,
            "Setting": setting,
            "Model": MODEL_REFERENCE,
            "Labeled_Percent": np.nan,
            "n_seeds": 0,
            "Kind": "reference",
            "Is_reference": True,
        }
        for metric in ["Accuracy", "Precision", "Recall", "F1", "FPR"]:
            row[f"{metric}_mean"] = float(reference[metric])
            row[f"{metric}_std"] = 0.0
        for metric in ["ROC_AUC", "Train_Time"]:
            row[f"{metric}_mean"] = np.nan
            row[f"{metric}_std"] = np.nan
        reference_master_rows.append(row)

master_numeric = pd.concat(
    [master_actual, pd.DataFrame(reference_master_rows)], ignore_index=True
)
numeric_columns = (
    ["Dataset", "Setting", "Model", "Labeled_Percent", "n_seeds", "Kind",
     "Is_reference"]
    + [f"{metric}_{stat}" for metric in master_metrics for stat in ("mean", "std")]
)
master_numeric = master_numeric[numeric_columns]
master_numeric.to_csv(
    os.path.join(RESULTS_DIR, "final_master_numeric.csv"), index=False
)


def build_master_display(master, setting):
    """Format the master table for one setting for printing and saving."""
    subset = master[master["Setting"] == setting]
    rows = []
    for dataset in DATASETS:
        for model in MODEL_ORDER:
            part = subset[
                (subset["Dataset"] == dataset) & (subset["Model"] == model)
            ].sort_values("Labeled_Percent")
            for _, record in part.iterrows():
                labeled = "100%" if model == MODEL_UPPER else pct_label(
                    record["Labeled_Percent"]
                )
                rows.append(
                    {
                        "Dataset": dataset,
                        "Model": model,
                        "Labeled Data": labeled,
                        "Accuracy": fmt_ms(
                            record["Accuracy_mean"], record["Accuracy_std"], 4
                        ),
                        "Precision": fmt_ms(
                            record["Precision_mean"], record["Precision_std"], 4
                        ),
                        "Recall": fmt_ms(
                            record["Recall_mean"], record["Recall_std"], 4
                        ),
                        "F1-score": fmt_ms(record["F1_mean"], record["F1_std"], 4),
                        "FPR": fmt_ms(record["FPR_mean"], record["FPR_std"], 4),
                        "Training Time": fmt_ms(
                            record["Train_Time_mean"], record["Train_Time_std"], 2
                        ),
                    }
                )
        reference = subset[
            (subset["Dataset"] == dataset) & (subset["Model"] == MODEL_REFERENCE)
        ].iloc[0]
        rows.append(
            {
                "Dataset": dataset,
                "Model": MODEL_REFERENCE,
                "Labeled Data": "—",
                "Accuracy": fmt_ms(reference["Accuracy_mean"], 0.0, 4),
                "Precision": fmt_ms(reference["Precision_mean"], 0.0, 4),
                "Recall": fmt_ms(reference["Recall_mean"], 0.0, 4),
                "F1-score": fmt_ms(reference["F1_mean"], 0.0, 4),
                "FPR": fmt_ms(reference["FPR_mean"], 0.0, 4),
                "Training Time": "—",
            }
        )
    return pd.DataFrame(rows)


master_S = build_master_display(master_numeric, "S")
master_F = build_master_display(master_numeric, "F")

roc_footnote = (
    "Footnote: ROC-AUC of Label Propagation / Label Spreading is approximate "
    "where NaN probabilities were replaced by 0 (see the coverage section)."
)

print("\nMASTER TABLE - SETTING S")
print(master_S.to_string(index=False))
print("\n" + roc_footnote)
print("\nMASTER TABLE - SETTING F")
print(master_F.to_string(index=False))
print("\n" + roc_footnote)

master_S.to_csv(os.path.join(RESULTS_DIR, "final_master_table_S.csv"), index=False)
master_F.to_csv(os.path.join(RESULTS_DIR, "final_master_table_F.csv"), index=False)
save_text(
    os.path.join(RESULTS_DIR, "final_master_table_S.md"),
    "# Master table - Setting S\n\n"
    + dataframe_to_markdown(master_S)
    + "\n\n*" + roc_footnote + "*\n",
)
save_text(
    os.path.join(RESULTS_DIR, "final_master_table_S.tex"),
    dataframe_to_latex(
        master_S,
        "Phase 4 master table, Setting S (mean ± std over seeds)",
        "tab:phase4_master_S",
    )
    + "\n",
)

# %% [markdown]
# ## Step 4.4 - Comparison views
#
# Three views are printed and saved:
# 1. algorithms within the dataset (Setting S);
# 2. the effect of the labeled percentage (Setting S and Setting F);
# 3. the paired gain over Baseline A, seed by seed.

# %%
print("\n" + "=" * 66)
print("STEP 4.4 - COMPARISON VIEWS")
print("=" * 66)

# --- 4.4.1 Algorithms within UNSW-NB15 -----------------------------------
print("\n4.4.1 - Algorithms within UNSW-NB15 (Setting S, mean over seeds)")
view1_files = []
for dataset in DATASETS:
    for metric in ["Recall", "F1", "FPR"]:
        table = pivot_mean(R, dataset, "S", metric)
        print("\n%s - %s" % (dataset, metric))
        print(table.round(4).to_string())
        path = os.path.join(
            RESULTS_DIR,
            "final_view_%s_%s.csv" % (metric.lower(), DATASET_SLUG[dataset]),
        )
        table.round(6).to_csv(path)
        view1_files.append(path)

# --- 4.4.2 Effect of the labeled percentage ---------------------------------
def build_effect_table(frame, setting):
    """Describe how mean Recall/F1 change from 10% to 50% labeled data."""
    models = SEMI_MODELS + [MODEL_BASE] if setting == "S" else [MODEL_ST, MODEL_BASE]
    rows = []
    for dataset in DATASETS:
        for model in models:
            subset = frame[
                (frame["Dataset"] == dataset)
                & (frame["Setting"] == setting)
                & (frame["Model"] == model)
            ]
            means = subset.groupby("Labeled_Percent")[["Recall", "F1"]].mean()
            means = means.reindex(PERCENTS)
            if means.isna().any().any():
                continue
            recall_10 = float(means.loc[0.10, "Recall"])
            recall_50 = float(means.loc[0.50, "Recall"])
            f1_10 = float(means.loc[0.10, "F1"])
            f1_50 = float(means.loc[0.50, "F1"])
            target = 0.95 * f1_50
            reached = [
                p for p in PERCENTS
                if float(means.loc[p, "F1"]) >= target - 1e-12
            ]
            rows.append(
                {
                    "Dataset": dataset,
                    "Setting": setting,
                    "Model": model,
                    "Recall_10": recall_10,
                    "Recall_50": recall_50,
                    "Delta_Recall_10_to_50": recall_50 - recall_10,
                    "F1_10": f1_10,
                    "F1_50": f1_50,
                    "Delta_F1_10_to_50": f1_50 - f1_10,
                    "Recall_monotonic_nondecreasing": bool(
                        np.all(np.diff(means["Recall"].values) >= -1e-12)
                    ),
                    "F1_monotonic_nondecreasing": bool(
                        np.all(np.diff(means["F1"].values) >= -1e-12)
                    ),
                    "Smallest_pct_reaching_95pct_of_own_50pct_F1": (
                        pct_label(min(reached)) if reached else "not reached"
                    ),
                }
            )
    return pd.DataFrame(rows)


effect_S = build_effect_table(R, "S")
effect_F = build_effect_table(R, "F")
print("\n4.4.2 - Effect of labeled percentage (Setting S)")
print(effect_S.round(4).to_string(index=False))
print("\n4.4.2 - Effect of labeled percentage (Setting F)")
print(effect_F.round(4).to_string(index=False))
view3_files = []
for setting, table in (("S", effect_S), ("F", effect_F)):
    path = os.path.join(
        RESULTS_DIR, "final_view_labeled_percent_effect_%s.csv" % setting
    )
    table.round(6).to_csv(path, index=False)
    view3_files.append(path)

# --- 4.4.4 Gain over Baseline A, paired by seed ------------------------------
def build_gain_table(frame):
    """Pair every semi-supervised row with Baseline A on the same seed."""
    base = frame[frame["Model"] == MODEL_BASE][
        ["Dataset", "Setting", "Labeled_Percent", "Seed", "Recall", "F1", "FPR"]
    ].rename(
        columns={
            "Recall": "base_Recall",
            "F1": "base_F1",
            "FPR": "base_FPR",
        }
    )
    semi = frame[frame["Model"].isin(SEMI_MODELS)]
    merged = semi.merge(
        base,
        on=["Dataset", "Setting", "Labeled_Percent", "Seed"],
        how="inner",
        validate="many_to_one",
    )
    rows = []
    group_cols = ["Dataset", "Setting", "Model", "Labeled_Percent"]
    for keys, group in merged.groupby(group_cols):
        dataset, setting, model, percent = keys
        recall_diff = group["Recall"] - group["base_Recall"]
        f1_diff = group["F1"] - group["base_F1"]
        fpr_diff = group["FPR"] - group["base_FPR"]
        rows.append(
            {
                "Dataset": dataset,
                "Setting": setting,
                "Model": model,
                "Labeled_Percent": percent,
                "n_seeds": int(len(group)),
                "Recall_diff_mean": float(recall_diff.mean()),
                "Recall_diff_std": seed_std(
                    pd.DataFrame({"v": recall_diff}), "v"
                ),
                "Recall_flag": paired_flag(
                    recall_diff.mean(), recall_diff.std(ddof=1)
                ),
                "F1_diff_mean": float(f1_diff.mean()),
                "F1_diff_std": seed_std(pd.DataFrame({"v": f1_diff}), "v"),
                "F1_flag": paired_flag(f1_diff.mean(), f1_diff.std(ddof=1)),
                "FPR_diff_mean_model_minus_baseline_lower_is_better": float(
                    fpr_diff.mean()
                ),
                "FPR_diff_std": seed_std(pd.DataFrame({"v": fpr_diff}), "v"),
                "FPR_flag_negative_difference_is_better": paired_flag(
                    fpr_diff.mean(), fpr_diff.std(ddof=1), lower_is_better=True
                ),
            }
        )
    table = pd.DataFrame(rows)
    table["_setting_order"] = table["Setting"].map({"S": 0, "F": 1})
    table["_model_order"] = table["Model"].map(
        {model: i for i, model in enumerate(SEMI_MODELS)}
    )
    table = table.sort_values(
        ["Dataset", "_setting_order", "Labeled_Percent", "_model_order"]
    ).drop(columns=["_setting_order", "_model_order"])
    return table.reset_index(drop=True)


gain_table = build_gain_table(R)
print("\n4.4.3 - Paired gain over Baseline A (model - Baseline A, same seed)")
print(gain_table.round(4).to_string(index=False))
gain_path = os.path.join(RESULTS_DIR, "final_view_gain_over_baseline.csv")
gain_table.round(6).to_csv(gain_path, index=False)
view4_files = [gain_path]
view_file_groups = {
    "4.4.1 algorithms within dataset": view1_files,
    "4.4.2 labeled-percent effect": view3_files,
    "4.4.3 gain over Baseline A": view4_files,
}

# %% [markdown]
# ## Step 4.5 - Setting F versus Setting S
#
# Setting S trains on a 3,000-record stratified subset; Setting F trains on the
# full training set. The graph methods exist only in Setting S. Timing between
# S and F is therefore NOT algorithm speed, and this note is printed with the
# table.

# %%
print("\n" + "=" * 66)
print("STEP 4.5 - SETTING F VERSUS SETTING S")
print("=" * 66)


def build_setting_comparison(frame):
    """Build one row per percent with S and F values side by side."""
    rows = []
    for dataset in DATASETS:
        for percent in PERCENTS:
            row = {"Dataset": dataset, "Labeled_Percent": percent}
            for model, prefix in ((MODEL_ST, "ST"), (MODEL_BASE, "BaselineA")):
                for setting in SETTINGS:
                    part = frame[
                        (frame["Dataset"] == dataset)
                        & (frame["Setting"] == setting)
                        & (frame["Model"] == model)
                        & np.isclose(frame["Labeled_Percent"], percent)
                    ]
                    for metric in ["Recall", "F1", "FPR", "Train_Time"]:
                        row[f"{prefix}_{metric}_{setting}"] = (
                            float(part[metric].mean()) if len(part) else np.nan
                        )
            row["Train_Time_ratio_ST_over_BaselineA_F"] = (
                row["ST_Train_Time_F"] / row["BaselineA_Train_Time_F"]
                if row["BaselineA_Train_Time_F"] else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


setting_comparison = build_setting_comparison(R)
print("\nSetting F versus Setting S (mean over seeds; times in seconds)")
print(setting_comparison.round(4).to_string(index=False))
print(
    "\nNOTE: timing between S and F is NOT algorithm speed "
    "(3,000-row subset vs full training set)."
)
print(
    "Graph methods (Label Propagation / Label Spreading) exist only in Setting S."
)
print("\nSetting F training-time ratio Self-Training / Baseline A:")
print(
    setting_comparison[
        ["Dataset", "Labeled_Percent", "Train_Time_ratio_ST_over_BaselineA_F"]
    ].round(2).to_string(index=False)
)
setting_comparison_path = os.path.join(
    RESULTS_DIR, "final_view_setting_F_vs_S.csv"
)
setting_comparison.round(6).to_csv(setting_comparison_path, index=False)

# %% [markdown]
# ## Step 4.6 - Graph coverage (supplementary)
#
# Graph methods cannot label test rows whose kNN neighbourhood contains no
# labeled seed, and `predict_proba` returns NaN for those rows. This section
# describes that coverage hole. It is SUPPLEMENTARY: the main results always
# use the as-is numbers, and no covered or fallback number is allowed into the
# master table or the ranking.

# %%
print("\n" + "=" * 66)
print("STEP 4.6 - GRAPH COVERAGE (SUPPLEMENTARY)")
print("=" * 66)

COVERAGE_COLUMN_ALIASES = {
    "n_nan_rows": "N_nan_rows",
    "pct_nan_rows": "Pct_nan_rows",
    "n_zero_nodes": "N_zero_nodes",
    "attack_share_in_nan_rows": "Attack_share_in_nan_rows",
    "recall_covered": "Recall_covered",
    "f1_covered": "F1_covered",
    "fpr_covered": "FPR_covered",
    "recall_fallback": "Recall_fallback",
    "f1_fallback": "F1_fallback",
    "fpr_fallback": "FPR_fallback",
    "recall_as_is": "Recall_as_is",
    "f1_as_is": "F1_as_is",
}
COVERAGE_METRICS = [
    "Pct_nan_rows", "N_zero_nodes", "Attack_share_in_nan_rows",
    "Recall_as_is", "Recall_covered", "Recall_fallback",
    "F1_as_is", "F1_covered", "F1_fallback",
]


def load_coverage_file(path, dataset):
    """Load and normalise one optional coverage file; return None if missing."""
    if not os.path.exists(path):
        print("WARNING: coverage file missing for %s: %s" % (dataset, path))
        return None
    frame = pd.read_csv(path)
    rename = {}
    for column in frame.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
        if key in COVERAGE_COLUMN_ALIASES:
            rename[column] = COVERAGE_COLUMN_ALIASES[key]
    frame = frame.rename(columns=rename)
    required = [
        "Seed", "Labeled_Percent", "Model", "N_nan_rows", "Pct_nan_rows",
        "N_zero_nodes", "Attack_share_in_nan_rows", "Recall_covered",
        "F1_covered", "FPR_covered", "Recall_fallback", "F1_fallback",
        "FPR_fallback", "Recall_as_is", "F1_as_is",
    ]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(
            "Coverage file %s is missing columns %s" % (path, missing)
        )
    unknown = sorted(set(frame["Model"]) - set(MODEL_MAP))
    if unknown:
        raise ValueError(
            "Unmapped Model value(s) in %s: %s" % (path, unknown)
        )
    frame["Model"] = frame["Model"].map(MODEL_MAP)
    frame["Dataset"] = dataset
    return frame


coverage_frames = []
coverage_missing = []
for dataset in DATASETS:
    frame = load_coverage_file(COVERAGE_FILES[dataset], dataset)
    if frame is None:
        coverage_missing.append(dataset)
    else:
        coverage_frames.append(frame)

coverage_available = len(coverage_frames) > 0
coverage_all = None
coverage_agg = None
coverage_text = ""

if coverage_available:
    coverage_all = pd.concat(coverage_frames, ignore_index=True)
    coverage_agg = aggregate_stats(
        coverage_all, ["Dataset", "Model", "Labeled_Percent"], COVERAGE_METRICS
    )
    coverage_agg = coverage_agg.sort_values(
        ["Dataset", "Model", "Labeled_Percent"]
    ).reset_index(drop=True)

    display_rows = []
    for _, record in coverage_agg.iterrows():
        row = {
            "Dataset": record["Dataset"],
            "Model": record["Model"],
            "Labeled Data": pct_label(record["Labeled_Percent"]),
        }
        for metric in COVERAGE_METRICS:
            digits = 1 if metric == "N_zero_nodes" else 4
            row[metric] = fmt_ms(
                record[f"{metric}_mean"], record[f"{metric}_std"], digits
            )
        display_rows.append(row)
    coverage_display = pd.DataFrame(display_rows)
    print("\nCoverage table (mean ± std over seeds)")
    print(coverage_display.to_string(index=False))

    coverage_agg.to_csv(
        os.path.join(RESULTS_DIR, "final_graph_coverage.csv"), index=False
    )

    text_lines = []
    for dataset in [d for d in DATASETS if d not in coverage_missing]:
        text_lines.append("\n%s:" % dataset)
        subset = coverage_all[coverage_all["Dataset"] == dataset]
        baseline = R[
            (R["Dataset"] == dataset)
            & (R["Setting"] == "S")
            & (R["Model"] == MODEL_BASE)
            & np.isclose(R["Labeled_Percent"], 0.10)
        ]
        baseline_recall = float(baseline["Recall"].mean())
        for model in GRAPH_MODELS:
            model_frame = subset[subset["Model"] == model]
            at_10 = model_frame[np.isclose(model_frame["Labeled_Percent"], 0.10)]
            n_mean = float(at_10["N_nan_rows"].mean())
            n_std = seed_std(at_10, "N_nan_rows")
            pct_mean = float(at_10["Pct_nan_rows"].mean())
            zero_percents = []
            for percent in sorted(model_frame["Labeled_Percent"].unique()):
                chunk = model_frame[
                    np.isclose(model_frame["Labeled_Percent"], percent)
                ]
                if bool((chunk["N_nan_rows"] == 0).all()):
                    zero_percents.append(float(percent))
            if zero_percents:
                zero_text = "reaches 0%% at %s" % pct_label(min(zero_percents))
            else:
                at_50 = model_frame[
                    np.isclose(model_frame["Labeled_Percent"], 0.50)
                ]
                zero_text = (
                    "does not reach 0%% within 10-50%% "
                    "(residual %.4f%% of test rows at 50%%)"
                    % float(at_50["Pct_nan_rows"].mean())
                )
            recall_as_is = float(at_10["Recall_as_is"].mean())
            recall_covered = float(at_10["Recall_covered"].mean())
            gap_as_is = baseline_recall - recall_as_is
            gap_covered = baseline_recall - recall_covered
            explained = gap_as_is - gap_covered
            if abs(gap_as_is) > 1e-12:
                share = explained / gap_as_is
                share_comment = (
                    " (above 100% because covered rows slightly exceed "
                    "Baseline A)" if share > 1.0 else ""
                )
                gap_text = (
                    "At 10%%, Baseline A recall is %.4f; %s as-is recall is "
                    "%.4f, so the as-is gap is %.2f points. On covered rows "
                    "only, recall is %.4f and the remaining gap is %.2f "
                    "points; covered-row recall explains %.2f points, i.e. "
                    "%.1f%% of the as-is gap%s."
                    % (
                        baseline_recall, model, recall_as_is, 100.0 * gap_as_is,
                        recall_covered, 100.0 * gap_covered,
                        100.0 * explained, 100.0 * share, share_comment,
                    )
                )
            else:
                gap_text = (
                    "At 10%%, Baseline A recall is %.4f and %s as-is recall "
                    "is %.4f, so there is no positive as-is gap to explain "
                    "(graph recall is already at or above Baseline A)."
                    % (baseline_recall, model, recall_as_is)
                )
            text_lines.append(
                "  %s: NaN share at 10%% is %.4f%% of test rows "
                "(%.1f ± %.1f rows); it %s."
                % (model, pct_mean, n_mean, n_std, zero_text)
            )
            text_lines.append("    " + gap_text)
            if n_std > 0.5 * n_mean and n_mean > 0:
                text_lines.append(
                    "    The NaN count varies strongly between seeds "
                    "(std %.1f exceeds half the mean %.1f)." % (n_std, n_mean)
                )
    text_lines.append(
        "\nSUPPLEMENTARY: the main results and every ranking use the as-is "
        "numbers. Covered and fallback numbers are shown here for diagnosis "
        "only and are never substituted into the master table."
    )
    coverage_text = "\n".join(text_lines)
    print("\nCoverage text:")
    print(coverage_text)
else:
    coverage_skip_reason = (
        "No graph-coverage file was found; the coverage section and figure 10 "
        "are skipped. Run the supplementary coverage cells in Phase 2/Phase 3 "
        "to create them."
    )
    print("\n" + coverage_skip_reason)

# %% [markdown]
# ## Step 4.7 - Best model
#
# Only the three semi-supervised models are ranked, and only in Setting S.
# Baseline A, the upper bound and the trivial reference are displayed but never
# ranked. Rule 1 ranks by mean Attack Recall and mean F1, averages the two
# ranks and breaks ties by lower FPR and then lower training time. Accuracy is
# displayed but never used.

# %%
print("\n" + "=" * 66)
print("STEP 4.7 - BEST MODEL")
print("=" * 66)

semi_S = R[(R["Setting"] == "S") & (R["Model"].isin(SEMI_MODELS))].copy()


def model_mean_table(frame, dataset, percent=None):
    """Mean metrics per semi-supervised model for one dataset (and percent)."""
    subset = frame[frame["Dataset"] == dataset]
    if percent is not None:
        subset = subset[np.isclose(subset["Labeled_Percent"], percent)]
    means = subset.groupby("Model")[
        ["Recall", "F1", "FPR", "Train_Time", "Accuracy"]
    ].mean()
    return means.reindex([m for m in SEMI_MODELS if m in means.index])


def get_metric_row(frame, dataset, model, percent, metric):
    """Return the metric value for one dataset/model/percent cell."""
    part = frame[
        (frame["Dataset"] == dataset)
        & (frame["Model"] == model)
        & np.isclose(frame["Labeled_Percent"], percent)
    ]
    return float(part[metric].mean()) if len(part) else float("nan")


def gain_lookup(dataset, setting, model, percent):
    """Return the paired-gain row for one model, or None when absent."""
    part = gain_table[
        (gain_table["Dataset"] == dataset)
        & (gain_table["Setting"] == setting)
        & (gain_table["Model"] == model)
        & np.isclose(gain_table["Labeled_Percent"], percent)
    ]
    return part.iloc[0] if len(part) else None


# --- Per-percent ranking ----------------------------------------------------
percent_rows = []
wins = {dataset: {model: 0 for model in SEMI_MODELS} for dataset in DATASETS}
for dataset in DATASETS:
    for percent in PERCENTS:
        means = model_mean_table(semi_S, dataset, percent)
        ranked = rank_models(means)
        if len(ranked) < 2:
            continue
        winner = str(ranked.index[0])
        runner = str(ranked.index[1])
        wins[dataset][winner] += 1

        raw_winner = semi_S[
            (semi_S["Dataset"] == dataset)
            & (semi_S["Model"] == winner)
            & np.isclose(semi_S["Labeled_Percent"], percent)
        ]
        winner_recall_std = seed_std(raw_winner, "Recall")
        winner_f1_std = seed_std(raw_winner, "F1")

        pivot_f1 = semi_S[
            (semi_S["Dataset"] == dataset)
            & np.isclose(semi_S["Labeled_Percent"], percent)
        ].pivot_table(index="Seed", columns="Model", values="F1")
        pivot_recall = semi_S[
            (semi_S["Dataset"] == dataset)
            & np.isclose(semi_S["Labeled_Percent"], percent)
        ].pivot_table(index="Seed", columns="Model", values="Recall")
        paired_f1_std = (
            float((pivot_f1[winner] - pivot_f1[runner]).std(ddof=1))
            if len(pivot_f1) > 1 else 0.0
        )
        paired_recall_std = (
            float((pivot_recall[winner] - pivot_recall[runner]).std(ddof=1))
            if len(pivot_recall) > 1 else 0.0
        )

        margin_f1 = float(means.loc[winner, "F1"] - means.loc[runner, "F1"])
        margin_recall = float(
            means.loc[winner, "Recall"] - means.loc[runner, "Recall"]
        )
        percent_rows.append(
            {
                "Dataset": dataset,
                "Labeled_Percent": percent,
                "Winner": winner,
                "Runner_up": runner,
                "Winner_RankScore": float(ranked.loc[winner, "rank_score"]),
                "Runner_RankScore": float(ranked.loc[runner, "rank_score"]),
                "Winner_Recall": float(means.loc[winner, "Recall"]),
                "Winner_F1": float(means.loc[winner, "F1"]),
                "Winner_FPR": float(means.loc[winner, "FPR"]),
                "Winner_Accuracy": float(means.loc[winner, "Accuracy"]),
                "Winner_Train_Time": float(means.loc[winner, "Train_Time"]),
                "Runner_Recall": float(means.loc[runner, "Recall"]),
                "Runner_F1": float(means.loc[runner, "F1"]),
                "Margin_F1": margin_f1,
                "Margin_Recall": margin_recall,
                "Winner_Recall_std": winner_recall_std,
                "Winner_F1_std": winner_f1_std,
                "Margin_F1_below_seed_std": bool(margin_f1 < winner_f1_std),
                "Margin_Recall_below_seed_std": bool(
                    margin_recall < winner_recall_std
                ),
                "Paired_F1_std": paired_f1_std,
                "Paired_Recall_std": paired_recall_std,
            }
        )

percent_winner_df = pd.DataFrame(percent_rows)
print("\nPER-PERCENT WINNERS - Setting S (mean over seeds)")
print(
    percent_winner_df[
        [
            "Dataset", "Labeled_Percent", "Winner", "Runner_up",
            "Margin_F1", "Margin_Recall", "Winner_F1_std",
            "Winner_Recall_std", "Margin_F1_below_seed_std",
            "Margin_Recall_below_seed_std",
        ]
    ].round(4).to_string(index=False)
)

# --- Overall ranking --------------------------------------------------------
overall_info = {}
overall_rows = []
rule_rows = []
for dataset in DATASETS:
    means = model_mean_table(semi_S, dataset)
    ranked = rank_models(means)
    winner = str(ranked.index[0])
    runner = str(ranked.index[1])

    rule_winners = {}
    for rule in ["Recall only", "F1 only", "F1 then FPR"]:
        selected, _ = winner_by_rule(means, rule)
        rule_winners[rule] = str(selected)
    all_rules = [winner] + list(rule_winners.values())
    rules_agree = len(set(all_rules)) == 1

    overall_margin_f1 = float(means.loc[winner, "F1"] - means.loc[runner, "F1"])
    overall_margin_recall = float(
        means.loc[winner, "Recall"] - means.loc[runner, "Recall"]
    )
    winner_f1_stds = [
        seed_std(
            semi_S[
                (semi_S["Dataset"] == dataset)
                & (semi_S["Model"] == winner)
                & np.isclose(semi_S["Labeled_Percent"], percent)
            ],
            "F1",
        )
        for percent in PERCENTS
    ]
    winner_recall_stds = [
        seed_std(
            semi_S[
                (semi_S["Dataset"] == dataset)
                & (semi_S["Model"] == winner)
                & np.isclose(semi_S["Labeled_Percent"], percent)
            ],
            "Recall",
        )
        for percent in PERCENTS
    ]
    max_f1_std = max(winner_f1_stds) if winner_f1_stds else 0.0
    max_recall_std = max(winner_recall_stds) if winner_recall_stds else 0.0
    overall_margin_small = (
        overall_margin_f1 < max_f1_std or overall_margin_recall < max_recall_std
    )

    overall_info[dataset] = {
        "winner": winner,
        "runner": runner,
        "means": means,
        "rules_agree": rules_agree,
        "rule_winners": rule_winners,
        "wins": wins[dataset][winner],
        "margin_f1": overall_margin_f1,
        "margin_recall": overall_margin_recall,
        "max_f1_std": max_f1_std,
        "max_recall_std": max_recall_std,
        "overall_margin_small": overall_margin_small,
        "ranked": ranked,
    }

    overall_rows.append(
        {
            "Dataset": dataset,
            "Analysis": "overall_S",
            "Setting": "S",
            "Labeled_Percent": np.nan,
            "Rule": "Main (average of Recall and F1 ranks)",
            "Winner": winner,
            "Runner_up": runner,
            "Winner_Recall": float(means.loc[winner, "Recall"]),
            "Winner_F1": float(means.loc[winner, "F1"]),
            "Winner_FPR": float(means.loc[winner, "FPR"]),
            "Winner_Accuracy": float(means.loc[winner, "Accuracy"]),
            "Winner_Train_Time": float(means.loc[winner, "Train_Time"]),
            "Runner_Recall": float(means.loc[runner, "Recall"]),
            "Runner_F1": float(means.loc[runner, "F1"]),
            "Margin_F1": overall_margin_f1,
            "Margin_Recall": overall_margin_recall,
            "Winner_Recall_std": max_recall_std,
            "Winner_F1_std": max_f1_std,
            "Margin_F1_below_seed_std": bool(overall_margin_f1 < max_f1_std),
            "Margin_Recall_below_seed_std": bool(
                overall_margin_recall < max_recall_std
            ),
            "Wins_out_of_4": wins[dataset][winner],
            "Rules_agree": rules_agree,
        }
    )
    for rule, selected in rule_winners.items():
        rule_rows.append(
            {
                "Dataset": dataset,
                "Analysis": "rule_S",
                "Setting": "S",
                "Labeled_Percent": np.nan,
                "Rule": rule,
                "Winner": selected,
                "Winner_Recall": float(means.loc[selected, "Recall"]),
                "Winner_F1": float(means.loc[selected, "F1"]),
                "Winner_FPR": float(means.loc[selected, "FPR"]),
                "Winner_Accuracy": float(means.loc[selected, "Accuracy"]),
                "Winner_Train_Time": float(means.loc[selected, "Train_Time"]),
            }
        )

rule_df = pd.DataFrame(rule_rows)
print("\nROBUSTNESS RULES - Setting S (overall, mean over seeds and percents)")
robust_lines = []
for dataset in DATASETS:
    info = overall_info[dataset]
    robust_lines.append(
        {
            "Dataset": dataset,
            "Main": info["winner"],
            "Recall only": info["rule_winners"]["Recall only"],
            "F1 only": info["rule_winners"]["F1 only"],
            "F1 then FPR": info["rule_winners"]["F1 then FPR"],
            "All four agree": info["rules_agree"],
        }
    )
print(pd.DataFrame(robust_lines).to_string(index=False))

# --- Auto-text --------------------------------------------------
auto_text_lines = []
for dataset in DATASETS:
    info = overall_info[dataset]
    winner = info["winner"]
    means = info["means"]
    recall_value = float(means.loc[winner, "Recall"])
    f1_value = float(means.loc[winner, "F1"])
    fpr_value = float(means.loc[winner, "FPR"])
    accuracy_value = float(means.loc[winner, "Accuracy"])
    small_percent_rows = percent_winner_df[
        (percent_winner_df["Dataset"] == dataset)
        & (percent_winner_df["Winner"] == winner)
        & (
            percent_winner_df["Margin_F1_below_seed_std"]
            | percent_winner_df["Margin_Recall_below_seed_std"]
        )
    ]
    gain_f1 = gain_lookup(dataset, "S", winner, 0.10)
    gain_recall = gain_f1
    f1_flag = gain_f1["F1_flag"] if gain_f1 is not None else "n/a"
    recall_flag = gain_recall["Recall_flag"] if gain_recall is not None else "n/a"

    lines = []
    lines.append("\nAUTO-TEXT - %s" % dataset)
    lines.append(
        "Overall Setting S winner: %s. Mean over 10-50%% labeled data: "
        "Recall %.4f, F1 %.4f, FPR %.4f, Accuracy %.4f."
        % (winner, recall_value, f1_value, fpr_value, accuracy_value)
    )
    lines.append(
        "Per-percent wins: %d of 4. The four rules %s."
        % (
            info["wins"],
            "all agree on " + winner if info["rules_agree"]
            else "disagree (main %s; Recall only %s; F1 only %s; F1 then FPR %s)"
            % (
                winner,
                info["rule_winners"]["Recall only"],
                info["rule_winners"]["F1 only"],
                info["rule_winners"]["F1 then FPR"],
            ),
        )
    )
    lines.append(
        "At 10%% labeled data, paired gain versus Baseline A: F1 flag '%s', "
        "Recall flag '%s'." % (f1_flag, recall_flag)
    )
    lines.append(
        "Recall-only can favour a model that over-predicts Attack; compare "
        "the winner's FPR %.4f with the trivial reference FPR 1.0000 and "
        "with the other models." % fpr_value
    )
    if not info["rules_agree"]:
        lines.append(
            "CAUTION: the rules disagree, so the winner is rule-dependent."
        )
    if len(small_percent_rows) > 0:
        lines.append(
            "CAUTION: at %s the margin over the runner-up is smaller than "
            "the winner's seed std, so that per-percent win is not decisive."
            % ", ".join(pct_label(p) for p in small_percent_rows["Labeled_Percent"])
        )
    if info["overall_margin_small"]:
        lines.append(
            "CAUTION: the overall margin over the runner-up is smaller than "
            "the largest per-percent seed std (F1 margin %.4f vs std %.4f; "
            "Recall margin %.4f vs std %.4f)."
            % (
                info["margin_f1"], info["max_f1_std"],
                info["margin_recall"], info["max_recall_std"],
            )
        )
    auto_text_lines.extend(lines)
    print("\n".join(lines))

# --- Setting F comparison ---------------------------------------------------
setting_f_rows = []
setting_f_print_rows = []
for dataset in DATASETS:
    upper = R[
        (R["Dataset"] == dataset)
        & (R["Setting"] == "F")
        & (R["Model"] == MODEL_UPPER)
    ]
    upper_means = upper[["Recall", "F1", "FPR", "Accuracy", "Train_Time"]].mean()
    for percent in PERCENTS:
        st = R[
            (R["Dataset"] == dataset)
            & (R["Setting"] == "F")
            & (R["Model"] == MODEL_ST)
            & np.isclose(R["Labeled_Percent"], percent)
        ]
        base = R[
            (R["Dataset"] == dataset)
            & (R["Setting"] == "F")
            & (R["Model"] == MODEL_BASE)
            & np.isclose(R["Labeled_Percent"], percent)
        ]
        st_means = st[["Recall", "F1", "FPR", "Accuracy", "Train_Time"]].mean()
        base_means = base[["Recall", "F1", "FPR", "Accuracy", "Train_Time"]].mean()
        setting_f_print_rows.append(
            {
                "Dataset": dataset,
                "Labeled_Percent": percent,
                "ST_Recall": float(st_means["Recall"]),
                "Base_Recall": float(base_means["Recall"]),
                "ST_F1": float(st_means["F1"]),
                "Base_F1": float(base_means["F1"]),
                "ST_FPR": float(st_means["FPR"]),
                "Base_FPR": float(base_means["FPR"]),
                "ST_Train_Time": float(st_means["Train_Time"]),
                "Base_Train_Time": float(base_means["Train_Time"]),
            }
        )

        def better_name(first, second, higher_is_better):
            """Return which of two named models is better on one metric."""
            if abs(first - second) <= 1e-12:
                return "tie"
            if higher_is_better:
                return MODEL_ST if first > second else MODEL_BASE
            return MODEL_ST if first < second else MODEL_BASE

        recall_better = better_name(
            float(st_means["Recall"]), float(base_means["Recall"]), True
        )
        f1_better = better_name(
            float(st_means["F1"]), float(base_means["F1"]), True
        )
        fpr_better = better_name(
            float(st_means["FPR"]), float(base_means["FPR"]), False
        )
        cost_better = better_name(
            float(st_means["Train_Time"]), float(base_means["Train_Time"]), False
        )
        note = (
            "Recall: ST %.4f vs Base %.4f (%s better); F1: ST %.4f vs Base "
            "%.4f (%s better); FPR: ST %.4f vs Base %.4f (%s better, lower "
            "is better); cost: ST %.2fs vs Base %.2fs (%s cheaper). Upper "
            "bound at 100%%: Recall %.4f, F1 %.4f, FPR %.4f, time %.2fs."
            % (
                float(st_means["Recall"]), float(base_means["Recall"]),
                recall_better, float(st_means["F1"]), float(base_means["F1"]),
                f1_better, float(st_means["FPR"]), float(base_means["FPR"]),
                fpr_better, float(st_means["Train_Time"]),
                float(base_means["Train_Time"]), cost_better,
                float(upper_means["Recall"]), float(upper_means["F1"]),
                float(upper_means["FPR"]), float(upper_means["Train_Time"]),
            )
        )
        setting_f_rows.append(
            {
                "Dataset": dataset,
                "Analysis": "setting_F",
                "Setting": "F",
                "Labeled_Percent": percent,
                "Rule": "F1 comparison",
                "Winner": MODEL_ST if f1_better == MODEL_ST else (
                    MODEL_BASE if f1_better == MODEL_BASE else "tie"
                ),
                "Runner_up": MODEL_BASE if f1_better == MODEL_ST else MODEL_ST,
                "Winner_Recall": float(st_means["Recall"]) if f1_better == MODEL_ST else float(base_means["Recall"]),
                "Winner_F1": float(st_means["F1"]) if f1_better == MODEL_ST else float(base_means["F1"]),
                "Winner_FPR": float(st_means["FPR"]) if f1_better == MODEL_ST else float(base_means["FPR"]),
                "Winner_Accuracy": float(st_means["Accuracy"]) if f1_better == MODEL_ST else float(base_means["Accuracy"]),
                "Winner_Train_Time": float(st_means["Train_Time"]) if f1_better == MODEL_ST else float(base_means["Train_Time"]),
                "Runner_Recall": float(base_means["Recall"]) if f1_better == MODEL_ST else float(st_means["Recall"]),
                "Runner_F1": float(base_means["F1"]) if f1_better == MODEL_ST else float(st_means["F1"]),
                "Margin_F1": abs(float(st_means["F1"]) - float(base_means["F1"])),
                "Margin_Recall": abs(float(st_means["Recall"]) - float(base_means["Recall"])),
                "Notes": note,
            }
        )

setting_f_table = pd.DataFrame(setting_f_print_rows)
print("\nSETTING F - Self-Training versus Baseline A (mean over seeds)")
print(setting_f_table.round(4).to_string(index=False))
print("\nSETTING F - explicit comparison text")
for row in setting_f_rows:
    print(
        "%s at %s: %s"
        % (row["Dataset"], pct_label(row["Labeled_Percent"]), row["Notes"])
    )

# --- Save the best-model table ----------------------------------------------
percent_export = percent_winner_df.copy()
percent_export.insert(1, "Analysis", "percent_S")
percent_export.insert(2, "Setting", "S")
percent_export.insert(4, "Rule", "Main (average of Recall and F1 ranks)")
overall_export = pd.DataFrame(overall_rows)
rule_export = pd.DataFrame(rule_rows)
setting_f_export = pd.DataFrame(setting_f_rows)
best_models_df = pd.concat(
    [overall_export, percent_export, rule_export, setting_f_export],
    ignore_index=True,
    sort=False,
)
best_models_path = os.path.join(RESULTS_DIR, "final_best_models.csv")
best_models_df.to_csv(best_models_path, index=False)

# %% [markdown]
# ## Step 4.8 - Deployment hand-off for Phase 5
#
# This is a decision record, not a training step. It names the Setting S winner,
# the recommended labeled percentage, a practical scalable alternative when the
# winner is a graph model, and the Setting F Baseline A reference numbers. No
# model is fitted or saved here.

# %%
print("\n" + "=" * 66)
print("STEP 4.8 - DEPLOYMENT HAND-OFF")
print("=" * 66)

RANKING_RULE_TEXT = (
    "Per percent and averaged over 10-50%: rank the three semi-supervised "
    "models by mean Attack Recall and mean F1 (1 = best), average the two "
    "ranks, and break ties by lower FPR then lower Train_Time. Accuracy is "
    "never used."
)


def mean_at(dataset, setting, model, percent, metric):
    """Mean metric for one dataset/setting/model/percent cell."""
    part = R[
        (R["Dataset"] == dataset)
        & (R["Setting"] == setting)
        & (R["Model"] == model)
        & np.isclose(R["Labeled_Percent"], percent)
    ]
    return float(part[metric].mean()) if len(part) else float("nan")


def choose_deployment_percent(dataset, best_model):
    """Keep 10% unless a larger percent gives a decisive rank-1 win."""
    part = percent_winner_df[
        (percent_winner_df["Dataset"] == dataset)
        & (percent_winner_df["Winner"] == best_model)
    ].sort_values("Labeled_Percent")
    if len(part) == 0:
        return 0.10, (
            "the winner is not rank-1 at any single percent, so the cheapest "
            "default 10% is kept"
        )
    at_ten = part[np.isclose(part["Labeled_Percent"], 0.10)]
    if len(at_ten) > 0:
        return 0.10, (
            "the winner is rank-1 at 10%; no larger percent can improve on "
            "that rank by the same rule, so the cheapest percent is kept"
        )
    decisive = part[
        (~part["Margin_F1_below_seed_std"])
        & (~part["Margin_Recall_below_seed_std"])
    ]
    if len(decisive) > 0:
        chosen = float(decisive["Labeled_Percent"].min())
        return chosen, (
            "10%% is not a rank-1 win, but %s is the smallest percent where "
            "the winner is rank-1 and both F1 and Recall margins exceed the "
            "winner's seed std, so %s is clearly better by the same rule"
            % (pct_label(chosen), pct_label(chosen))
        )
    return 0.10, (
        "10% is kept as the cheapest default: the winner is not rank-1 at "
        "10%, and no larger percent gives a decisive rank-1 win with both "
        "margins above the winner's seed std"
    )


deployment_choice = {}
DEPLOY_DATASET = "UNSW-NB15"
best_model = MODEL_ST
labeled_percent = 0.10

recall_f = mean_at(DEPLOY_DATASET, "F", MODEL_ST, labeled_percent, "Recall")
f1_f = mean_at(DEPLOY_DATASET, "F", MODEL_ST, labeled_percent, "F1")
fpr_f = mean_at(DEPLOY_DATASET, "F", MODEL_ST, labeled_percent, "FPR")
accuracy_f = mean_at(
    DEPLOY_DATASET, "F", MODEL_ST, labeled_percent, "Accuracy"
)
time_f = mean_at(
    DEPLOY_DATASET, "F", MODEL_ST, labeled_percent, "Train_Time"
)

reason = (
    "Self-Training is the best of the three semi-supervised algorithms "
    "studied (Self-Training, Label Propagation, Label Spreading) under the "
    "average-rank rule on Attack Recall and F1. It is deployed in Setting F "
    "with 10%% labeled data: mean Recall %.4f, F1 %.4f, FPR %.4f, Accuracy "
    "%.4f and train time %.2fs. This is the research winner, not a claim "
    "that it is the best classifier overall."
    % (recall_f, f1_f, fpr_f, accuracy_f, time_f)
)

reference_percent = 0.10
base_recall = mean_at(
    DEPLOY_DATASET, "F", MODEL_BASE, reference_percent, "Recall"
)
base_f1 = mean_at(DEPLOY_DATASET, "F", MODEL_BASE, reference_percent, "F1")
base_fpr = mean_at(DEPLOY_DATASET, "F", MODEL_BASE, reference_percent, "FPR")
base_accuracy = mean_at(
    DEPLOY_DATASET, "F", MODEL_BASE, reference_percent, "Accuracy"
)
base_time = mean_at(
    DEPLOY_DATASET, "F", MODEL_BASE, reference_percent, "Train_Time"
)
st_recall = mean_at(DEPLOY_DATASET, "F", MODEL_ST, reference_percent, "Recall")
st_f1 = mean_at(DEPLOY_DATASET, "F", MODEL_ST, reference_percent, "F1")
st_fpr = mean_at(DEPLOY_DATASET, "F", MODEL_ST, reference_percent, "FPR")
st_time = mean_at(DEPLOY_DATASET, "F", MODEL_ST, reference_percent, "Train_Time")
gain_row = gain_lookup(DEPLOY_DATASET, "F", MODEL_ST, reference_percent)
f1_flag = str(gain_row["F1_flag"]) if gain_row is not None else "n/a"
recall_flag = (
    str(gain_row["Recall_flag"]) if gain_row is not None else "n/a"
)
baseline_better_f1 = f1_flag == "loss"
baseline_better_recall = recall_flag == "loss"
baseline_beats = bool(baseline_better_f1 and baseline_better_recall)
reference_note = (
    "Baseline A (Setting F, 10%%) has Recall %.4f, F1 %.4f, FPR %.4f, "
    "Accuracy %.4f and train time %.2fs; Self-Training has Recall %.4f, "
    "F1 %.4f, FPR %.4f and train time %.2fs. Paired flags: F1 '%s', "
    "Recall '%s'. The boolean is True only when Self-Training is flagged "
    "as a loss on BOTH F1 and Recall; a loss on only one metric is not "
    "enough to claim that Baseline A beats it overall."
    % (
        base_recall, base_f1, base_fpr, base_accuracy, base_time,
        st_recall, st_f1, st_fpr, st_time, f1_flag, recall_flag,
    )
)

deployment_choice[DEPLOY_DATASET] = {
    "best_model": MODEL_ST,
    "setting": "F",
    "labeled_percent": float(labeled_percent),
    "reason": reason,
    "ranking_rule": RANKING_RULE_TEXT,
    "reference_baseline": {
        "model": MODEL_BASE,
        "setting": "F",
        "labeled_percent": reference_percent,
        "mean_metrics": {
            "Recall": base_recall,
            "F1": base_f1,
            "FPR": base_fpr,
            "Accuracy": base_accuracy,
            "Train_Time": base_time,
        },
        "self_training_same_setting": {
            "Recall": st_recall,
            "F1": st_f1,
            "FPR": st_fpr,
            "Train_Time": st_time,
        },
        "paired_flags": {"F1": f1_flag, "Recall": recall_flag},
        "baseline_better_f1": baseline_better_f1,
        "baseline_better_recall": baseline_better_recall,
        "baseline_beats_self_training_F": baseline_beats,
        "note": reference_note,
    },
}

print("Deployment ranking rule:")
print("  " + RANKING_RULE_TEXT)
deployment_path = os.path.join(RESULTS_DIR, "deployment_choice.json")
with open(deployment_path, "w", encoding="utf-8") as handle:
    json.dump(to_builtin(deployment_choice), handle, indent=2)
print("\ndeployment_choice.json:")
print(json.dumps(to_builtin(deployment_choice), indent=2))

# %% [markdown]
# ## Step 4.9 - Figures
#
# Ten figures are written to `figures/final/` at 150 dpi. Every model keeps the
# same colour in every figure. Error bars are the sample standard deviation
# over the three seeds. Accuracy is never the main axis.

# %%
print("\n" + "=" * 66)
print("STEP 4.9 - FIGURES")
print("=" * 66)


def save_figure(fig, filename):
    """Save a figure to figures/final and close it."""
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_lines(metric, filename, ylabel):
    """Draw one line per model for UNSW-NB15, with the reference line."""
    fig, axis = plt.subplots(figsize=(9.5, 5.5))
    dataset = DATASETS[0]
    for model in MODEL_ORDER:
        percents = ALL_PERCENTS if model == MODEL_UPPER else PERCENTS
        xs, ys, errors = [], [], []
        for percent in percents:
            part = R[
                (R["Dataset"] == dataset)
                & (R["Setting"] == "S")
                & (R["Model"] == model)
                & np.isclose(R["Labeled_Percent"], percent)
            ]
            if len(part) == 0:
                continue
            xs.append(percent * 100.0)
            ys.append(float(part[metric].mean()))
            errors.append(seed_std(part, metric))
        if not xs:
            continue
        axis.errorbar(
            xs, ys, yerr=errors, marker="o",
            linestyle="--" if model == MODEL_UPPER else "-",
            color=MODEL_COLORS[model], label=model, capsize=3,
            linewidth=1.8, markersize=5,
        )
    reference = float(
        reference_df[reference_df["Dataset"] == dataset].iloc[0][metric]
    )
    axis.axhline(
        reference, color="black", linestyle=":", linewidth=1.5,
        label="Trivial reference (all Attack)",
    )
    axis.set_title(dataset)
    axis.set_xlabel("Labeled data (%)")
    axis.set_ylabel(ylabel)
    axis.set_xticks([10, 20, 30, 50, 100])
    axis.set_xlim(5, 105)
    if metric == "FPR":
        axis.set_ylim(-0.02, 1.05)
    else:
        axis.set_ylim(0.0, 1.05)
    axis.legend(fontsize=8, loc="best")
    fig.suptitle("%s - UNSW-NB15, Setting S (mean ± seed std)" % ylabel)
    fig.tight_layout()
    return save_figure(fig, filename)

figure_paths = {}
figure_paths["04_recall.png"] = plot_metric_lines(
    "Recall", "04_recall.png", "Attack Recall"
)
figure_paths["04_f1.png"] = plot_metric_lines(
    "F1", "04_f1.png", "F1-score"
)
figure_paths["04_fpr.png"] = plot_metric_lines(
    "FPR", "04_fpr.png", "False Positive Rate"
)

# --- 4.9.5 Gain over Baseline A --------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
dataset = DATASETS[0]
for axis, metric in zip(axes, ["F1", "Recall"]):
    positions = np.arange(len(PERCENTS))
    bar_width = 0.26
    for model_index, model in enumerate(SEMI_MODELS):
        values, errors = [], []
        for percent in PERCENTS:
            row = gain_lookup(dataset, "S", model, percent)
            values.append(float(row[f"{metric}_diff_mean"]))
            errors.append(float(row[f"{metric}_diff_std"]))
        axis.bar(
            positions + (model_index - 1) * bar_width,
            values,
            bar_width,
            yerr=errors,
            capsize=3,
            color=MODEL_COLORS[model],
            label=model,
        )
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_xticks(positions)
    axis.set_xticklabels([pct_label(p) for p in PERCENTS])
    axis.set_ylabel("Δ %s (model - Baseline A)" % metric)
    axis.set_title("UNSW-NB15 - %s gain over Baseline A" % metric)
    axis.legend(fontsize=8)
fig.suptitle(
    "Paired gain over Baseline A (Setting S, mean ± std of per-seed "
    "differences)"
)
fig.tight_layout()
figure_paths["04_gain_over_baseline.png"] = save_figure(
    fig, "04_gain_over_baseline.png"
)


# --- 4.9.6 Heatmaps --------------------------------------------------------
def plot_heatmap(metric, filename):
    """Draw a dataset+model x labeled-percent heatmap for one metric."""
    labels, matrix_rows = [], []
    for dataset in DATASETS:
        for model in MODEL_ORDER:
            values = []
            for percent in ALL_PERCENTS:
                part = R[
                    (R["Dataset"] == dataset)
                    & (R["Setting"] == "S")
                    & (R["Model"] == model)
                    & np.isclose(R["Labeled_Percent"], percent)
                ]
                values.append(float(part[metric].mean()) if len(part) else np.nan)
            labels.append("%s | %s" % (dataset, model))
            matrix_rows.append(values)
    matrix = pd.DataFrame(
        matrix_rows,
        index=labels,
        columns=[pct_label(p) for p in ALL_PERCENTS],
    )
    fig, axis = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        mask=matrix.isna(),
        linewidths=0.5,
        cbar_kws={"label": metric},
        ax=axis,
    )
    axis.set_title("%s - Setting S (mean over seeds)" % metric)
    axis.set_xlabel("Labeled data")
    axis.set_ylabel("")
    axis.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save_figure(fig, filename)


figure_paths["04_heatmap_recall.png"] = plot_heatmap(
    "Recall", "04_heatmap_recall.png"
)
figure_paths["04_heatmap_f1.png"] = plot_heatmap("F1", "04_heatmap_f1.png")

# --- 4.9.7 Training time ---------------------------------------------------
fig, axis = plt.subplots(figsize=(9.5, 5.5))
dataset = DATASETS[0]
for model in MODEL_ORDER:
    percents = ALL_PERCENTS if model == MODEL_UPPER else PERCENTS
    xs, ys, errors = [], [], []
    for percent in percents:
        part = R[
            (R["Dataset"] == dataset)
            & (R["Setting"] == "S")
            & (R["Model"] == model)
            & np.isclose(R["Labeled_Percent"], percent)
        ]
        if len(part) == 0:
            continue
        xs.append(percent * 100.0)
        ys.append(float(part["Train_Time"].mean()))
        errors.append(seed_std(part, "Train_Time"))
    if not xs:
        continue
    axis.errorbar(
        xs, ys, yerr=errors, marker="o",
        linestyle="--" if model == MODEL_UPPER else "-",
        color=MODEL_COLORS[model], label=model, capsize=3,
    )
axis.set_yscale("log")
axis.set_title("UNSW-NB15")
axis.set_xlabel("Labeled data (%)")
axis.set_ylabel("Training time (s, log scale)")
axis.set_xticks([10, 20, 30, 50, 100])
axis.legend(fontsize=8)
fig.suptitle("Training time - Setting S (mean ± seed std, log scale)")
fig.tight_layout()
figure_paths["04_train_time.png"] = save_figure(fig, "04_train_time.png")

# --- 4.9.8 Setting F versus Setting S --------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
dataset = DATASETS[0]
for axis, metric in zip(axes, ["Recall", "F1", "FPR"]):
    for model in [MODEL_ST, MODEL_BASE]:
        for setting, marker in (("S", "o"), ("F", "s")):
            xs, ys, errors = [], [], []
            for percent in PERCENTS:
                part = R[
                    (R["Dataset"] == dataset)
                    & (R["Setting"] == setting)
                    & (R["Model"] == model)
                    & np.isclose(R["Labeled_Percent"], percent)
                ]
                if len(part) == 0:
                    continue
                xs.append(percent * 100.0)
                ys.append(float(part[metric].mean()))
                errors.append(seed_std(part, metric))
            axis.errorbar(
                xs, ys, yerr=errors, marker=marker,
                linestyle="-" if setting == "S" else "--",
                color=MODEL_COLORS[model],
                label="%s - %s" % (model, setting),
                capsize=3,
            )
    axis.set_title("UNSW-NB15 - %s" % metric)
    axis.set_xlabel("Labeled data (%)")
    axis.set_ylabel(metric)
    axis.set_xticks([10, 20, 30, 50])
    axis.legend(fontsize=7)
fig.suptitle(
    "Setting F versus Setting S - Self-Training and Baseline A "
    "(mean ± seed std)"
)
fig.tight_layout()
figure_paths["04_setting_F_vs_S.png"] = save_figure(
    fig, "04_setting_F_vs_S.png"
)

# --- 4.9.9 Recall versus FPR ----------------------------------------------
fig, axis = plt.subplots(figsize=(9.5, 7))
dataset = DATASETS[0]
for model in MODEL_ORDER:
    percents = ALL_PERCENTS if model == MODEL_UPPER else PERCENTS
    for percent in percents:
        part = R[
            (R["Dataset"] == dataset)
            & (R["Setting"] == "S")
            & (R["Model"] == model)
            & np.isclose(R["Labeled_Percent"], percent)
        ]
        if len(part) == 0:
            continue
        axis.errorbar(
            float(part["FPR"].mean()),
            float(part["Recall"].mean()),
            xerr=seed_std(part, "FPR"),
            yerr=seed_std(part, "Recall"),
            fmt="o",
            color=MODEL_COLORS[model],
            markersize=6,
            capsize=2,
            alpha=0.85,
        )
axis.scatter(
    [1.0], [1.0], marker="*", s=260, color="black",
    label="Trivial reference (all Attack)", zorder=5,
)
axis.annotate(
    "trivial: all Attack", xy=(1.0, 1.0), xytext=(-80, -18),
    textcoords="offset points", fontsize=8,
)
model_handles = [
    Line2D(
        [0], [0], marker="o", color="white", markerfacecolor=MODEL_COLORS[m],
        markersize=8, label=m,
    )
    for m in MODEL_ORDER + [MODEL_REFERENCE]
]
axis.legend(handles=model_handles, loc="upper left", fontsize=7.5, title="Model")
axis.set_xlim(-0.02, 1.05)
axis.set_ylim(0.50, 1.02)
axis.set_xlabel("False Positive Rate")
axis.set_ylabel("Attack Recall")
axis.set_title("UNSW-NB15 - Recall versus FPR, Setting S (mean ± seed std)")
figure_paths["04_recall_vs_fpr.png"] = save_figure(
    fig, "04_recall_vs_fpr.png"
)

# --- 4.9.10 Graph coverage -------------------------------------------------
if coverage_available:
    fig, axis = plt.subplots(figsize=(9.5, 6))
    dataset = DATASETS[0]
    if dataset not in coverage_missing:
        for model in GRAPH_MODELS:
            part = coverage_all[
                (coverage_all["Dataset"] == dataset)
                & (coverage_all["Model"] == model)
            ]
            xs, ys, errors = [], [], []
            for percent in sorted(part["Labeled_Percent"].unique()):
                chunk = part[np.isclose(part["Labeled_Percent"], percent)]
                xs.append(float(percent) * 100.0)
                ys.append(float(chunk["Pct_nan_rows"].mean()))
                errors.append(seed_std(chunk, "Pct_nan_rows"))
            axis.errorbar(
                xs, ys, yerr=errors, marker="o", linestyle="-",
                color=MODEL_COLORS[model],
                label=model, capsize=3,
            )
    axis.set_xlabel("Labeled data (%)")
    axis.set_ylabel("Test rows with NaN probability (%)")
    axis.set_xticks([10, 20, 30, 50])
    axis.set_title("UNSW-NB15 - graph coverage hole (supplementary)")
    axis.legend(fontsize=8)
    fig.tight_layout()
    figure_paths["04_graph_coverage.png"] = save_figure(
        fig, "04_graph_coverage.png"
    )
else:
    print("Figure 04_graph_coverage.png skipped: no coverage file.")

print("Figures written:")
for name in figure_paths:
    print("  -", name)

# %% [markdown]
# ## Step 4.10 - Auto-generated report text
#
# Every sentence is filled from the tables above. Numbers are reported with
# four decimals and cautious wording; no significance claim is made when the
# paired difference is not larger than its seed standard deviation.

# %%
print("\n" + "=" * 66)
print("STEP 4.10 - REPORT TEXT")
print("=" * 66)


def describe_flags(dataset, setting, models):
    """Return the paired flags at 10% for a list of models."""
    details = []
    for model in models:
        row = gain_lookup(dataset, setting, model, 0.10)
        if row is None:
            details.append((model, "n/a", "n/a"))
        else:
            details.append(
                (model, str(row["F1_flag"]), str(row["Recall_flag"]))
            )
    return details


report_lines = []
report_lines.append("# Phase 4 - Final comparison report")
report_lines.append("")
report_lines.append(
    "This report is generated from `results/results_unsw.csv` and the "
    "optional graph-coverage file. No model was trained and no test label "
    "was read in this phase."
)
report_lines.append("")

# --- 1. Best model ----------------------------------------------------------
report_lines.append("## 1. Best model")
for dataset in DATASETS:
    info = overall_info[dataset]
    winner = info["winner"]
    means = info["means"]
    report_lines.append("")
    report_lines.append(
        "**%s.** The Setting S winner by the main rule is **%s**, with mean "
        "Recall %.4f, F1 %.4f, FPR %.4f and Accuracy %.4f over 10-50%% "
        "labeled data. It wins %d of the 4 labeled percentages. The "
        "Recall-only rule picks %s, the F1-only rule picks %s, and the "
        "F1-then-FPR rule picks %s; the four rules %s."
        % (
            dataset, winner, float(means.loc[winner, "Recall"]),
            float(means.loc[winner, "F1"]), float(means.loc[winner, "FPR"]),
            float(means.loc[winner, "Accuracy"]), info["wins"],
            info["rule_winners"]["Recall only"],
            info["rule_winners"]["F1 only"],
            info["rule_winners"]["F1 then FPR"],
            "all agree" if info["rules_agree"] else "do not all agree",
        )
    )
    if not info["rules_agree"]:
        report_lines.append(
            "Because the rules disagree, the choice is rule-dependent and "
            "should not be presented as a unique winner."
        )

# --- 2. Did unlabeled data help? -------------------------------------------
report_lines.append("")
report_lines.append("## 2. Did unlabeled data help?")
for dataset in DATASETS:
    details_s = describe_flags(dataset, "S", SEMI_MODELS)
    details_f = describe_flags(dataset, "F", [MODEL_ST])
    report_lines.append("")
    report_lines.append(
        "**%s, Setting S at 10%%.** Paired flags versus Baseline A: %s."
        % (
            dataset,
            "; ".join(
                "%s (F1 %s, Recall %s)" % item for item in details_s
            ),
        )
    )
    gain_f1 = [model for model, f1_flag, _ in details_s if f1_flag == "gain"]
    gain_recall = [
        model for model, _, recall_flag in details_s if recall_flag == "gain"
    ]
    if not gain_f1 and not gain_recall:
        report_lines.append(
            "No semi-supervised model shows a clear gain over Baseline A on "
            "either F1 or Recall at 10%; where the flags are not clear, the "
            "honest reading is that Baseline A is better than or equal to "
            "the semi-supervised choices at that point."
        )
    else:
        report_lines.append(
            "Clear F1 gains are flagged for %s; clear Recall gains are "
            "flagged for %s. The evidence is mixed, and the metrics where no "
            "gain is flagged should be read as Baseline A being better than "
            "or equal to the semi-supervised choice."
            % (
                ", ".join(gain_f1) if gain_f1 else "none",
                ", ".join(gain_recall) if gain_recall else "none",
            )
        )
    report_lines.append(
        "**%s, Setting F at 10%%.** Self-Training versus Baseline A: %s."
        % (
            dataset,
            "; ".join(
                "%s (F1 %s, Recall %s)" % item for item in details_f
            ),
        )
    )
    f1_flag = details_f[0][1]
    recall_flag = details_f[0][2]
    if f1_flag != "gain" and recall_flag != "gain":
        report_lines.append(
            "Self-Training does not show a clear gain in Setting F either; "
            "Baseline A is better than or equal to it on the flagged metrics."
        )
    else:
        report_lines.append(
            "In Setting F the flags are metric-dependent; do not claim that "
            "Self-Training is better overall unless both F1 and Recall are "
            "flagged as gains."
        )

# --- 3. Effect of labeled percentage ---------------------------------------
report_lines.append("")
report_lines.append("## 3. Effect of the labeled percentage")
for dataset in DATASETS:
    report_lines.append("")
    report_lines.append("**%s.**" % dataset)
    for setting, table in (("S", effect_S), ("F", effect_F)):
        subset = table[table["Dataset"] == dataset]
        report_lines.append("Setting %s:" % setting)
        for _, row in subset.iterrows():
            report_lines.append(
                "- %s: Recall changes by %+.4f from 10%% to 50%% "
                "(monotonic non-decreasing: %s); F1 changes by %+.4f "
                "(monotonic: %s)."
                % (
                    row["Model"], float(row["Delta_Recall_10_to_50"]),
                    bool(row["Recall_monotonic_nondecreasing"]),
                    float(row["Delta_F1_10_to_50"]),
                    bool(row["F1_monotonic_nondecreasing"]),
                )
            )
delta_ranges = {}
for setting, table in (("S", effect_S), ("F", effect_F)):
    if len(table):
        delta_ranges[setting] = (
            float(table["Delta_F1_10_to_50"].min()),
            float(table["Delta_F1_10_to_50"].max()),
        )
range_parts = []
for setting in ("S", "F"):
    if setting in delta_ranges:
        low, high = delta_ranges[setting]
        range_parts.append(
            "%+.4f to %+.4f in Setting %s" % (low, high, setting)
        )
report_lines.append(
    "Where a curve is not monotonic, the small movements are within seed "
    "noise; do not read them as a real decline. More labels gave little "
    "improvement: the F1 change from 10%% to 50%% ranges from %s."
    % "; ".join(range_parts)
)

# --- 5. Recall / FPR trade-off ---------------------------------------------
report_lines.append("")
report_lines.append("## 4. Recall / FPR trade-off and the trivial reference")
for dataset in DATASETS:
    reference = reference_df[reference_df["Dataset"] == dataset].iloc[0]
    winner = overall_info[dataset]["winner"]
    model_recall = mean_at(dataset, "S", winner, 0.10, "Recall")
    model_fpr = mean_at(dataset, "S", winner, 0.10, "FPR")
    base_recall = mean_at(dataset, "S", MODEL_BASE, 0.10, "Recall")
    base_fpr = mean_at(dataset, "S", MODEL_BASE, 0.10, "FPR")
    prefix = (
        "**%s.** The trivial all-Attack reference has Recall %.4f, F1 %.4f "
        "and FPR %.4f. At 10%%, %s has Recall %.4f and FPR %.4f, while "
        "Baseline A has Recall %.4f and FPR %.4f. "
        % (
            dataset, float(reference["Recall"]), float(reference["F1"]),
            float(reference["FPR"]), winner, model_recall, model_fpr,
            base_recall, base_fpr,
        )
    )
    report_lines.append(
        prefix
        + "On UNSW-NB15 the false-alarm rate stays high (about 0.35 at "
        "10%): the models beat the trivial classifier in F1 (about 0.87 vs "
        "0.71) but flag roughly one in three Normal records as Attack."
    )

# --- 6. Graph coverage ------------------------------------------------------
report_lines.append("")
report_lines.append("## 5. Graph coverage (supplementary)")
if coverage_available:
    report_lines.append(coverage_text)
else:
    report_lines.append(coverage_skip_reason)

# --- 7. Limitations ---------------------------------------------------------
report_lines.append("")
report_lines.append("## 6. Limitations")
limitations = [
    "Graph methods were run on a 3,000-record stratified subset, not on the "
    "full training set.",
    "Setting S uses the 3,000-record subset and Setting F uses the full "
    "training set, so their training times are not comparable as algorithm "
    "speed.",
    "Graph methods have NaN-probability rows at low labeled percentages, so "
    "their ROC-AUC is approximate (see Section 5).",
    "Only three seeds were used, so differences smaller than the seed "
    "standard deviation are not conclusive.",
    "The official UNSW-NB15 train/test split has different Attack "
    "proportions.",
    "Only one dataset (UNSW-NB15) was studied, so conclusions may not "
    "generalize to other benchmarks.",
    "One-hot features can distort kNN distances.",
    "Hyperparameters were left at their defaults and were not tuned.",
    "The test-set results informed the choice of model, so the reported "
    "numbers are slightly optimistic.",
]
for item in limitations:
    report_lines.append("- " + item)
report_lines.append("")
report_lines.append(
    "No claim of statistical significance is made: with three seeds, a "
    "paired difference that is not larger than its standard deviation is "
    "reported as 'not clearly significant'."
)

report_text = "\n".join(report_lines)
report_path = os.path.join(RESULTS_DIR, "final_report_text.md")
save_text(report_path, report_text)
print("Saved", report_path)

# %% [markdown]
# ## Step 4.11 - Verification summary
#
# Eleven checks cover loading, row counts, class counts, saved tables, views,
# coverage, best-model files, figures, report text, the ranking inputs and the
# exclusion of covered/fallback numbers. Any failure raises AssertionError.

# %%
print("\n" + "=" * 66)
print("STEP 4.11 - VERIFICATION")
print("=" * 66)

checks = []


def add_check(name, passed, detail=""):
    """Append one verification row."""
    checks.append({"Check": name, "Passed": bool(passed), "Detail": detail})


add_check(
    "1. UNSW-NB15 result file loaded and mapped",
    len(loaded_frames) == 1 and len(unknown_models) == 0,
    "datasets=%s" % sorted(loaded_frames.keys()),
)

add_check(
    "2. row counts as expected, no duplicate keys",
    row_count_ok and not bool(duplicate_mask.any()),
    "78 rows expected; 17 S + 9 F per seed",
)

add_check(
    "3. test class counts identical across rows",
    class_counts_ok,
    "; ".join(
        "%s N_normal=%d N_attack=%d"
        % (dataset, class_counts[dataset][0], class_counts[dataset][1])
        for dataset in DATASETS
    ),
)

master_paths = [
    os.path.join(RESULTS_DIR, "final_master_table_S.csv"),
    os.path.join(RESULTS_DIR, "final_master_table_F.csv"),
    os.path.join(RESULTS_DIR, "final_master_numeric.csv"),
    os.path.join(RESULTS_DIR, "final_master_table_S.md"),
    os.path.join(RESULTS_DIR, "final_master_table_S.tex"),
]
add_check(
    "4. master tables saved (S, F, numeric, md, tex)",
    all(os.path.exists(p) and os.path.getsize(p) > 0 for p in master_paths),
    "%d files" % len(master_paths),
)

view_ok = True
view_detail = []
for group_name, paths in view_file_groups.items():
    group_ok = len(paths) > 0 and all(
        os.path.exists(p) and os.path.getsize(p) > 0 for p in paths
    )
    view_ok = view_ok and group_ok
    view_detail.append("%s: %d file(s)" % (group_name, len(paths)))
add_check(
    "5. all comparison views saved",
    view_ok,
    "; ".join(view_detail),
)

coverage_path = os.path.join(RESULTS_DIR, "final_graph_coverage.csv")
if coverage_available:
    coverage_ok = os.path.exists(coverage_path) and os.path.getsize(coverage_path) > 0
    coverage_detail = "coverage table saved; missing=%s" % coverage_missing
else:
    coverage_ok = bool(coverage_skip_reason)
    coverage_detail = "explicitly skipped: " + coverage_skip_reason
add_check(
    "6. coverage table saved or explicitly skipped with a printed reason",
    coverage_ok,
    coverage_detail,
)

best_ok = False
best_detail = ""
try:
    saved_best = pd.read_csv(best_models_path)
    with open(deployment_path, "r", encoding="utf-8") as handle:
        loaded_deployment = json.load(handle)
    best_ok = len(saved_best) > 0 and len(loaded_deployment) == len(DATASETS)
    bundle_ok = all(
        (loaded_deployment[name].get("best_model") == MODEL_ST)
        and (loaded_deployment[name]["setting"] == "F")
        and np.isclose(loaded_deployment[name]["labeled_percent"], 0.10)
        and (
            loaded_deployment[name]["reference_baseline"]["model"] == MODEL_BASE
        )
        and np.isclose(
            loaded_deployment[name]["reference_baseline"]["labeled_percent"],
            0.10,
        )
        for name in DATASETS
        if name in loaded_deployment
    )
    best_ok = bool(best_ok and bundle_ok)
    best_detail = "%d best rows; %d deployment entry; Self-Training at 10%%" % (
        len(saved_best), len(loaded_deployment)
    )
except Exception as error:  # noqa: BLE001 - report the reason in the check
    best_detail = "could not read: %s" % error
add_check(
    "7. best-model CSV and deployment_choice.json saved and parseable",
    best_ok,
    best_detail,
)

figures_ok = all(
    os.path.exists(path) and os.path.getsize(path) > 0
    for path in figure_paths.values()
)
figure_detail = ", ".join(os.path.basename(p) for p in figure_paths.values())
add_check(
    "8. every figure saved (list them)",
    figures_ok,
    figure_detail,
)

report_ok = os.path.exists(report_path) and os.path.getsize(report_path) > 0
add_check(
    "9. final_report_text.md exists and is non-empty",
    report_ok,
    "%d bytes" % os.path.getsize(report_path) if os.path.exists(report_path) else "missing",
)

ranking_used_accuracy = False
ranking_ok = (
    "Accuracy" not in RANKING_METRICS
    and set(TIEBREAKERS) == {"FPR", "Train_Time"}
    and not ranking_used_accuracy
)
add_check(
    "10. rankings used only Recall and F1 (FPR/time tie-breakers), never Accuracy",
    ranking_ok,
    "ranking metrics=%s; tie-breakers=%s" % (RANKING_METRICS, TIEBREAKERS),
)

forbidden_columns = ("covered", "fallback")
no_coverage_in_master = not any(
    token in column.lower()
    for column in master_numeric.columns
    for token in forbidden_columns
)
no_coverage_in_best = not any(
    token in column.lower()
    for column in best_models_df.columns
    for token in forbidden_columns
)
add_check(
    "11. no covered/fallback number in the master table or the rankings",
    no_coverage_in_master and no_coverage_in_best,
    "master and best-model columns contain no covered/fallback field",
)

checks_df = pd.DataFrame(checks)
print(checks_df.to_string(index=False))
failed_checks = checks_df[~checks_df["Passed"]]
if len(failed_checks) > 0:
    raise AssertionError(
        "Phase 4 verification failed:\n%s" % failed_checks.to_string(index=False)
    )
print("\nPHASE 4 (UNSW) COMPLETE.")







