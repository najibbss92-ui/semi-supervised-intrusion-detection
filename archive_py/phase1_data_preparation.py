"""
Phase 1 - Data preparation for the semi-supervised intrusion detection study.

Binary task: Normal = 0, Attack = 1.

What this file does:
  * loads, explores and cleans UNSW-NB15;
  * builds the preprocessing pipeline for UNSW-NB15;
  * saves processed arrays (float32) and the fitted preprocessor;
  * provides the stratified subset helper used later by the graph methods.

What this file does NOT do:
  * no model training;
  * no labeled mask and no semi-supervised code;
  * no secondary benchmark processing (the project studies UNSW-NB15 only).

Rules that always hold:
  * -1 means "unknown label". This phase never creates -1.
  * test labels are only used for evaluation later, never for fitting anything.

Run the whole file:
    python phase1_data_preparation.py
or execute it cell by cell in an editor that understands the "# %%" markers.
"""

# %% [markdown]
# ## Step 1.1 - Imports and versions
#
# The imports are grouped by purpose. The version block is printed so the report
# can state the exact environment that produced the numbers.
#
# Nothing is imported from `phase0_setup.py`: importing that file would run its
# sanity tests as a side effect. The few constants we need are redeclared in the
# small config cell below.

# %%
# --- Standard library -------------------------------------------------------
import os
import sys
import json
import time
import warnings
from pathlib import Path

# --- Data handling ----------------------------------------------------------
import numpy as np
import pandas as pd

# --- scikit-learn: preprocessing / model selection --------------------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# --- Plotting ---------------------------------------------------------------
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# --- Persistence ------------------------------------------------------------
import joblib

# Version block: copy it into the report appendix.
print("=" * 46)
print("ENVIRONMENT")
print("=" * 46)
print(f"Python      : {sys.version.split()[0]}")
print(f"numpy       : {np.__version__}")
print(f"pandas      : {pd.__version__}")
print(f"scikit-learn: {__import__('sklearn').__version__}")

# %% [markdown]
# ## Step 1.2 - Small configuration
#
# Only what Phase 1 needs: one seed, the subset size for the graph methods, and
# the folder layout. `UNSW_SINGLE_FILE` lets you force the "one CSV" mode when
# both UNSW files are present but you want a custom 70/30 split.
#
# The project studies UNSW-NB15 only, so there is one processed folder, one
# preprocessor and one set of arrays.

# %%
SEED = 42
GRAPH_SUBSET_SIZE = 3000          # to be tuned in Phase 2/3 if needed
UNSW_SINGLE_FILE = False          # True -> ignore the official test CSV and split 70/30

# __file__ exists when run as a script; in Jupyter fall back to the cwd.
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Processed folder for the single dataset studied in this project.
UNSW_PROCESSED_DIR = os.path.join(DATA_DIR, "processed", "unsw")

for _folder in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR,
                UNSW_PROCESSED_DIR):
    os.makedirs(_folder, exist_ok=True)   # idempotent: safe to re-run

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150})
pd.set_option("display.width", 160)

print("\nPaths")
print(f"  data             : {DATA_DIR}")
print(f"  UNSW processed   : {UNSW_PROCESSED_DIR}")
print(f"  models           : {MODELS_DIR}")
print(f"  figures          : {FIGURES_DIR}")
print(f"\nSEED = {SEED} | GRAPH_SUBSET_SIZE = {GRAPH_SUBSET_SIZE}")

# %% [markdown]
# ## Shared helpers used by the UNSW-NB15 pipeline
#
# These small helpers handle file discovery, one-hot encoding, the class-balance
# figure and the unseen-category report. They do not load or process any
# secondary benchmark data.

# %%
def _find_data_file(filename):
    """
    Return the full path of a dataset file, or None if it does not exist.

    Looks first directly in `data/`, then one level deeper (recursive search),
    because dataset files are sometimes kept in a sub-folder.
    """
    direct = os.path.join(DATA_DIR, filename)
    if os.path.isfile(direct):
        return direct

    matches = sorted(Path(DATA_DIR).rglob(filename))
    return str(matches[0]) if matches else None


def _make_onehot_encoder():
    """
    Build a OneHotEncoder that tolerates new categories at transform time.

    scikit-learn >= 1.2 uses `sparse_output`; older versions use `sparse`.
    We try the modern name and fall back automatically.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                       # very old scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _plot_class_balance(y_train, y_test, title, save_path):
    """
    Draw the Normal/Attack counts of the train and test sets and save the PNG.

    Parameters
    ----------
    y_train, y_test : array-like of 0/1
    title : str, figure title
    save_path : str, destination PNG
    """
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()

    n_train, n_test = y_train.size, y_test.size
    tr_normal = int((y_train == 0).sum())
    tr_attack = int((y_train == 1).sum())
    te_normal = int((y_test == 0).sum())
    te_attack = int((y_test == 1).sum())

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(2)
    width = 0.36

    b1 = ax.bar(x - width / 2, [tr_normal, te_normal], width,
                label="Normal (0)", color="#2a9d8f")
    b2 = ax.bar(x + width / 2, [tr_attack, te_attack], width,
                label="Attack (1)", color="#e76f51")

    # Annotate each bar with its count and percentage of its split.
    for bars, totals in ((b1, [n_train, n_test]), (b2, [n_train, n_test])):
        for bar, total in zip(bars, totals):
            height = bar.get_height()
            ax.annotate(f"{int(height)}\n{height / total:.1%}",
                        (bar.get_x() + bar.get_width() / 2, height),
                        ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["Train", "Test"])
    ax.set_ylabel("Number of records")
    ax.set_title(title)
    ax.set_ylim(0, max(tr_normal, tr_attack, te_normal, te_attack) * 1.22)
    ax.legend(frameon=True)
    plt.tight_layout()

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _unseen_report(train_df, test_df, categorical, encoder):
    """
    Report test categories that never appeared in train.

    Such categories are encoded as all zeros by
    OneHotEncoder(handle_unknown="ignore").

    Returns
    -------
    dict : {column: {"categories": [...], "rows": int}}
    """
    report = {}
    for col, cats in zip(categorical, encoder.categories_):
        unseen = sorted(set(test_df[col].unique()) - set(cats))
        report[col] = {
            "categories": unseen,
            "rows": int(test_df[col].isin(unseen).sum()),
        }
    return report


# %% [markdown]
# ## Part B - UNSW-NB15 pipeline
#
# `prepare_unsw()` runs the six stages for UNSW-NB15. It builds its own
# `ColumnTransformer` with its own scaler, encoder and arrays.
#
# Note that `attack_cat` is only printed for information. It must never be a
# feature: it is a finer version of the target and would leak the answer.
#
# If only one CSV is available (or `UNSW_SINGLE_FILE = True`), a stratified
# 70/30 split is created and this is printed clearly.

# %%
# Columns that must never enter X.
UNSW_FORBIDDEN = ["id", "attack_cat", "label"]


def prepare_unsw():
    """
    Load, explore, clean, preprocess and save UNSW-NB15.

    Uses the official train/test files when both exist; otherwise (or when
    UNSW_SINGLE_FILE is True) makes a stratified 70/30 split on `label`.
    The preprocessor is fitted on the TRAIN set only.

    Returns
    -------
    dict with the processed arrays, feature names, column lists, the fitted
    preprocessor, the saved paths and a few numbers used by the final
    verification cell.
    """
    print("\n" + "=" * 66)
    print("PART B - UNSW-NB15")
    print("=" * 66)

    # ---------------------------------------------------------------- B.1 load
    train_path = _find_data_file("UNSW_NB15_training-set.csv")
    test_path = _find_data_file("UNSW_NB15_testing-set.csv")

    single_file_mode = UNSW_SINGLE_FILE or (train_path is None) or (test_path is None)

    if train_path is None and test_path is None:
        raise FileNotFoundError(
            "UNSW-NB15 files not found.\n"
            f"Put UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in: {DATA_DIR}\n"
            "(sub-folders are searched too)."
        )

    if single_file_mode:
        single_path = train_path or test_path
        print(f"Single-file mode: loading {single_path}")
        full_df = pd.read_csv(single_path)
        train_df, test_df = train_test_split(
            full_df,
            test_size=0.30,
            stratify=full_df["label"],     # same Attack ratio in both parts
            random_state=SEED,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        print("A CUSTOM stratified 70/30 train/test split was used "
              "(not the official files).")
    else:
        print(f"Train file: {train_path}")
        print(f"Test file : {test_path}")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

    # ------------------------------------------------------------- B.2 explore
    print(f"\nShapes: train {train_df.shape}, test {test_df.shape}")
    print("\nDtypes (train):")
    print(train_df.dtypes.value_counts().to_string())
    print("\nFirst 3 rows of train (columns truncated for readability):")
    print(train_df.head(3).to_string(max_cols=10))

    print(f"\nMissing values: train {int(train_df.isna().sum().sum())}, "
          f"test {int(test_df.isna().sum().sum())}")
    print(f"Duplicate rows (reported only, not dropped): "
          f"train {int(train_df.duplicated().sum())}, "
          f"test {int(test_df.duplicated().sum())}")

    for col in ("proto", "service", "state"):
        print(f"Unique values of '{col}': train {train_df[col].nunique()}, "
              f"test {test_df[col].nunique()}")
    print("proto is high-cardinality; one-hot encoding will create many columns.")

    # Class balance figure (label is already binary).
    _plot_class_balance(
        train_df["label"].to_numpy(), test_df["label"].to_numpy(),
        title="UNSW-NB15 - class balance (train vs test)",
        save_path=os.path.join(FIGURES_DIR, "01_unsw_class_balance.png"),
    )

    print("\nClass balance (label):")
    balance_rows = []
    for split_name, df in (("Train", train_df), ("Test", test_df)):
        n = len(df)
        n_attack = int((df["label"] == 1).sum())
        n_normal = n - n_attack
        balance_rows.append({
            "Split": split_name,
            "Normal": n_normal,
            "Normal %": round(100 * n_normal / n, 2),
            "Attack": n_attack,
            "Attack %": round(100 * n_attack / n, 2),
            "Total": n,
        })
    print(pd.DataFrame(balance_rows).to_string(index=False))

    print("\nattack_cat distribution in train (information only, NOT a feature):")
    print(train_df["attack_cat"].value_counts().to_string())

    # ------------------------------------------- B.3 target and forbidden cols
    labels = {int(v) for v in pd.unique(train_df["label"])}
    print(f"\nTarget values in train: {sorted(labels)}")
    if not labels.issubset({0, 1}):
        raise ValueError(f"UNSW label must be 0/1, found {labels}")

    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    for col in UNSW_FORBIDDEN:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])

    for col in UNSW_FORBIDDEN:
        assert col not in train_df.columns, f"Forbidden column {col} still present"
        assert col not in test_df.columns, f"Forbidden column {col} still present"
    print(f"Dropped forbidden columns from X: {UNSW_FORBIDDEN}")

    # ------------------------------------------------------- B.4 column types
    categorical = ["proto", "service", "state"]
    numerical = [col for col in train_df.columns if col not in categorical]

    print(f"\nCategorical ({len(categorical)}): {categorical}")
    print(f"Numerical  ({len(numerical)}): {numerical}")

    n_dash = int((train_df["service"] == "-").sum())
    print(f"'service' == '-' (no service): {n_dash} train rows, kept as its own "
          "category (it is a real value, not a missing one).")

    # ------------------------------------------- B.5 preprocessing (train fit)
    # Independent objects: a NEW scaler and a NEW encoder for UNSW.
    # Several UNSW numeric features are heavily skewed (bytes, loads, counts).
    # We keep StandardScaler for now; a log1p transform could be tested later.
    scaler = StandardScaler()
    cat_encoder = _make_onehot_encoder()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", scaler, numerical),
            ("cat", cat_encoder, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    preprocessor.fit(train_df)                          # <-- TRAIN only
    X_train = preprocessor.transform(train_df).astype(np.float32)
    X_test = preprocessor.transform(test_df).astype(np.float32)

    # ColumnTransformer clones its transformers when fitting, so the FITTED
    # encoder must be read back from it (the local `cat_encoder` stays unfitted).
    # ColumnTransformer clones its transformers when fitting, so read the
    # FITTED encoder back from it (the local cat_encoder stays unfitted).
    feature_names = list(preprocessor.get_feature_names_out())
    onehot_counts = {
        col: int(len(cats))
        for col, cats in zip(categorical, preprocessor.named_transformers_["cat"].categories_)
    }
    unseen = _unseen_report(train_df, test_df, categorical, preprocessor.named_transformers_["cat"])

    print(f"\nX_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"One-hot columns per categorical feature: {onehot_counts}")
    print(f"NaN values after transform: train {int(np.isnan(X_train).sum())}, "
          f"test {int(np.isnan(X_test).sum())}")
    print(f"Inf values after transform: train {int(np.isinf(X_train).sum())}, "
          f"test {int(np.isinf(X_test).sum())}")
    for col, info in unseen.items():
        print(f"Unseen '{col}' categories in test: {len(info['categories'])} "
              f"({info['rows']} rows encoded as all zeros) {info['categories']}")

    # ---------------------------------------------------------------- B.6 save
    np.save(os.path.join(UNSW_PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(UNSW_PROCESSED_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(UNSW_PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(UNSW_PROCESSED_DIR, "y_test.npy"), y_test)
    with open(os.path.join(UNSW_PROCESSED_DIR, "feature_names.json"), "w") as fh:
        json.dump(feature_names, fh, indent=2)

    preprocessor_path = os.path.join(MODELS_DIR, "unsw_preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)

    print(f"\nSaved processed arrays to: {UNSW_PROCESSED_DIR}")
    print(f"Saved preprocessor       : {preprocessor_path}")

    numeric_mean_train = train_df[numerical].mean().to_numpy(dtype=float)
    numeric_mean_all = pd.concat(
        [train_df[numerical], test_df[numerical]], axis=0
    ).mean().to_numpy(dtype=float)

    return {
        "name": "UNSW-NB15",
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "categorical": categorical,
        "numerical": numerical,
        "raw_columns": list(train_df.columns),
        "forbidden": UNSW_FORBIDDEN,
        "preprocessor": preprocessor,
        "preprocessor_path": preprocessor_path,
        "processed_dir": UNSW_PROCESSED_DIR,
        "numeric_mean_train": numeric_mean_train,
        "numeric_mean_all": numeric_mean_all,
        "unseen": unseen,
        "onehot_counts": onehot_counts,
    }


unsw = prepare_unsw()

# %% [markdown]
# ## Part C - Stratified subset helper for the graph methods
#
# Label Propagation and Label Spreading build a graph over the training rows.
# Their cost grows roughly with the square of the number of rows (memory and
# time), so they will train on a stratified subset of the training set.
#
# Protocol for Phase 2/3, in this order:
#   1. draw the subset from the TRAINING set first (this function);
#   2. apply the labeled mask (10/20/30/50 %) INSIDE that subset;
#   3. give the SAME subset and the SAME mask to Label Propagation, Label
#      Spreading and the comparison baselines, so differences come from the
#      algorithm and not from different rows.
#
# The subset is drawn from the UNSW-NB15 training labels.
#
# This function is pure: given the same (y, subset_size, seed) it always returns
# the same indices, and it changes nothing outside itself.

# %%
def make_stratified_subset(y, subset_size, seed):
    """
    Return sorted positional indices of a stratified subset of `y`.

    The Normal/Attack proportion of the subset matches the full array, and
    sampling is done without replacement.

    Parameters
    ----------
    y : array-like of 0/1
        Training labels of ONE dataset.
    subset_size : int
        Number of rows to draw. Must be <= len(y).
    seed : int
        Controls which rows are drawn.

    Returns
    -------
    numpy.ndarray
        Sorted, unique positional indices of length `subset_size`.
    """
    y = np.asarray(y).ravel()
    n = y.size

    if subset_size > n:
        raise ValueError(
            f"subset_size={subset_size} is larger than the number of rows ({n})."
        )
    if subset_size < 2:
        raise ValueError("subset_size must be at least 2.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain only 0 (Normal) and 1 (Attack).")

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


def run_subset_tests(dataset_dict):
    """
    Run the six subset checks for one dataset and print a small table.

    Returns
    -------
    all_ok : bool
        True if every check passed.
    subset_idx : numpy.ndarray
        The subset used (useful in Phase 2/3).
    """
    y_train = dataset_dict["y_train"]
    name = dataset_dict["name"]

    subset_idx = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, SEED)
    subset_same = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, SEED)
    subset_other = make_stratified_subset(y_train, GRAPH_SUBSET_SIZE, SEED + 1)

    ratio_full = float((y_train == 1).mean())
    ratio_sub = float((y_train[subset_idx] == 1).mean())

    checks = [
        ("size == GRAPH_SUBSET_SIZE", int(subset_idx.size) == GRAPH_SUBSET_SIZE),
        ("indices unique", int(np.unique(subset_idx).size) == subset_idx.size),
        ("indices sorted", bool(np.all(np.diff(subset_idx) > 0))),
        ("class ratio within 1 percentage point",
         abs(ratio_sub - ratio_full) <= 0.01),
        ("same seed -> identical subset",
         bool(np.array_equal(subset_idx, subset_same))),
        ("different seed -> different subset",
         bool(not np.array_equal(subset_idx, subset_other))),
    ]

    table = pd.DataFrame({
        "Check": [c for c, _ in checks],
        "Passed": [bool(ok) for _, ok in checks],
    })
    print(f"\nSubset tests - {name} "
          f"(subset_size={GRAPH_SUBSET_SIZE}, seed={SEED})")
    print(f"  attack ratio: full {ratio_full:.4f} | subset {ratio_sub:.4f}")
    print(table.to_string(index=False))

    return all(ok for _, ok in checks), subset_idx


print("\n" + "=" * 66)
print("PART C - STRATIFIED SUBSET FOR THE GRAPH METHODS")
print("=" * 66)
unsw_subset_ok, unsw_subset = run_subset_tests(unsw)

# %% [markdown]
# ## Part D - Verification summary
#
# Eight checks for UNSW-NB15. If any of them is False the script raises an
# AssertionError instead of pretending Phase 1 is done.
#
# Check 5 is the leakage check: the scaler inside the preprocessor must have
# `mean_` equal to the mean of the TRAIN numeric columns. If the preprocessor
# had been fitted on train + test, this equality would fail.

# %%
def _reload_ok(dataset_dict):
    """
    Return True if all saved files exist and reload with the expected shapes.

    Re-checks the four .npy arrays, the feature-name JSON and the joblib
    preprocessor.
    """
    folder = dataset_dict["processed_dir"]
    try:
        shapes_ok = (
            np.load(os.path.join(folder, "X_train.npy")).shape
            == dataset_dict["X_train"].shape
            and np.load(os.path.join(folder, "X_test.npy")).shape
            == dataset_dict["X_test"].shape
            and np.load(os.path.join(folder, "y_train.npy")).shape
            == dataset_dict["y_train"].shape
            and np.load(os.path.join(folder, "y_test.npy")).shape
            == dataset_dict["y_test"].shape
        )
        with open(os.path.join(folder, "feature_names.json")) as fh:
            names = json.load(fh)
        names_ok = names == dataset_dict["feature_names"]
        pre_ok = (
            os.path.exists(dataset_dict["preprocessor_path"])
            and joblib.load(dataset_dict["preprocessor_path"]) is not None
        )
        return bool(shapes_ok and names_ok and pre_ok)
    except Exception:
        return False


def check_dataset(dataset_dict, subset_ok):
    """
    Return an ordered dict of the eight Phase 1 checks for one dataset.
    """
    X_train = dataset_dict["X_train"]
    X_test = dataset_dict["X_test"]
    y_train = dataset_dict["y_train"]
    y_test = dataset_dict["y_test"]

    preprocessor = dataset_dict["preprocessor"]
    fitted = hasattr(preprocessor, "transformers_")
    scaler_mean = preprocessor.named_transformers_["num"].mean_
    uses_train_mean = np.allclose(
        scaler_mean, dataset_dict["numeric_mean_train"]
    )
    uses_combined_mean = np.allclose(
        scaler_mean, dataset_dict["numeric_mean_all"]
    )
    # True only if the scaler saw the TRAIN rows and NOT train + test.
    train_only = bool(fitted and uses_train_mean and not uses_combined_mean)

    all_labels = np.unique(np.concatenate([y_train, y_test]))

    return {
        "1. X_train / X_test same n columns":
            X_train.shape[1] == X_test.shape[1],
        "2. len(X) == len(y) for train and test":
            X_train.shape[0] == y_train.size and X_test.shape[0] == y_test.size,
        "3. y contains only {0, 1}":
            bool(np.isin(all_labels, [0, 1]).all()),
        "4. no NaN/inf in X_train and X_test":
            bool(np.isfinite(X_train).all() and np.isfinite(X_test).all()),
        "5. preprocessor fit on train only":
            train_only,
        "6. forbidden columns absent":
            all(col not in dataset_dict["raw_columns"]
                for col in dataset_dict["forbidden"]),
        "7. saved files exist and reload":
            _reload_ok(dataset_dict),
        "8. subset checks passed":
            bool(subset_ok),
    }


unsw_checks = check_dataset(unsw, unsw_subset_ok)

verification = pd.DataFrame([
    {"Check": key, "UNSW-NB15": bool(unsw_checks[key])}
    for key in unsw_checks
])

print("\n" + "=" * 66)
print("PHASE 1 VERIFICATION")
print("=" * 66)
print(f"UNSW    : X_train {unsw['X_train'].shape}, X_test {unsw['X_test'].shape}")
print(verification.to_string(index=False))

all_ok = bool(verification["UNSW-NB15"].all())
if not all_ok:
    raise AssertionError("Phase 1 verification failed: at least one check is False.")
print("PHASE 1 (UNSW) COMPLETE.")
