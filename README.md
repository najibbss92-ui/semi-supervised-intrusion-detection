# UNSW-NB15 Semi-Supervised Network Intrusion Detection

Educational project comparing semi-supervised learning methods for binary network
intrusion detection on **UNSW-NB15 only**. A flow record is classified as
**Normal (0)** or **Attack (1)**.

> Educational model, not a production intrusion detection system.

## Selected model

**Self-Training (Random Forest)** in **Setting F** (full training set) with
**10% labeled data**, seed 42.

It is the best of the three semi-supervised algorithms studied (Self-Training,
Label Propagation, Label Spreading) under the Recall/F1 ranking rule. It is not
claimed to be the best classifier overall; a supervised Random Forest on the same
labeled records was cheaper and as good or better on F1.

Official UNSW-NB15 test set at threshold 0.50:

| Metric | Value |
|---|---:|
| Accuracy | 0.8402 |
| Precision | 0.7776 |
| Recall | 0.9942 |
| F1 | 0.8726 |
| FPR | 0.3484 |
| ROC-AUC | 0.9502 |

All-Attack reference: Accuracy 0.5506, F1 0.7102, FPR 1.0000.

## Repository contents

| Path | Description |
|---|---|
| `phase0_setup.ipynb` | Environment, helpers and sanity checks |
| `phase1_data_preparation.ipynb` | UNSW-NB15 cleaning and preprocessing |
| `phase3_unsw_experiments.ipynb` | Semi-supervised experiments |
| `phase4_final_comparison.ipynb` | Comparison, ranking and deployment choice |
| `phase5_application.ipynb` | Prediction and evaluation demo |
| `phase5_application.py` | Streamlit application and CLI (the only root `.py`) |
| `models/deploy_unsw.joblib` | Saved Self-Training deployment bundle |
| `models/unsw_preprocessor.joblib` | Fitted preprocessing pipeline |
| `results/` | Result tables, summaries and JSON hand-off |
| `figures/` | Experiment and final comparison figures |
| `report/` | Full written report (Markdown, printable HTML and PDF), the defense deck; and its figures |
| `test_files/unsw_mixed_20.csv` | 20-row labeled demo input |
| `test_unsw_sample.csv` | Small labeled sample input |
| `data/UNSW-NB15 /UNSW_NB15_testing-set.csv` | Official 82,332-row test set for hosted Evaluation |
| `archive_py/` | Original `.py` versions of the notebook phases |

Large datasets and backups are intentionally excluded from Git, with one
exception: the official test CSV (15 MB) is committed so the hosted app can run
the **Evaluation** page without an upload.

- `data/` — the training CSV, `X_train`/`X_test` arrays and other local files
- `data/UNSW-NB15 /UNSW_NB15_testing-set.csv` — **included** (15 MB)
- `archive_nslkdd/` (archived material from the earlier two-dataset version)
- `backup_before_cleanup/`, `backup_before_notebooks/`

## Report

`report/report_unsw.md` is the full report source. `report/report_unsw.html`
and `report/report_unsw.pdf` are the printable versions; the PDF is 44 pages and
includes page numbers and a linked table of contents. Figures generated for the
report live in `report/figures/`; experiment figures are referenced from
`figures/` without duplication.

`report/presentation_unsw.html` is the defense deck: 19 slides, 16:9, with
keyboard navigation (`←` `→`, `Home`/`End`), fullscreen with `F`, and
`Ctrl/Cmd + P` to print a 19-page PDF. `report/presentation_unsw.pdf` is the
pre-rendered handout. Keep the repository folder intact when opening the HTML so
its figure paths resolve.

## Requirements

Python 3.12 was used. Create a virtual environment and install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name project-venv \
  --display-name "Python (project .venv)"
```

## Data

The official test CSV is included in the repository so the hosted Evaluation
page works without uploading anything:

```text
data/UNSW-NB15 /UNSW_NB15_testing-set.csv   (tracked, 15 MB)
```

The training CSV is **not** in this repository. Place it locally at:

```text
data/UNSW-NB15 /UNSW_NB15_training-set.csv
```

The folder name contains a trailing space. `phase1_data_preparation.ipynb`
searches `data/` recursively, so a different folder name also works.

Phase 1 recreates:

```text
data/processed/unsw/X_train.npy
data/processed/unsw/X_test.npy
data/processed/unsw/y_train.npy
data/processed/unsw/y_test.npy
data/processed/unsw/feature_names.json
```

## Run the notebooks

Start Jupyter from the project root:

```bash
jupyter notebook
```

Or open the `.ipynb` files in VS Code and select the kernel
**“Python (project .venv)”**.

Run in this order:

1. `phase0_setup.ipynb`
2. `phase1_data_preparation.ipynb`
3. `phase3_unsw_experiments.ipynb`
4. `phase4_final_comparison.ipynb`
5. `phase5_application.ipynb`

`phase3_unsw_experiments.ipynb` uses `QUICK_MODE = True` by default (seed 42).
Set it to `False` for the full 3-seed run; completed runs are skipped because
results are resumed from `results/results_unsw.csv`.

## Run the application

From the project root:

```bash
streamlit run phase5_application.py
```

Usually opens at `http://localhost:8501`. The app loads the existing bundle and
does not retrain.

Command-line checks:

```bash
python phase5_application.py check
python phase5_application.py predict --input test_files/unsw_mixed_20.csv
python phase5_application.py predict --input test_unsw_sample.csv --threshold 0.5
```

## Deploy online

The app is ready for **Streamlit Community Cloud** (free):

1. Push this repository to GitHub (it must be public, or the Streamlit account
   must have access).
2. Go to <https://share.streamlit.io> and choose **New app**.
3. Select the repository and branch `main`, and set the main file path to
   `phase5_application.py`.
4. Optionally choose Python 3.12 under **Advanced settings**.
5. Click **Deploy**. No secrets or external services are required.

The committed data needed by the hosted app is small: `y_train.npy`,
`y_test.npy`, `feature_names.json` (about 2 MB) plus the official test CSV
(15 MB). The training CSV and the `X_train`/`X_test` matrices stay local.

With the test CSV in the repository, the hosted **Evaluation** page can score
the official 82,332 rows in one click, using the deployed bundle. The
**Prediction** page and the Home page work fully online.

`.streamlit/config.toml` sets the visual theme and a 100 MB upload limit.

## Limitations

- Only UNSW-NB15 was studied, so conclusions may not generalize.
- Flow features only; this is not a raw packet or PCAP classifier.
- The official train/test attack proportions differ and the false-alarm rate is
  high (about 0.35 at 10% labeled data).
- Model choice was informed by test-set results, so reported numbers are
  slightly optimistic.
- joblib/pickle files must only be loaded from trusted sources.
