# DLC Assignment 1 — Leakage-free data preparation and MLP-based intrusion detection

Team: Leila, Aidana · Course: Deep Learning in Cybersecurity · Dataset: CIC-IDS2017 (MachineLearningCSV)

Binary detection (BENIGN = 0, any attack = 1) with a leakage-free pipeline, an MLP written in
PyTorch, logistic-regression and gradient-boosting baselines, and an experiment that measures how
much a leaky pipeline inflates the results.

## Repository layout

```
src/common.py               loading, stateless cleaning, hashing, preprocessing pipeline, metrics
src/models.py               MLP class + checkpoint save/load
notebooks/01_data_audit.ipynb        Task 1  audit
notebooks/02_cleaning_splits.ipynb   Task 2  columns -> dedup -> split -> train-only preprocessing, overlap proof, manifest
notebooks/03_baselines.ipynb         Task 3  logistic regression + HistGradientBoosting, tuned on validation
notebooks/04_mlp.ipynb               Task 4  MLP, own training loop, early stopping, 3 seeds, cost
notebooks/05_evaluation.ipynb        Task 5  thresholds on validation, ONE test evaluation, per-attack recall, errors
notebooks/06_leakage.ipynb           Task 6  naive (leaky) vs clean pipeline
scripts/make_report_numbers.py       results/*.json -> report/generated/*.tex (numbers + tables for the report)
splits/split_manifest.parquet        row_id, feature_hash, split for every row (created by notebook 02)
results/                             small results: json, tables (csv), figures (png)
report/main.tex                      IEEE report (Overleaf)
artifacts/                           large intermediate files (git-ignored, re-created)
```

## Data (not in the repository)

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   (https://www.unb.ca/cic/datasets/ids-2017.html → "Download this dataset" → `CIC-IDS-2017/CSVs`).
2. Check the archive: `md5sum -c MachineLearningCSV.md5` (Windows: `certutil -hashfile MachineLearningCSV.zip MD5`).
3. Put the eight CSVs in any of these locations (auto-detected by `src/common.py`):
   `data/MachineLearningCVE/`, `MachineLearningCSV/MachineLearningCVE/`, or `MachineLearningCVE/`.
   Another location can be set with the environment variable `CICIDS_DIR=/path/to/csvs`.

Do not use `GeneratedLabelledFlows.zip` or the PCAPs.

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh                     # or open the notebooks in Jupyter and run 01 → 06 in order
```

Run order matters: 01 → 02 → 03 → 04 → 05 → 06. Each notebook reads the files written by the previous ones.
Notebook 05 is the only place where the test set is scored; run it once.

After the notebooks: `python scripts/make_report_numbers.py`, then upload `report/` and
`results/figures/` to Overleaf (template: IEEE conference).

## Seeds and reproducibility

* `SEED = 42` (`src/common.py`) for NumPy, Python, PyTorch and every scikit-learn `random_state`.
* MLP final runs: seeds 42, 43, 44. `torch.use_deterministic_algorithms(True)` on CPU.
* The split is fully defined by `splits/split_manifest.parquet` (row_id = position of the row in the
  eight CSV files read in the order of `src/common.FILES`, after removing empty rows).

## Hardware and expected run time

Tested on: Intel (Raptor Lake-class, 24 logical cores), Windows, Python 3.12.10,
PyTorch 2.16.0+cpu, 16 GB RAM (CPU only, no GPU).
Expected run time on a 4–8-core laptop with 16 GB RAM (approximate, full data):

| notebook | time |
|---|---|
| 01 audit | 2–4 min |
| 02 cleaning + splits | 3–5 min |
| 03 baselines | 10–20 min |
| 04 MLP (search + 3 seeds) | 30–60 min |
| 05 evaluation | 2–5 min |
| 06 leakage | 5–10 min |

Peak memory is about 4–5 GB. With 8 GB RAM close other programs; if it is not enough, reduce the data
and state it in the report.

## Key decisions (details in the report)

* Columns removed **before** deduplication: exact copies of other columns (incl. `Fwd Header Length.1`)
  and `Destination Port` (shortcut feature).
* Stateless fixes before deduplication: label repair, Inf→NaN, `Init_Win_bytes == -1` flag, clip
  impossible negatives at 0.
* Conflicting duplicates (same features, BENIGN vs ATTACK) dropped completely; exact duplicates keep the first copy.
* Split 70/15/15 stratified by the original label; overlap of feature hashes between splits = 0/0/0.
* Imputer, constant-feature removal and scaler fitted on train only (`src/common.build_preprocessor`).
* Hyperparameters, early stopping and thresholds (max F1) chosen on validation only.
