"""Shared helpers for DLC Assignment 1 (CIC-IDS2017, leakage-free pipeline).

Everything that is *stateless* (does not learn from data) lives here: loading,
column/label fixes, hashing, metrics. Steps that learn from data (imputer,
scaler, constant-feature removal) are built by `build_preprocessor()` and are
always fitted on the training split only.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths and seeds
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]


def _find_data_dir() -> Path:
    """Locate the folder with the eight CIC-IDS2017 CSV files.

    Priority: the CICIDS_DIR environment variable, then the common locations
    (data/MachineLearningCVE, MachineLearningCSV/MachineLearningCVE, ...).
    The first candidate that exists is used; otherwise the default path is
    returned so the error message points at it.
    """
    env = os.environ.get("CICIDS_DIR")
    if env:
        return Path(env)
    candidates = [
        ROOT / "data" / "MachineLearningCVE",
        ROOT / "MachineLearningCSV" / "MachineLearningCVE",
        ROOT / "MachineLearningCSV",
        ROOT / "MachineLearningCVE",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


DATA_DIR = _find_data_dir()
ART = ROOT / "artifacts"          # big intermediate files (git-ignored)
RES = ROOT / "results"            # small result files, tables, figures (committed)
FIG = RES / "figures"
TAB = RES / "tables"
for _d in (ART, RES, FIG, TAB):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

FILES = [  # (file name, short day tag)
    ("Monday-WorkingHours.pcap_ISCX.csv", "Mon"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", "Tue"),
    ("Wednesday-workingHours.pcap_ISCX.csv", "Wed"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", "Thu-AM"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Thu-PM"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", "Fri-AM"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Fri-PM-PortScan"),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "Fri-PM-DDoS"),
]

# Columns that by definition cannot be negative (durations, IATs, counts,
# lengths, header lengths, window sizes, rates).
NON_NEGATIVE_PATTERNS = [
    "Duration", "IAT", "Packets", "Length", "Header Length", "Init_Win_bytes",
    "Bytes/s", "Packets/s", "Size", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active", "Idle", "Bulk", "Subflow", "Flag",
]
# Init_Win_bytes == -1 means "window not observed" in CICFlowMeter: keep that
# information as a binary flag before clipping.
WINDOW_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]


def set_seeds(seed: int = SEED) -> None:
    """Fix seeds for Python, NumPy and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_raw(data_dir: Path = DATA_DIR, nrows: int | None = None) -> pd.DataFrame:
    """Load all eight CSVs, strip column names, numeric columns as float32.

    Files are read with latin-1 so that the broken dash in the web-attack labels
    never raises a UnicodeDecodeError; the label is repaired later.
    """
    frames = []
    for fname, day in FILES:
        path = Path(data_dir) / fname
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: "float32" for c in header if c.strip() != "Label"}
        dtypes.update({c: "object" for c in header if c.strip() == "Label"})
        df = pd.read_csv(path, dtype=dtypes, encoding="latin-1", nrows=nrows,
                         low_memory=False)
        df.columns = df.columns.str.strip()
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = df["day"].astype("category")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("Label", "label_orig", "y", "day")]


# --------------------------------------------------------------------------
# Stateless cleaning
# --------------------------------------------------------------------------
_WEB_RE = re.compile(r"^Web Attack\s*[^A-Za-z]+\s*")


def fix_label(s: pd.Series) -> pd.Series:
    """'Web Attack \x96 Brute Force' / 'Web Attack ï¿½ XSS' -> 'Web Attack - ...'."""
    return s.astype(str).str.strip().str.replace(_WEB_RE, "Web Attack - ", regex=True)


def non_ascii_labels(s: pd.Series) -> pd.Series:
    """Counts of label strings that contain non-ASCII characters."""
    m = s.astype(str).map(lambda v: any(ord(ch) > 127 for ch in v))
    return s[m].value_counts()


def non_negative_columns(cols) -> list[str]:
    return [c for c in cols if any(p in c for p in NON_NEGATIVE_PATTERNS)]


def identical_column_groups(df: pd.DataFrame, cols) -> list[list[str]]:
    """Groups of columns whose values are identical on every row (NaN==NaN)."""
    hashes = {}
    for c in cols:
        h = pd.util.hash_pandas_object(df[c], index=False).values
        key = (h.sum(dtype=np.uint64), h[: 1000].tobytes())
        hashes.setdefault(key, []).append(c)
    groups = []
    for cand in hashes.values():
        while len(cand) > 1:
            first, rest = cand[0], cand[1:]
            same = [c for c in rest if df[first].equals(df[c])]
            if same:
                groups.append([first] + same)
            cand = [c for c in rest if c not in same]
    return groups


def row_hash(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of every feature vector (index ignored)."""
    return pd.util.hash_pandas_object(X, index=False).values


# --------------------------------------------------------------------------
# Learned preprocessing (fit on train only)
# --------------------------------------------------------------------------
def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor():
    """Imputer -> signed log1p -> drop constant features -> StandardScaler."""
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),          # learns medians
        ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("drop_const", VarianceThreshold(threshold=0.0)),     # learns which columns are constant
        ("scale", StandardScaler()),                          # learns mean/std
    ])


# --------------------------------------------------------------------------
# Data access for Parts 2-3
# --------------------------------------------------------------------------
def load_processed():
    """Return dict with X/y/label arrays for train/val/test (already preprocessed)."""
    d = np.load(ART / "processed.npz", allow_pickle=True)
    out = {k: d[k] for k in d.files}
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def best_f1_threshold(y_true, scores):
    """Threshold that maximises F1 on the given (validation) data."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))   # last point has no threshold
    return float(t[i]), float(f1[i])


def metrics_at(y_true, scores, thr) -> dict:
    from sklearn.metrics import (average_precision_score, confusion_matrix,
                                 f1_score, precision_score, recall_score,
                                 roc_auc_score)
    y_pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, scores),
        "ROC-AUC": roc_auc_score(y_true, scores),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "FPR": fp / max(fp + tn, 1),
        "Accuracy": (tp + tn) / len(y_true),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "threshold": float(thr),
    }


def per_label_recall(labels, y_pred) -> pd.DataFrame:
    df = pd.DataFrame({"label": labels, "pred": y_pred})
    g = df.groupby("label")["pred"]
    out = pd.DataFrame({"detected": g.sum(), "total": g.size()})
    out["recall"] = out["detected"] / out["total"]
    out.loc["BENIGN", "detected"] = np.nan   # recall is not defined for benign
    out.loc["BENIGN", "recall"] = np.nan
    out["detected / total"] = out.apply(
        lambda r: "-" if pd.isna(r["detected"]) else f"{int(r['detected'])} / {int(r['total'])}",
        axis=1)
    return out.sort_values("total", ascending=False)


def save_json(obj, name: str) -> None:
    with open(RES / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(name: str):
    with open(RES / name) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0


def hardware_info() -> dict:
    import platform
    info = {"python": platform.python_version(), "machine": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return info
