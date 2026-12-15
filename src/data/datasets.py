"""Dataset loading, Shepperd et al. (2013) cleaning, and multi-regime split builders."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

NASA_DIR = Path("data/raw/nasa_promise")
OOP_DIR = Path("data/raw/promise_oop")

# Chronological release order for PROMISE-OOP cross-release temporal shift
OOP_RELEASE_SEQUENCES: dict[str, list[str]] = {
    "ant": ["ant-1.3", "ant-1.4", "ant-1.5", "ant-1.6", "ant-1.7"],
    "camel": ["camel-1.0", "camel-1.2", "camel-1.4", "camel-1.6"],
    "jedit": ["jedit-3.2", "jedit-4.0", "jedit-4.1", "jedit-4.2", "jedit-4.3"],
    "lucene": ["lucene-2.0", "lucene-2.2", "lucene-2.4"],
    "poi": ["poi-1.5", "poi-2.0", "poi-2.5", "poi-3.0"],
    "xalan": ["xalan-2.4", "xalan-2.5", "xalan-2.6", "xalan-2.7"],
    "xerces": ["xerces-1.2", "xerces-1.3"],
}

CK_FEATURE_COLS = [
    "wmc", "dit", "noc", "cbo", "rfc", "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam", "ic", "cbm", "amc", "max_cc", "avg_cc",
]


@dataclass(frozen=True)
class DefectDataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    loc: np.ndarray
    feature_names: tuple[str, ...]
    n_raw_rows: int
    n_dropped_conflicts: int
    n_dropped_duplicates: int


def parse_binary_target(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip().str.lower()
    if set(s.unique()).issubset({"true", "false", "yes", "no", "y", "n", "1", "0", "1.0", "0.0"}):
        return s.isin({"true", "yes", "y", "1", "1.0"}).astype(int).to_numpy()
    num = pd.to_numeric(series, errors="coerce").fillna(0.0)
    return (num > 0).astype(int).to_numpy()


def clean_shepperd_df(
    X_df: pd.DataFrame,
    y: np.ndarray,
    loc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Apply Shepperd et al. (2013) cleaning: drop contradictory rows and exact duplicates."""
    n_raw = len(X_df)
    key_df = X_df.fillna(-999999.0)
    keys = list(map(tuple, key_df.to_numpy(dtype=float)))

    df_tmp = X_df.copy()
    df_tmp["_y"] = y
    df_tmp["_loc"] = loc
    df_tmp["_key"] = keys

    # 1. Remove contradictory feature-label rows
    nunique_y = df_tmp.groupby("_key")["_y"].transform("nunique")
    n_conflicts = int((nunique_y > 1).sum())
    df_no_conf = df_tmp[nunique_y == 1]

    # 2. Deduplicate exact feature rows
    before_dedup = len(df_no_conf)
    df_clean = df_no_conf.drop_duplicates(subset=["_key"], keep="first")
    n_dups = int(before_dedup - len(df_clean))

    feat_cols = list(X_df.columns)
    X_out = df_clean[feat_cols].to_numpy(dtype=float)
    y_out = df_clean["_y"].to_numpy(dtype=int)
    loc_out = np.maximum(np.nan_to_num(df_clean["_loc"].to_numpy(dtype=float), nan=1.0), 1.0)
    assert len(X_out) == n_raw - n_conflicts - n_dups
    return X_out, y_out, loc_out, n_conflicts, n_dups


def load_nasa_dataset(name: str) -> DefectDataset:
    path = NASA_DIR / f"{name}.csv"
    df = pd.read_csv(path)
    target_col = df.columns[-1]
    y_raw = parse_binary_target(df[target_col])
    feat_cols = [c for c in df.columns if c != target_col]
    X_df = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    loc_col = next((c for c in ["loc", "LOC_TOTAL", "LOC_EXECUTABLE"] if c in X_df.columns), feat_cols[0])
    loc_raw = np.maximum(X_df[loc_col].fillna(1.0).to_numpy(dtype=float), 1.0)
    X_c, y_c, loc_c, n_conf, n_dup = clean_shepperd_df(X_df, y_raw, loc_raw)
    return DefectDataset(
        name=name,
        X=X_c,
        y=y_c,
        loc=loc_c,
        feature_names=tuple(feat_cols),
        n_raw_rows=len(df),
        n_dropped_conflicts=n_conf,
        n_dropped_duplicates=n_dup,
    )


def load_oop_release(project: str, release: str) -> DefectDataset:
    path = OOP_DIR / project / f"{release}.csv"
    df = pd.read_csv(path)
    target_col = "bug" if "bug" in df.columns else df.columns[-1]
    y_raw = parse_binary_target(df[target_col])
    X_df = df[CK_FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    loc_raw = np.maximum(X_df["loc"].fillna(1.0).to_numpy(dtype=float), 1.0)
    X_c, y_c, loc_c, n_conf, n_dup = clean_shepperd_df(X_df, y_raw, loc_raw)
    return DefectDataset(
        name=release,
        X=X_c,
        y=y_c,
        loc=loc_c,
        feature_names=tuple(CK_FEATURE_COLS),
        n_raw_rows=len(df),
        n_dropped_conflicts=n_conf,
        n_dropped_duplicates=n_dup,
    )


def list_nasa_datasets() -> list[str]:
    return sorted(p.stem for p in NASA_DIR.glob("*.csv"))


def list_cross_release_pairs() -> list[tuple[str, str, str]]:
    """Return list of (project, train_release, test_release) chronological pairs."""
    pairs = []
    for proj, rels in OOP_RELEASE_SEQUENCES.items():
        for i in range(len(rels) - 1):
            pairs.append((proj, rels[i], rels[i + 1]))
    return pairs


def load_lopo_split(target_project: str) -> tuple[DefectDataset, DefectDataset]:
    """Leave-One-Project-Out: train on latest release of all other projects, test on target's latest release."""
    train_Xs, train_ys, train_locs = [], [], []
    for proj, rels in OOP_RELEASE_SEQUENCES.items():
        latest = rels[-1]
        ds = load_oop_release(proj, latest)
        if proj == target_project:
            test_ds = ds
        else:
            train_Xs.append(ds.X)
            train_ys.append(ds.y)
            train_locs.append(ds.loc)
    X_tr = np.vstack(train_Xs)
    y_tr = np.concatenate(train_ys)
    loc_tr = np.concatenate(train_locs)
    train_ds = DefectDataset(
        name=f"lopo_train_except_{target_project}",
        X=X_tr,
        y=y_tr,
        loc=loc_tr,
        feature_names=tuple(CK_FEATURE_COLS),
        n_raw_rows=len(y_tr),
        n_dropped_conflicts=0,
        n_dropped_duplicates=0,
    )
    return train_ds, test_ds


def assert_disjoint_indices(train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    overlap = set(map(int, train_idx)).intersection(set(map(int, test_idx)))
    if overlap:
        raise AssertionError(f"Train/test index leakage detected: {len(overlap)} overlapping indices.")
