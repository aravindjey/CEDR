"""Forensic data-quality audit of PROMISE / NASA MDP and PROMISE-OOP datasets.

Quantifies Shepperd et al. (2013) anomalies: exact duplicates, conflicting labels,
missing values, constant features, invalid LOC, and class imbalance / ZeroR accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


def clean_cm1_from_manifest() -> None:
    cm1 = Path("data/raw/nasa_promise/cm1.csv")
    if cm1.exists():
        cm1.unlink()
    mpath = Path("data/dataset_manifest.json")
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["nasa_promise"] = [r for r in m["nasa_promise"] if r["dataset"] != "cm1"]
        mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")


def parse_binary_target(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip().str.lower()
    if set(s.unique()).issubset({"true", "false", "yes", "no", "y", "n", "1", "0", "1.0", "0.0"}):
        return s.isin({"true", "yes", "y", "1", "1.0"}).astype(int).to_numpy()
    num = pd.to_numeric(series, errors="coerce").fillna(0)
    return (num > 0).astype(int).to_numpy()


def audit_df(df: pd.DataFrame, target_col: str, drop_cols: list[str], loc_candidates: list[str]) -> dict:
    y = parse_binary_target(df[target_col])
    feat_cols = [c for c in df.columns if c not in drop_cols and c != target_col]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")

    n_rows = len(df)
    n_missing_rows = int(X.isna().any(axis=1).sum())
    X_filled = X.fillna(-999999.0)

    # Exact duplicates (feature + label)
    full_dup = pd.concat([X_filled, pd.Series(y, name="_y")], axis=1)
    n_exact_dups = int(full_dup.duplicated(keep="first").sum())

    # Conflicting labels (identical features, >1 unique label)
    grouped = full_dup.groupby(list(X_filled.columns), sort=False)["_y"].nunique()
    conflicting_groups = grouped[grouped > 1]
    if len(conflicting_groups) > 0:
        conflict_keys = set(conflicting_groups.index)
        n_conflicting_rows = int(
            X_filled.apply(tuple, axis=1).isin(conflict_keys).sum()
        )
    else:
        n_conflicting_rows = 0

    n_constant_feats = int((X.nunique(dropna=True) <= 1).sum())
    loc_col = next((c for c in loc_candidates if c in X.columns), None)
    n_nonpos_loc = int((X[loc_col] <= 0).sum()) if loc_col is not None else -1

    pos_rate = float(y.mean())
    zeror_acc = float(max(pos_rate, 1.0 - pos_rate))
    return {
        "n_rows": n_rows,
        "n_features": len(feat_cols),
        "defect_rate": round(pos_rate, 4),
        "zeror_accuracy": round(zeror_acc, 4),
        "n_missing_rows": n_missing_rows,
        "n_exact_dups": n_exact_dups,
        "pct_exact_dups": round(100.0 * n_exact_dups / max(1, n_rows), 2),
        "n_conflicting_rows": n_conflicting_rows,
        "pct_conflicting_rows": round(100.0 * n_conflicting_rows / max(1, n_rows), 2),
        "n_constant_feats": n_constant_feats,
        "loc_col": loc_col or "NONE",
        "n_nonpos_loc": n_nonpos_loc,
    }


def main() -> None:
    clean_cm1_from_manifest()
    rows = []

    # 1. NASA/PROMISE
    for p in sorted(Path("data/raw/nasa_promise").glob("*.csv")):
        df = pd.read_csv(p)
        target_col = df.columns[-1]
        res = audit_df(df, target_col, drop_cols=[], loc_candidates=["loc", "LOC_TOTAL", "LOC_EXECUTABLE"])
        res["suite"] = "nasa_promise"
        res["dataset"] = p.stem
        rows.append(res)

    # 2. PROMISE-OOP
    for p in sorted(Path("data/raw/promise_oop").rglob("*.csv")):
        df = pd.read_csv(p)
        target_col = "bug" if "bug" in df.columns else df.columns[-1]
        drop_cols = [c for c in ["name", "name.1", "version"] if c in df.columns]
        res = audit_df(df, target_col, drop_cols=drop_cols, loc_candidates=["loc", "LOC"])
        res["suite"] = "promise_oop"
        res["dataset"] = p.stem
        rows.append(res)

    out_df = pd.DataFrame(rows)
    cols = [
        "suite", "dataset", "n_rows", "n_features", "defect_rate", "zeror_accuracy",
        "n_missing_rows", "n_exact_dups", "pct_exact_dups", "n_conflicting_rows",
        "pct_conflicting_rows", "n_constant_feats", "loc_col", "n_nonpos_loc",
    ]
    out_df = out_df[cols]
    out_path = Path("research/reproduction/data_quality_audit.csv")
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved forensic data-quality audit to {out_path}")


if __name__ == "__main__":
    main()
