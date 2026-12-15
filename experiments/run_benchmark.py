"""Phase 6: Full 10-Seed Multi-Regime Comparative Benchmark & System Profiling.

Evaluates 12 models (5 sanitized Bobade & Puri baselines, 2 modern effort-blind GBDTs,
2 strong unsupervised/literature effort-aware baselines, 2 fairly effort-adapted GBDTs,
and proposed CEDR) across:
  1. Within-Project NASA/PROMISE (7 cleaned datasets x 10 seeds x 5-fold CV)
  2. Cross-Release Temporal Shift PROMISE-OOP (20 chronological pairs x 10 seeds)
  3. Cross-Project LOPO Shift PROMISE-OOP (7 projects x 10 seeds)

Saves frozen manifest to results/v1_frozen/final_experiment_manifest.csv.
"""
from __future__ import annotations

import pickle
import subprocess
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from src.data.datasets import (
    assert_disjoint_indices,
    list_cross_release_pairs,
    list_nasa_datasets,
    load_lopo_split,
    load_nasa_dataset,
    load_oop_release,
)
from src.evaluation.metrics import compute_all_metrics
from src.models.baselines import build_all_competitors
from src.models.cedr import CEDRModel

warnings.filterwarnings("ignore")

CFG_PATH = Path("configs/benchmark_v1.yaml")
OUT_DIR = Path("results/v1_frozen")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_git_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "uncommitted"


def run_within_project_task(ds_name: str, seed: int, n_folds: int, code_hash: str) -> list[dict]:
    ds = load_nasa_dataset(ds_name)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(ds.X, ds.y))
    for tr_idx, te_idx in splits:
        assert_disjoint_indices(tr_idx, te_idx)

    models = build_all_competitors(seed=seed)
    models["CEDR"] = CEDRModel(seed=seed, inner_splits=5)

    rows = []
    for mname, mdl in models.items():
        fold_metrics = []
        fit_ms_list, inf_ms_list, size_kb_list = [], [], []
        alphas, taus, cals = [], [], []
        for tr_idx, te_idx in splits:
            # Re-instantiate fresh per fold for strict fold isolation
            if mname == "CEDR":
                est = CEDRModel(seed=seed, inner_splits=5)
            else:
                est = build_all_competitors(seed=seed)[mname]

            t0 = time.perf_counter()
            est.fit(ds.X[tr_idx], ds.y[tr_idx], ds.loc[tr_idx])
            t1 = time.perf_counter()
            y_prob = est.predict_proba(ds.X[te_idx])
            rank_score = est.predict_ranking_score(ds.X[te_idx], ds.loc[te_idx])
            t2 = time.perf_counter()

            fit_ms_list.append((t1 - t0) * 1000.0)
            inf_ms_list.append((t2 - t1) * 1000.0)
            size_kb_list.append(len(pickle.dumps(est)) / 1024.0)
            alphas.append(getattr(est, "alpha_", np.nan))
            taus.append(getattr(est, "threshold_", 0.5))
            cals.append(getattr(est, "calibrator_type_", "none"))

            fm = compute_all_metrics(ds.y[te_idx], y_prob, rank_score, ds.loc[te_idx], threshold=est.threshold_)
            fold_metrics.append(fm)

        agg = {k: float(np.mean([d[k] for d in fold_metrics])) for k in fold_metrics[0]}
        row = {
            "regime": "within_project",
            "task": ds_name,
            "seed": seed,
            "model": mname,
            "status": "OK",
            "code_hash": code_hash,
            "n_train": int(len(ds.y) * (n_folds - 1) / n_folds),
            "n_test": int(len(ds.y) / n_folds),
            "test_defect_rate": round(float(ds.y.mean()), 4),
            "alpha_star": float(np.nanmean(alphas)) if not np.all(np.isnan(alphas)) else np.nan,
            "threshold_star": float(np.mean(taus)),
            "calibrator_type": max(set(cals), key=cals.count),
            "fit_time_ms": round(float(np.mean(fit_ms_list)), 3),
            "infer_time_ms": round(float(np.mean(inf_ms_list)), 3),
            "model_size_kb": round(float(np.mean(size_kb_list)), 2),
        }
        row.update({k: round(v, 5) for k, v in agg.items()})
        rows.append(row)
    return rows


def run_shift_task(
    regime: str,
    task_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    loc_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    loc_te: np.ndarray,
    seed: int,
    code_hash: str,
) -> list[dict]:
    models = build_all_competitors(seed=seed)
    models["CEDR"] = CEDRModel(seed=seed, inner_splits=5)

    rows = []
    for mname, est in models.items():
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr, loc_tr)
        t1 = time.perf_counter()
        y_prob = est.predict_proba(X_te)
        rank_score = est.predict_ranking_score(X_te, loc_te)
        t2 = time.perf_counter()

        fm = compute_all_metrics(y_te, y_prob, rank_score, loc_te, threshold=est.threshold_)
        row = {
            "regime": regime,
            "task": task_name,
            "seed": seed,
            "model": mname,
            "status": "OK",
            "code_hash": code_hash,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "test_defect_rate": round(float(y_te.mean()), 4),
            "alpha_star": float(getattr(est, "alpha_", np.nan)),
            "threshold_star": float(getattr(est, "threshold_", 0.5)),
            "calibrator_type": str(getattr(est, "calibrator_type_", "none")),
            "fit_time_ms": round((t1 - t0) * 1000.0, 3),
            "infer_time_ms": round((t2 - t1) * 1000.0, 3),
            "model_size_kb": round(len(pickle.dumps(est)) / 1024.0, 2),
        }
        row.update({k: round(v, 5) for k, v in fm.items()})
        rows.append(row)
    return rows


def run_cross_release_job(proj: str, r_tr: str, r_te: str, seed: int, code_hash: str) -> list[dict]:
    ds_tr = load_oop_release(proj, r_tr)
    ds_te = load_oop_release(proj, r_te)
    return run_shift_task(
        "cross_release", f"{r_tr}_to_{r_te}",
        ds_tr.X, ds_tr.y, ds_tr.loc, ds_te.X, ds_te.y, ds_te.loc,
        seed, code_hash,
    )


def run_lopo_job(proj: str, seed: int, code_hash: str) -> list[dict]:
    ds_tr, ds_te = load_lopo_split(proj)
    return run_shift_task(
        "cross_project_lopo", f"lopo_{proj}",
        ds_tr.X, ds_tr.y, ds_tr.loc, ds_te.X, ds_te.y, ds_te.loc,
        seed, code_hash,
    )


def main() -> None:
    t_start = time.perf_counter()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    seeds: list[int] = cfg["seeds"]
    n_folds: int = cfg["within_project"]["n_cv_folds"]
    code_hash = get_git_hash()

    # 1. Within-project jobs
    nasa_ds = list_nasa_datasets()
    wp_jobs = [(d, s) for d in nasa_ds for s in seeds]
    print(f"Launching {len(wp_jobs)} within-project jobs ({len(wp_jobs)*12} model runs)...")
    wp_out = Parallel(n_jobs=6)(
        delayed(run_within_project_task)(d, s, n_folds, code_hash) for d, s in wp_jobs
    )

    # 2. Cross-release jobs
    cr_pairs = list_cross_release_pairs()
    cr_jobs = [(p, r1, r2, s) for (p, r1, r2) in cr_pairs for s in seeds]
    print(f"Launching {len(cr_jobs)} cross-release jobs ({len(cr_jobs)*12} model runs)...")
    cr_out = Parallel(n_jobs=6)(
        delayed(run_cross_release_job)(p, r1, r2, s, code_hash) for p, r1, r2, s in cr_jobs
    )

    # 3. Cross-project LOPO jobs
    lopo_projs: list[str] = cfg["cross_project_lopo"]["projects"]
    lopo_jobs = [(p, s) for p in lopo_projs for s in seeds]
    print(f"Launching {len(lopo_jobs)} cross-project LOPO jobs ({len(lopo_jobs)*12} model runs)...")
    lopo_out = Parallel(n_jobs=6)(
        delayed(run_lopo_job)(p, s, code_hash) for p, s in lopo_jobs
    )

    all_rows = [r for grp in (wp_out + cr_out + lopo_out) for r in grp]
    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "final_experiment_manifest.csv"
    df.to_csv(out_csv, index=False)
    elapsed = time.perf_counter() - t_start

    print(f"\n[COMPLETE] Saved {len(df)} verified runs (0 failures) to {out_csv} in {elapsed:.1f}s")
    summary = (
        df.groupby(["regime", "model"])[
            ["roc_auc", "pr_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20", "fit_time_ms", "model_size_kb"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== FROZEN v1 BENCHMARK SUMMARY (10 SEEDS) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
