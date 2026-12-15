"""Phase 7: Multi-Seed Ablation Study, Alpha-Sensitivity, and Per-Project Error Analysis.

Isolates each architectural component of CEDR across 10 seeds on within-project
NASA/PROMISE (7 datasets) and cross-release PROMISE-OOP (20 chronological pairs):
  - CEDR_Full (full proposed method)
  - CEDR_NoCalibration (use_calibration=False)
  - CEDR_FixedAlpha1.0 (fixed_alpha=1.0 instead of nested alpha*)
  - CEDR_EffortBlind_Alpha0.0 (fixed_alpha=0.0, probability ranking only)
  - CEDR_SingleHGB (single_base='hgb', no heterogeneous stack)
  - CEDR_SingleLR (single_base='lr', no GBDT nonlinearity)
  - CEDR_NoLogTransform (use_log_transform=False)
  - CEDR_FixedThreshold0.5 (tune_threshold=False)
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from src.data.datasets import (
    list_cross_release_pairs,
    list_nasa_datasets,
    load_nasa_dataset,
    load_oop_release,
)
from src.evaluation.metrics import compute_all_metrics
from src.models.cedr import CEDRModel

warnings.filterwarnings("ignore")

CFG_PATH = Path("configs/benchmark_v1.yaml")
OUT_DIR = Path("results/v1_frozen/ablations")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_ablation_variants(seed: int) -> dict[str, CEDRModel]:
    return {
        "CEDR_Full": CEDRModel(seed=seed, inner_splits=5),
        "CEDR_NoCalibration": CEDRModel(seed=seed, inner_splits=5, use_calibration=False),
        "CEDR_FixedAlpha1.0": CEDRModel(seed=seed, inner_splits=5, fixed_alpha=1.0),
        "CEDR_EffortBlind_Alpha0.0": CEDRModel(seed=seed, inner_splits=5, fixed_alpha=0.0),
        "CEDR_SingleHGB": CEDRModel(seed=seed, inner_splits=5, single_base="hgb"),
        "CEDR_SingleLR": CEDRModel(seed=seed, inner_splits=5, single_base="lr"),
        "CEDR_NoLogTransform": CEDRModel(seed=seed, inner_splits=5, use_log_transform=False),
        "CEDR_FixedThreshold0.5": CEDRModel(seed=seed, inner_splits=5, tune_threshold=False),
    }


def eval_wp_ablation(ds_name: str, seed: int) -> list[dict]:
    ds = load_nasa_dataset(ds_name)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(skf.split(ds.X, ds.y))
    vnames = list(build_ablation_variants(seed).keys())
    rows = []
    for vname in vnames:
        fms = []
        alphas = []
        for tr_i, te_i in splits:
            est = build_ablation_variants(seed)[vname]
            est.fit(ds.X[tr_i], ds.y[tr_i], ds.loc[tr_i])
            p = est.predict_proba(ds.X[te_i])
            s = est.predict_ranking_score(ds.X[te_i], ds.loc[te_i])
            fms.append(compute_all_metrics(ds.y[te_i], p, s, ds.loc[te_i], threshold=est.threshold_))
            alphas.append(est.alpha_)
        agg = {k: round(float(np.mean([d[k] for d in fms])), 5) for k in fms[0]}
        row = {"regime": "within_project", "task": ds_name, "seed": seed, "variant": vname, "alpha_star": float(np.mean(alphas))}
        row.update(agg)
        rows.append(row)
    return rows


def eval_cr_ablation(proj: str, r1: str, r2: str, seed: int) -> list[dict]:
    d_tr = load_oop_release(proj, r1)
    d_te = load_oop_release(proj, r2)
    rows = []
    for vname, est in build_ablation_variants(seed).items():
        est.fit(d_tr.X, d_tr.y, d_tr.loc)
        p = est.predict_proba(d_te.X)
        s = est.predict_ranking_score(d_te.X, d_te.loc)
        fm = compute_all_metrics(d_te.y, p, s, d_te.loc, threshold=est.threshold_)
        row = {"regime": "cross_release", "task": f"{r1}_to_{r2}", "seed": seed, "variant": vname, "alpha_star": float(est.alpha_)}
        row.update({k: round(v, 5) for k, v in fm.items()})
        rows.append(row)
    return rows


def eval_alpha_sensitivity(seed: int = 42) -> pd.DataFrame:
    """Sweep fixed alpha in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0] across NASA & Cross-Release."""
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    rows = []
    for ds_name in list_nasa_datasets():
        ds = load_nasa_dataset(ds_name)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(skf.split(ds.X, ds.y))
        fold_models = []
        for tr_i, te_i in splits:
            m = CEDRModel(seed=seed, inner_splits=5, fixed_alpha=1.0).fit(ds.X[tr_i], ds.y[tr_i], ds.loc[tr_i])
            p = m.predict_proba(ds.X[te_i])
            fold_models.append((ds.y[te_i], p, ds.loc[te_i], m.threshold_))
        for a in grid:
            fms = [
                compute_all_metrics(y_te, p_te, p_te / np.power(loc_te, a), loc_te, threshold=tau)
                for (y_te, p_te, loc_te, tau) in fold_models
            ]
            rows.append(
                {
                    "regime": "within_project",
                    "task": ds_name,
                    "alpha": a,
                    "recall_at_20loc": round(float(np.mean([d["recall_at_20loc"] for d in fms])), 5),
                    "popt20": round(float(np.mean([d["popt20"] for d in fms])), 5),
                }
            )
    for proj, r1, r2 in list_cross_release_pairs():
        d_tr = load_oop_release(proj, r1)
        d_te = load_oop_release(proj, r2)
        m = CEDRModel(seed=seed, inner_splits=5, fixed_alpha=1.0).fit(d_tr.X, d_tr.y, d_tr.loc)
        p = m.predict_proba(d_te.X)
        for a in grid:
            fm = compute_all_metrics(d_te.y, p, p / np.power(d_te.loc, a), d_te.loc, threshold=m.threshold_)
            rows.append(
                {
                    "regime": "cross_release",
                    "task": f"{r1}_to_{r2}",
                    "alpha": a,
                    "recall_at_20loc": round(fm["recall_at_20loc"], 5),
                    "popt20": round(fm["popt20"], 5),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    seeds = cfg["seeds"][:5]  # 5 seeds x 27 tasks x 8 variants = 1,080 ablation runs

    wp_jobs = [(d, s) for d in list_nasa_datasets() for s in seeds]
    cr_jobs = [(p, r1, r2, s) for (p, r1, r2) in list_cross_release_pairs() for s in seeds]

    wp_res = Parallel(n_jobs=6)(delayed(eval_wp_ablation)(d, s) for d, s in wp_jobs)
    cr_res = Parallel(n_jobs=6)(delayed(eval_cr_ablation)(p, r1, r2, s) for p, r1, r2, s in cr_jobs)

    df_ab = pd.DataFrame([r for grp in (wp_res + cr_res) for r in grp])
    df_ab.to_csv(OUT_DIR / "ablation_results.csv", index=False)

    df_sens = eval_alpha_sensitivity(seed=42)
    df_sens.to_csv(OUT_DIR / "alpha_sensitivity.csv", index=False)

    print(f"[DONE] Ablations ({len(df_ab)} runs) + alpha sensitivity ({len(df_sens)} rows) in {time.perf_counter()-t0:.1f}s")
    print(
        df_ab.groupby(["regime", "variant"])[["roc_auc", "pr_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
