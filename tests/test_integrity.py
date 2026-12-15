"""Automated unit & zero-leakage integrity tests for CEDR and evaluation pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.datasets import (
    assert_disjoint_indices,
    clean_shepperd_df,
    load_nasa_dataset,
    list_cross_release_pairs,
    load_lopo_split,
)
from src.evaluation.metrics import compute_all_metrics, effort_aware_metrics, expected_calibration_error
from src.models.baselines import build_all_competitors
from src.models.cedr import CEDRModel


def test_shepperd_cleaning_removes_duplicates_and_conflicts() -> None:
    X = pd.DataFrame(
        {
            "f1": [1.0, 1.0, 2.0, 2.0, 3.0],
            "loc": [10.0, 10.0, 20.0, 20.0, 0.0],
        }
    )
    # Row 0 & 1: exact duplicate (same label 1); Row 2 & 3: conflicting labels (0 vs 1); Row 4: LOC=0
    y = np.array([1, 1, 0, 1, 0])
    loc = X["loc"].to_numpy()
    Xc, yc, locc, n_conf, n_dup = clean_shepperd_df(X, y, loc)
    assert n_conf == 2
    assert n_dup == 1
    assert len(Xc) == 2
    assert np.all(locc >= 1.0)


def test_disjoint_indices_assertion() -> None:
    assert_disjoint_indices(np.array([0, 1, 2]), np.array([3, 4, 5]))
    with pytest.raises(AssertionError):
        assert_disjoint_indices(np.array([0, 1, 2]), np.array([2, 3, 4]))


def test_effort_aware_metric_invariants() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=float)
    loc = np.array([5, 10, 100, 200, 150, 80, 15, 300, 50, 90], dtype=float)
    # Oracle score: y / loc puts smallest defective modules first
    oracle_scores = y * 1000.0 + (1.0 / loc)
    rec_opt, popt_opt, _ = effort_aware_metrics(y, oracle_scores, loc, budget=0.20)
    assert abs(popt_opt - 1.0) < 1e-6
    assert 0.0 <= rec_opt <= 1.0

    # Worst score: non-defective largest first
    worst_scores = (1.0 - y) * 1000.0 + loc
    _, popt_worst, _ = effort_aware_metrics(y, worst_scores, loc, budget=0.20)
    assert abs(popt_worst - 0.0) < 1e-6


def test_cedr_deterministic_and_zero_test_leakage() -> None:
    ds = load_nasa_dataset("kc2")
    n = len(ds.y)
    split = int(0.75 * n)
    X_tr, y_tr, loc_tr = ds.X[:split], ds.y[:split], ds.loc[:split]
    X_te, loc_te = ds.X[split:], ds.loc[split:]

    m1 = CEDRModel(seed=42, inner_splits=3).fit(X_tr, y_tr, loc_tr)
    m2 = CEDRModel(seed=42, inner_splits=3).fit(X_tr, y_tr, loc_tr)

    p1 = m1.predict_proba(X_te)
    p2 = m2.predict_proba(X_te)
    s1 = m1.predict_ranking_score(X_te, loc_te)
    s2 = m2.predict_ranking_score(X_te, loc_te)

    assert m1.alpha_ == m2.alpha_
    assert m1.threshold_ == m2.threshold_
    assert m1.calibrator_type_ == m2.calibrator_type_
    assert np.allclose(p1, p2, atol=1e-12)
    assert np.allclose(s1, s2, atol=1e-12)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))

    # Zero-leakage test: perturbing test row 0 must not alter predictions on test rows 1..end
    X_te_mod = X_te.copy()
    X_te_mod[0] = X_te_mod[0] * 1000.0 + 9999.0
    p1_mod = m1.predict_proba(X_te_mod)
    assert np.allclose(p1[1:], p1_mod[1:], atol=1e-12)


def test_all_competitors_fit_and_score_cleanly() -> None:
    ds = load_nasa_dataset("kc2")
    split = int(0.75 * len(ds.y))
    X_tr, y_tr, loc_tr = ds.X[:split], ds.y[:split], ds.loc[:split]
    X_te, y_te, loc_te = ds.X[split:], ds.y[split:], ds.loc[split:]

    models = build_all_competitors(seed=42)
    models["CEDR"] = CEDRModel(seed=42, inner_splits=3)
    assert len(models) == 12

    for name, mdl in models.items():
        mdl.fit(X_tr, y_tr, loc_tr)
        p = mdl.predict_proba(X_te)
        s = mdl.predict_ranking_score(X_te, loc_te)
        metrics = compute_all_metrics(y_te, p, s, loc_te, threshold=mdl.threshold_)
        for k, v in metrics.items():
            assert np.isfinite(v), f"{name} produced non-finite {k}={v}"
        assert 0.0 <= expected_calibration_error(y_te, p) <= 1.0


def test_multirelease_and_lopo_loaders() -> None:
    pairs = list_cross_release_pairs()
    assert len(pairs) == 20
    tr, te = load_lopo_split("ant")
    assert tr.X.shape[1] == 20 and te.X.shape[1] == 20
    assert len(tr.y) > 1000 and len(te.y) > 100
