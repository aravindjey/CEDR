"""Evaluation metrics for Software Defect Prediction: discrimination, calibration, and effort-aware QA."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width probability bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def effort_aware_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    loc: np.ndarray,
    budget: float = 0.20,
) -> tuple[float, float, float]:
    """Compute effort-aware QA metrics at inspection budget (default 20% LOC).

    Returns:
        (recall_at_budget, popt_at_budget, pci_at_budget)
        where pci_at_budget is the proportion of modules inspected at `budget` LOC.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    e = np.maximum(np.asarray(loc, dtype=float), 1.0)
    total_defects = float(y.sum())
    total_effort = float(e.sum())
    n = len(y)
    if total_defects <= 0 or total_effort <= 0 or n == 0:
        return 0.0, 0.0, 0.0

    def curve_stats(order: np.ndarray) -> tuple[float, float, float]:
        e_ord = e[order]
        y_ord = y[order]
        cum_e = np.cumsum(e_ord) / total_effort
        cum_y = np.cumsum(y_ord) / total_defects
        cum_n = np.arange(1, n + 1, dtype=float) / n
        x = np.concatenate([[0.0], cum_e])
        yv = np.concatenate([[0.0], cum_y])
        nv = np.concatenate([[0.0], cum_n])

        rec_b = float(np.interp(budget, x, yv))
        pci_b = float(np.interp(budget, x, nv))
        mask = x <= budget
        xb = np.concatenate([x[mask], [budget]])
        yb = np.concatenate([yv[mask], [rec_b]])
        area = float(np.trapezoid(yb, xb))
        return rec_b, area, pci_b

    # Model ranking: descending priority score, tie-break by smaller LOC
    order_model = np.lexsort((e, -s))
    rec_b, area_m, pci_b = curve_stats(order_model)

    # Optimal oracle ranking: defective modules first, smallest LOC first
    order_opt = np.lexsort((e, -y))
    _, area_opt, _ = curve_stats(order_opt)

    # Worst ranking: non-defective modules first, largest LOC first
    order_worst = np.lexsort((-e, y))
    _, area_worst, _ = curve_stats(order_worst)

    denom = area_opt - area_worst
    popt = 1.0 - (area_opt - area_m) / denom if denom > 1e-12 else 0.0
    return rec_b, float(np.clip(popt, 0.0, 1.0)), pci_b


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ranking_score: np.ndarray,
    loc: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute complete metric dictionary for a single test fold or shift split."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (p >= threshold).astype(int)

    acc = float(accuracy_score(y, y_pred))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y, y_pred)) if len(np.unique(y)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    pr_auc = float(average_precision_score(y, p)) if y.sum() > 0 else 0.0
    brier = float(brier_score_loss(y, p))
    ece = expected_calibration_error(y, p, n_bins=10)
    rec20, popt20, pci20 = effort_aware_metrics(y, ranking_score, loc, budget=0.20)

    tp = int(((y == 1) & (y_pred == 1)).sum())
    fp = int(((y == 0) & (y_pred == 1)).sum())
    fn = int(((y == 1) & (y_pred == 0)).sum())
    tn = int(((y == 0) & (y_pred == 0)).sum())
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))

    return {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "mcc": mcc,
        "brier": brier,
        "ece": ece,
        "recall_at_20loc": rec20,
        "popt20": popt20,
        "pci20": pci20,
        "fpr": fpr,
        "fnr": fnr,
    }
