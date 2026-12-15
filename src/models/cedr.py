"""CEDR: Calibrated Effort-Aware Defect Density Ranker.

All preprocessing, ensemble meta-weights, probability calibration, effort-elasticity
exponent alpha*, and classification threshold tau* are learned strictly inside training
data via nested out-of-fold cross-validation (zero test leakage).
"""
from __future__ import annotations

import time
import warnings
import numpy as np
from scipy.special import logit
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import effort_aware_metrics
from src.features.transforms import SignedLog1pTransformer

warnings.filterwarnings("ignore")


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)


class CEDRModel:
    """Calibrated Effort-Aware Defect Density Ranker (CEDR)."""

    ALPHA_GRID = (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50)

    def __init__(
        self,
        seed: int = 42,
        inner_splits: int = 5,
        use_calibration: bool = True,
        fixed_alpha: float | None = None,
        use_log_transform: bool = True,
        single_base: str | None = None,
        tune_threshold: bool = True,
        effort_budget: float = 0.20,
    ) -> None:
        self.seed = seed
        self.inner_splits = inner_splits
        self.use_calibration = use_calibration
        self.fixed_alpha = fixed_alpha
        self.use_log_transform = use_log_transform
        self.single_base = single_base
        self.tune_threshold = tune_threshold
        self.effort_budget = effort_budget

        # Learned attributes (strictly from training data)
        self.base_models_: dict[str, Pipeline] = {}
        self.meta_combiner_: LogisticRegression | None = None
        self.calibrator_type_: str = "none"
        self.calibrator_: object | None = None
        self.alpha_: float = 1.0 if fixed_alpha is None else float(fixed_alpha)
        self.threshold_: float = 0.5
        self.timing_sec_: dict[str, float] = {}

    def _make_preprocessor(self) -> list[tuple[str, object]]:
        steps: list[tuple[str, object]] = [("imp", SimpleImputer(strategy="median"))]
        if self.use_log_transform:
            steps.append(("log1p", SignedLog1pTransformer()))
        steps.append(("sc", StandardScaler()))
        return steps

    def _build_base_specs(self) -> dict[str, Pipeline]:
        hgb_clf = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=self.seed,
        )
        gb_clf = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            min_samples_leaf=8,
            random_state=self.seed,
        )
        lr_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=self.seed)

        all_specs = {
            "hgb": Pipeline(self._make_preprocessor() + [("clf", hgb_clf)]),
            "gb": Pipeline(self._make_preprocessor() + [("clf", gb_clf)]),
            "lr": Pipeline(self._make_preprocessor() + [("clf", lr_clf)]),
        }
        if self.single_base is not None:
            if self.single_base not in all_specs:
                raise ValueError(f"Unknown single_base: {self.single_base}")
            return {self.single_base: all_specs[self.single_base]}
        return all_specs

    def fit(self, X: np.ndarray, y: np.ndarray, loc: np.ndarray) -> "CEDRModel":
        t0 = time.perf_counter()
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        loc_arr = np.maximum(np.asarray(loc, dtype=float), 1.0)

        n_pos = int(y_arr.sum())
        n_neg = int(len(y_arr) - n_pos)
        n_splits = max(2, min(self.inner_splits, n_pos, n_neg))

        base_names = list(self._build_base_specs().keys())
        oof_probs = np.zeros((len(y_arr), len(base_names)), dtype=float)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        for tr_i, va_i in skf.split(X_arr, y_arr):
            specs = self._build_base_specs()
            for j, name in enumerate(base_names):
                est = specs[name]
                est.fit(X_arr[tr_i], y_arr[tr_i])
                oof_probs[va_i, j] = est.predict_proba(X_arr[va_i])[:, 1]

        t_oof = time.perf_counter()

        # Fit final base models on full training split
        self.base_models_ = self._build_base_specs()
        for name, est in self.base_models_.items():
            est.fit(X_arr, y_arr)

        t_base = time.perf_counter()

        # Combine OOF probabilities in log-odds space
        oof_logits = logit(_clip_prob(oof_probs))
        if len(base_names) > 1:
            meta = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
            meta.fit(oof_logits, y_arr)
            if np.any(meta.coef_ < 0):
                self.meta_combiner_ = None
                oof_raw = oof_probs.mean(axis=1)
            else:
                self.meta_combiner_ = meta
                oof_raw = meta.predict_proba(oof_logits)[:, 1]
        else:
            self.meta_combiner_ = None
            oof_raw = oof_probs[:, 0]

        # Post-hoc probability calibration (strictly selected on inner OOF via cross-fitted Brier)
        if self.use_calibration and len(np.unique(y_arr)) > 1:
            cal_skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed + 101)
            oof_platt = np.zeros_like(oof_raw)
            oof_iso = np.zeros_like(oof_raw)
            raw_logit = logit(_clip_prob(oof_raw)).reshape(-1, 1)

            for tr_i, va_i in cal_skf.split(X_arr, y_arr):
                pl = LogisticRegression(C=1e6, max_iter=500)
                pl.fit(raw_logit[tr_i], y_arr[tr_i])
                oof_platt[va_i] = pl.predict_proba(raw_logit[va_i])[:, 1]

                iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
                iso.fit(oof_raw[tr_i], y_arr[tr_i])
                oof_iso[va_i] = iso.predict(oof_raw[va_i])

            b_raw = brier_score_loss(y_arr, _clip_prob(oof_raw))
            b_platt = brier_score_loss(y_arr, _clip_prob(oof_platt))
            b_iso = brier_score_loss(y_arr, _clip_prob(oof_iso))

            best_b = min(b_raw, b_platt, b_iso)
            if best_b == b_platt and b_platt < b_raw - 1e-5:
                self.calibrator_type_ = "platt"
                pl_full = LogisticRegression(C=1e6, max_iter=500)
                pl_full.fit(raw_logit, y_arr)
                self.calibrator_ = pl_full
                oof_cal = oof_platt
            elif best_b == b_iso and b_iso < b_raw - 1e-5:
                self.calibrator_type_ = "isotonic"
                iso_full = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
                iso_full.fit(oof_raw, y_arr)
                self.calibrator_ = iso_full
                oof_cal = oof_iso
            else:
                self.calibrator_type_ = "identity"
                self.calibrator_ = None
                oof_cal = oof_raw
        else:
            self.calibrator_type_ = "none"
            self.calibrator_ = None
            oof_cal = oof_raw

        # Tune effort-elasticity exponent alpha* strictly on inner OOF Popt20
        if self.fixed_alpha is not None:
            self.alpha_ = float(self.fixed_alpha)
        else:
            best_alpha = 1.0
            best_obj = -1.0
            for alpha in self.ALPHA_GRID:
                density = _clip_prob(oof_cal) / np.power(loc_arr, alpha)
                _, popt, _ = effort_aware_metrics(y_arr, density, loc_arr, budget=self.effort_budget)
                obj = popt - 1e-4 * abs(alpha - 1.0)
                if obj > best_obj:
                    best_obj = obj
                    best_alpha = alpha
            self.alpha_ = float(best_alpha)

        # Tune binary MCC threshold tau* strictly on inner OOF calibrated probabilities
        if self.tune_threshold:
            best_tau = 0.5
            best_mcc = -2.0
            for tau in np.linspace(0.10, 0.90, 33):
                yp = (oof_cal >= tau).astype(int)
                if len(np.unique(yp)) < 2:
                    continue
                m = float(matthews_corrcoef(y_arr, yp))
                if m > best_mcc:
                    best_mcc = m
                    best_tau = float(tau)
            self.threshold_ = best_tau
        else:
            self.threshold_ = 0.5

        t_end = time.perf_counter()
        self.timing_sec_ = {
            "oof_sec": t_oof - t0,
            "base_fit_sec": t_base - t_oof,
            "cal_and_alpha_sec": t_end - t_base,
            "total_fit_sec": t_end - t0,
        }
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        base_probs = np.column_stack(
            [est.predict_proba(X_arr)[:, 1] for est in self.base_models_.values()]
        )
        if self.meta_combiner_ is not None:
            raw = self.meta_combiner_.predict_proba(logit(_clip_prob(base_probs)))[:, 1]
        else:
            raw = base_probs.mean(axis=1)

        if self.calibrator_type_ == "platt" and self.calibrator_ is not None:
            cal = self.calibrator_.predict_proba(logit(_clip_prob(raw)).reshape(-1, 1))[:, 1]
        elif self.calibrator_type_ == "isotonic" and self.calibrator_ is not None:
            cal = self.calibrator_.predict(raw)
        else:
            cal = raw
        return _clip_prob(cal)

    def predict_ranking_score(self, X: np.ndarray, loc: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        e = np.maximum(np.asarray(loc, dtype=float), 1.0)
        return p / np.power(e, self.alpha_)
