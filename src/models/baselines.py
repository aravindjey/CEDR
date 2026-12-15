"""Sanitized Bobade & Puri (2025) baselines, modern GBDTs, and effort-aware competitors."""
from __future__ import annotations

import warnings
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features.transforms import SignedLog1pTransformer

warnings.filterwarnings("ignore")


class UniformWrapper:
    """Unified interface exposing fit(X, y, loc), predict_proba(X), predict_ranking_score(X, loc), threshold_."""

    def __init__(self, estimator: object, ranking_mode: str = "prob", threshold: float = 0.5) -> None:
        self.estimator = estimator
        self.ranking_mode = ranking_mode  # 'prob', 'density', 'inv_loc', 'cbs_plus'
        self.threshold_ = threshold

    def fit(self, X: np.ndarray, y: np.ndarray, loc: np.ndarray) -> "UniformWrapper":
        if self.estimator is not None:
            self.estimator.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            return np.full(len(X), 0.5, dtype=float)
        if hasattr(self.estimator, "predict_proba"):
            return np.clip(self.estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        return self.estimator.predict(X).astype(float)

    def predict_ranking_score(self, X: np.ndarray, loc: np.ndarray) -> np.ndarray:
        e = np.maximum(np.asarray(loc, dtype=float), 1.0)
        if self.ranking_mode == "inv_loc":
            return 1.0 / e
        p = self.predict_proba(X)
        if self.ranking_mode == "density":
            return p / e
        if self.ranking_mode == "cbs_plus":
            # Huang et al. (2018) CBS+: prioritize predicted defective modules sorted by 1/LOC,
            # followed by predicted clean modules sorted by 1/LOC
            pred_pos = (p >= 0.5).astype(float)
            return pred_pos * 1e6 + (1.0 / e)
        return p


def build_all_competitors(seed: int) -> dict[str, UniformWrapper]:
    """Build sanitized Bobade & Puri baselines, modern GBDTs, and effort-aware competitors."""
    def pipe(clf: object, log_tx: bool = False) -> Pipeline:
        steps = [("imp", SimpleImputer(strategy="median"))]
        if log_tx:
            steps.append(("log1p", SignedLog1pTransformer()))
        steps.append(("sc", StandardScaler()))
        steps.append(("clf", clf))
        return Pipeline(steps)

    def make_hgb() -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=10, l2_regularization=1.0, random_state=seed,
        )

    def make_gb() -> GradientBoostingClassifier:
        return GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3,
            subsample=0.8, min_samples_leaf=8, random_state=seed,
        )

    return {
        # Sanitized Bobade & Puri (2025) baselines
        "ZeroR": UniformWrapper(pipe(DummyClassifier(strategy="most_frequent")), ranking_mode="prob"),
        "NaiveBayes": UniformWrapper(pipe(GaussianNB()), ranking_mode="prob"),
        "J48_DecisionTree": UniformWrapper(
            pipe(DecisionTreeClassifier(criterion="entropy", ccp_alpha=0.005, random_state=seed)),
            ranking_mode="prob",
        ),
        "LogisticRegression": UniformWrapper(
            pipe(LogisticRegression(max_iter=1000, random_state=seed)),
            ranking_mode="prob",
        ),
        "RandomForest": UniformWrapper(
            pipe(RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)),
            ranking_mode="prob",
        ),
        # Modern GBDT baselines (effort-blind)
        "HistGBDT": UniformWrapper(pipe(make_hgb(), log_tx=True), ranking_mode="prob"),
        "ExactGBDT": UniformWrapper(pipe(make_gb(), log_tx=True), ranking_mode="prob"),
        # Strong Unsupervised & Literature Effort-Aware Baselines (Yang 2016, Huang 2018)
        "Unsup_InvLOC": UniformWrapper(None, ranking_mode="inv_loc"),
        "CBS_Plus": UniformWrapper(
            pipe(LogisticRegression(max_iter=1000, random_state=seed), log_tx=True),
            ranking_mode="cbs_plus",
        ),
        # Fairly Effort-Adapted Modern GBDTs (same p/LOC effort information)
        "HistGBDT_Density": UniformWrapper(pipe(make_hgb(), log_tx=True), ranking_mode="density"),
        "ExactGBDT_Density": UniformWrapper(pipe(make_gb(), log_tx=True), ranking_mode="density"),
    }
