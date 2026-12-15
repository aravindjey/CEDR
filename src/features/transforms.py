"""Leakage-free tabular feature transforms for skewed static code metrics."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """Monotone signed log1p transform: sign(x) * log1p(|x|) for heavy-tailed code metrics."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SignedLog1pTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.sign(arr) * np.log1p(np.abs(arr))
