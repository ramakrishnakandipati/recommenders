"""Probability calibrators (kept in their own module so pickles resolve regardless of entry point)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Logistic (Platt) calibration on the logit of the raw probability; stable with few positives."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=10.0)

    @staticmethod
    def _z(p):
        p = np.clip(p, 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p))[:, None]

    def fit(self, p, y):
        self.lr.fit(self._z(p), y); return self

    def predict(self, p):
        return self.lr.predict_proba(self._z(p))[:, 1]
