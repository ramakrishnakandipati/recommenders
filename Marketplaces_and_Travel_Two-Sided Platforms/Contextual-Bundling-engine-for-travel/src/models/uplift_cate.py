"""Stage 3a: causal uplift. CausalForestDML (EconML) with GPU XGBoost nuisance models.

Treatment T = receives a bundle offer (arm > 0) vs. unbundled control. Outcomes: 90-day NDR lift and
new-feature adoption. tau(x) <= 0 on the composite value marks a "Sure Thing": suppress the discount.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from config.settings import get_settings, resolve_device, xgb_params

EFFECT_COLS = ["hist_ndr", "size_SMB", "size_Mid-Market", "size_Enterprise", "policy_Strict", "remaining_ratio",
               "n_adopted", "sparsity", "shrunk_attach", "party", "log_duration", "trip_value_k", "lead_days"]


class UpliftModel:
    def __init__(self, columns: list, device: Optional[str] = None, n_estimators: int = 200, max_rows: int = 30000):
        self.columns = list(columns)
        self.device = device or resolve_device()
        self.n_estimators, self.max_rows = n_estimators, max_rows
        self.x_idx = [self.columns.index(c) for c in EFFECT_COLS]
        self.w_idx = [i for i in range(len(self.columns)) if i not in self.x_idx]
        self.est: Dict[str, object] = {}
        self.backend = "CausalForestDML"
        self.thr_persuadable = 0.0
        self.w_ndr = get_settings().w_ndr
        self.w_adopt = get_settings().w_adopt

    def _split(self, X: np.ndarray):
        return X[:, self.x_idx], X[:, self.w_idx]

    def _make(self):
        from econml.dml import CausalForestDML
        p = xgb_params(self.device)
        my = xgb.XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, subsample=0.8, **p)
        mt = xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.8, **p)
        return CausalForestDML(model_y=my, model_t=mt, discrete_treatment=True, n_estimators=self.n_estimators,
                               min_samples_leaf=40, max_depth=12, cv=2, random_state=0, n_jobs=-1)

    def _make_fallback(self):
        from econml.dml import LinearDML
        from sklearn.preprocessing import PolynomialFeatures
        p = xgb_params(self.device)
        return LinearDML(model_y=xgb.XGBRegressor(n_estimators=120, max_depth=4, **p),
                         model_t=xgb.XGBClassifier(n_estimators=120, max_depth=3, **p), discrete_treatment=True,
                         featurizer=PolynomialFeatures(2, include_bias=False), cv=2, random_state=0)

    def fit(self, X_raw: np.ndarray, T: np.ndarray, y_ndr: np.ndarray, y_adopt: np.ndarray) -> Dict[str, object]:
        rng = np.random.default_rng(0)
        if len(X_raw) > self.max_rows:
            sel = rng.choice(len(X_raw), self.max_rows, replace=False)
            X_raw, T, y_ndr, y_adopt = X_raw[sel], T[sel], y_ndr[sel], y_adopt[sel]
        X, W = self._split(X_raw)
        for name, y in (("ndr", y_ndr), ("adopt", y_adopt)):
            try:
                est = self._make()
                est.fit(y, T, X=X, W=W)
            except Exception as e:  # robust fallback to a parametric R-learner style DML
                self.backend = f"LinearDML(fallback: {type(e).__name__})"
                est = self._make_fallback()
                est.fit(y, T, X=X, W=W)
            self.est[name] = est
        tv = self.predict(X_raw)["value"]
        pos = tv[tv > 0]
        self.thr_persuadable = float(np.quantile(pos, 0.5)) if len(pos) else 0.0
        return {"backend": self.backend, "n_train": int(len(X_raw)), "thr_persuadable": self.thr_persuadable}

    def predict(self, X_raw: np.ndarray, interval: bool = False) -> Dict[str, np.ndarray]:
        X, _ = self._split(X_raw)
        tn = np.asarray(self.est["ndr"].effect(X)).reshape(-1)
        ta = np.asarray(self.est["adopt"].effect(X)).reshape(-1)
        out = {"tau_ndr": tn, "tau_adopt": ta, "value": self.w_ndr * tn + self.w_adopt * ta}
        if interval:
            lo, hi = self.est["ndr"].effect_interval(X, alpha=0.1)
            out["tau_ndr_lo"], out["tau_ndr_hi"] = np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1)
        return out

    def segment(self, value: np.ndarray) -> np.ndarray:
        return np.where(value <= 0, "Sure Thing", np.where(value > self.thr_persuadable, "Persuadable", "Lukewarm"))

    def save(self, path: Path) -> None:
        joblib.dump({"est": self.est, "columns": self.columns, "backend": self.backend,
                     "thr": self.thr_persuadable}, path)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "UpliftModel":
        d = joblib.load(path)
        m = cls(d["columns"], device)
        m.est, m.backend, m.thr_persuadable = d["est"], d["backend"], d["thr"]
        return m
