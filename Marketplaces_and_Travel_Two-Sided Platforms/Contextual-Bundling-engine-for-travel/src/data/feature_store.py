"""Feature store: tier-pooled sparse telemetry, cyclical seasonal encodings, shared context schema."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import FEATURES, HUB_LIST, INDUSTRIES, POLICIES, SIZES
from src.data.pricing_rules import trip_value

EMB_DIM = 32
HUB_PEAK = {"NYC": 6, "LON": 7, "SFO": 9, "SIN": 12, "DXB": 1, "PAR": 5, "TYO": 4, "CHI": 7}


def _tables() -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    t = {
        "city": rng.normal(size=(len(HUB_LIST), EMB_DIM)),
        "cat": rng.normal(size=(6, EMB_DIM)),
        "lux": rng.normal(size=EMB_DIM),
        "size": rng.normal(size=(3, EMB_DIM)),
        "ind": rng.normal(size=(len(INDUSTRIES), EMB_DIM)),
        "vtype": rng.normal(size=(3, EMB_DIM)),
        "price": rng.normal(size=EMB_DIM),
    }
    return t


_T = _tables()


def _norm(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def hotel_vectors(city, star, price_z, noise):
    v = 0.9 * _T["city"][city] + 0.7 * np.outer((star - 3.5) / 1.5, _T["lux"]) + 0.3 * np.outer(price_z, _T["price"]) \
        + 0.3 * _T["vtype"][0] + 0.35 * noise
    return _norm(v)


def flight_vectors(dest_city, cabin, price_z, noise):
    v = 0.9 * _T["city"][dest_city] + 0.7 * np.outer(cabin - 0.5, _T["lux"]) + 0.3 * np.outer(price_z, _T["price"]) \
        + 0.3 * _T["vtype"][1] + 0.35 * noise
    return _norm(v)


def activity_vectors(city, category, price_z, noise):
    v = 0.8 * _T["city"][city] + 0.8 * _T["cat"][category] + 0.3 * np.outer(price_z, _T["price"]) \
        + 0.3 * _T["vtype"][2] + 0.35 * noise
    return _norm(v)


def query_vectors(dest_idx, size_idx, pol_idx, ind_idx) -> np.ndarray:
    v = 0.9 * _T["city"][dest_idx] + 0.4 * _T["size"][size_idx] + 0.3 * _T["ind"][ind_idx] \
        + 0.5 * np.outer(np.asarray(pol_idx) - 1.0, _T["lux"]) * 1.4
    return _norm(v)


def season_index(dest_idx, month):
    peak = np.array([HUB_PEAK[h] for h in HUB_LIST])[np.asarray(dest_idx)]
    return 1.0 + 0.3 * np.cos(2 * np.pi * (np.asarray(month) - peak) / 12.0)


class FeatureStore:
    """Fits tier-level pools for sparse-telemetry shrinkage and a context scaler."""

    SHRINK_K = 5.0

    def __init__(self):
        self.pooled: Dict[str, Dict[str, float]] = {}
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.columns: List[str] = []

    # ---- fitting ---------------------------------------------------------------------
    def fit(self, accounts: pd.DataFrame) -> "FeatureStore":
        for size, g in accounts.groupby("company_size"):
            n = g["telemetry_sessions"].sum() + 1e-9
            self.pooled[size] = {
                "attach": float((g["observed_attach_rate"] * g["telemetry_sessions"]).sum() / n),
                "conv": float((g["observed_conv_rate"] * g["telemetry_sessions"]).sum() / n),
            }
        self.columns = list(self.context_frame(self._probe(accounts)).columns)
        return self

    def fit_scaler(self, X: np.ndarray) -> "FeatureStore":
        self.mean = X.mean(0).astype(np.float32)
        self.std = (X.std(0) + 1e-6).astype(np.float32)
        return self

    @staticmethod
    def _probe(accounts: pd.DataFrame) -> pd.DataFrame:
        df = accounts.head(5).copy()
        df["destination"], df["duration"], df["party"] = "LON", 3, 2
        df["month"], df["dow"], df["lead_days"] = 3, 1, 14
        return df

    # ---- context ---------------------------------------------------------------------
    def context_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """df must hold account columns + destination, duration, party, month, dow, lead_days."""
        out = {}
        size_idx = df["company_size"].map({s: i for i, s in enumerate(SIZES)}).to_numpy()
        pol_idx = df["policy_tier"].map({s: i for i, s in enumerate(POLICIES)}).to_numpy()
        ind_idx = df["industry"].map({s: i for i, s in enumerate(INDUSTRIES)}).to_numpy()
        for i, s in enumerate(SIZES):
            out[f"size_{s}"] = (size_idx == i).astype(np.float32)
        for i, s in enumerate(POLICIES):
            out[f"policy_{s}"] = (pol_idx == i).astype(np.float32)
        for i, s in enumerate(INDUSTRIES):
            out[f"ind_{s}"] = (ind_idx == i).astype(np.float32)
        quarterly = df["quarterly_budget_usd"].to_numpy(float)
        remaining = df["remaining_budget_usd"].to_numpy(float)
        out["log_budget"] = np.log10(quarterly + 1.0)
        out["remaining_ratio"] = remaining / (quarterly + 1e-9)
        out["hist_ndr"] = df["historical_ndr"].to_numpy(float)
        mask = df["adopted_mask"].to_numpy(int)
        for j, f in enumerate(FEATURES):
            out[f"has_{f}"] = ((mask >> j) & 1).astype(np.float32)
        n_adopt = sum(out[f"has_{f}"] for f in FEATURES)
        out["n_adopted"] = n_adopt
        out["feature_gap"] = (4 - n_adopt) / 4.0
        out["sparsity"] = df["telemetry_sparsity_score"].to_numpy(float)
        n = df["telemetry_sessions"].to_numpy(float)
        pool_a = df["company_size"].map(lambda s: self.pooled.get(s, {"attach": 0.3})["attach"]).to_numpy(float)
        pool_c = df["company_size"].map(lambda s: self.pooled.get(s, {"conv": 0.3})["conv"]).to_numpy(float)
        k = self.SHRINK_K
        out["shrunk_attach"] = (n * df["observed_attach_rate"].to_numpy(float) + k * pool_a) / (n + k)
        out["shrunk_conv"] = (n * df["observed_conv_rate"].to_numpy(float) + k * pool_c) / (n + k)
        out["pooled_attach"] = pool_a
        # trip
        dur = df["duration"].to_numpy(float)
        party = df["party"].to_numpy(float)
        month = df["month"].to_numpy(float)
        dow = df["dow"].to_numpy(float)
        dest_idx = df["destination"].map({h: i for i, h in enumerate(HUB_LIST)}).to_numpy()
        out["log_duration"] = np.log1p(dur)
        out["party"] = party / 10.0
        out["month_sin"], out["month_cos"] = np.sin(2 * math.pi * month / 12), np.cos(2 * math.pi * month / 12)
        out["dow_sin"], out["dow_cos"] = np.sin(2 * math.pi * dow / 7), np.cos(2 * math.pi * dow / 7)
        out["lead_days"] = df["lead_days"].to_numpy(float) / 90.0
        out["season_idx"] = season_index(dest_idx, month)
        tv = trip_value(dur, party) / 1000.0
        out["trip_value_k"] = tv
        out["tv_x_strict"] = tv * out["policy_Strict"]
        out["tv_x_size"] = tv * size_idx
        out["tv_x_budget_use"] = tv * 1000.0 / (remaining + 1.0)
        for i, h in enumerate(HUB_LIST):
            out[f"dest_{h}"] = (dest_idx == i).astype(np.float32)
        return pd.DataFrame(out, index=df.index).astype(np.float32)

    def context(self, df: pd.DataFrame, scale: bool = True) -> np.ndarray:
        X = self.context_frame(df).to_numpy(np.float32)
        if scale and self.mean is not None:
            X = (X - self.mean) / self.std
        return X.astype(np.float32)

    @property
    def dim(self) -> int:
        return len(self.columns)

    # ---- persistence -----------------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({
            "pooled": self.pooled, "columns": self.columns,
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist()}))

    @classmethod
    def load(cls, path: Path) -> "FeatureStore":
        d = json.loads(Path(path).read_text())
        fs = cls()
        fs.pooled, fs.columns = d["pooled"], d["columns"]
        fs.mean = None if d["mean"] is None else np.array(d["mean"], np.float32)
        fs.std = None if d["std"] is None else np.array(d["std"], np.float32)
        return fs


def query_from_frame(df: pd.DataFrame) -> np.ndarray:
    """Dense retrieval query vectors for rows holding account columns + destination."""
    size_idx = df["company_size"].map({s: i for i, s in enumerate(SIZES)}).to_numpy()
    pol_idx = df["policy_tier"].map({s: i for i, s in enumerate(POLICIES)}).to_numpy()
    ind_idx = df["industry"].map({s: i for i, s in enumerate(INDUSTRIES)}).to_numpy()
    dest_idx = df["destination"].map({h: i for i, h in enumerate(HUB_LIST)}).to_numpy()
    return query_vectors(dest_idx, size_idx, pol_idx, ind_idx)
