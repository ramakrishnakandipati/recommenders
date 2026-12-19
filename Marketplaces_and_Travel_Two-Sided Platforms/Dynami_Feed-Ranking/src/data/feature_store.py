"""Real-time demand + supply + unit-economics feature builder (numpy; moved to GPU by the models)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import out_dir
from src.utils.h3_geo import eta_minutes, haversine_km, surge_multiplier

CATEGORIES = ["hotel", "boutique_stay", "experience", "restaurant", "cafe", "delivery_kitchen"]
STAY_CATS = {0, 1, 2}  # destination-filtered (metro); the rest are proximity-filtered (H3 k-ring)
TIERS = ["budget", "mid", "luxury"]
METRO_NAMES = ["Miami", "New York", "Austin", "San Francisco"]
TIER_PREF_Z = np.array([-1.0, 0.0, 1.0])

# ranker feature layout --------------------------------------------------
USER_CAT_COLS = ["tier", "pref1", "pref2", "metro"]
LIST_CAT_COLS = ["cat_idx", "metro_idx", "price_tier"]
CAT_CARD = [3, len(CATEGORIES), len(CATEGORIES), 4, len(CATEGORIES), 4, 3]  # tier,pref1,pref2,metro | cat,metro,ptier
NUM_NAMES = [
    "u_log_gmv", "u_repeat", "u_price_sens",
    "l_price_z", "l_take", "l_sub_frac", "l_ful_frac", "l_log_inv", "l_log_hrs", "l_distressed",
    "l_accept", "l_cancel", "l_cold", "l_log_hist", "l_share", "l_img_q",
    "x_m1", "x_m2", "x_tier_match", "x_price_gap",
    "c_hsin", "c_hcos", "c_lead", "c_dist", "c_eta", "c_surge", "c_weekend",
]


def compute_pair_raw(U: pd.DataFrame, L: pd.DataFrame, u_idx: np.ndarray, l_idx: np.ndarray, hour, lead_days, weekend,
                     cur_lat=None, cur_lon=None) -> Dict[str, np.ndarray]:
    """Raw (un-normalised) pair/context quantities shared by the data generator (truth) and serving."""
    u_idx, l_idx = np.asarray(u_idx), np.asarray(l_idx)
    n = len(l_idx)
    hour = np.broadcast_to(np.asarray(hour, dtype=float), (n,))
    lead = np.broadcast_to(np.asarray(lead_days, dtype=float), (n,))
    wk = np.broadcast_to(np.asarray(weekend, dtype=float), (n,))
    clat = U["lat"].to_numpy()[u_idx] if cur_lat is None else np.broadcast_to(np.asarray(cur_lat, float), (n,))
    clon = U["lon"].to_numpy()[u_idx] if cur_lon is None else np.broadcast_to(np.asarray(cur_lon, float), (n,))
    dist = haversine_km(clat, clon, L["lat"].to_numpy()[l_idx], L["lon"].to_numpy()[l_idx])
    load = L["load"].to_numpy()[l_idx]
    cat = L["cat_idx"].to_numpy()[l_idx]
    return {
        "dist_km": dist,
        "m1": (cat == U["pref1"].to_numpy()[u_idx]).astype(float),
        "m2": (cat == U["pref2"].to_numpy()[u_idx]).astype(float),
        "tier_match": (L["price_tier"].to_numpy()[l_idx] == U["tier"].to_numpy()[u_idx]).astype(float),
        "price_gap": np.abs(L["price_z"].to_numpy()[l_idx] - TIER_PREF_Z[U["tier"].to_numpy()[u_idx]]),
        "surge": surge_multiplier(hour, load),
        "eta": eta_minutes(dist, hour, load),
        "hour": hour, "lead_days": lead, "weekend": wk,
    }


@dataclass
class SupplyState:
    """Mutable real-time supply signals (inventory, hours to expiry, trailing impression share)."""
    inventory: np.ndarray
    hours_to_expiry: np.ndarray
    trailing_share: np.ndarray

    def copy(self) -> "SupplyState":
        return SupplyState(self.inventory.copy(), self.hours_to_expiry.copy(), self.trailing_share.copy())


class FeatureStore:
    """Holds users/listings tables + builds model inputs. Normalisation stats persisted to outputs/data/."""

    def __init__(self, users: pd.DataFrame, listings: pd.DataFrame, stats: Optional[dict] = None) -> None:
        self.U, self.L = users.reset_index(drop=True), listings.reset_index(drop=True)
        self.stats = stats or self._fit_stats()
        self.supply0 = SupplyState(
            self.L["inventory"].to_numpy(float), self.L["hours_to_expiry"].to_numpy(float),
            (self.L["hist_impressions"] / max(1, self.L["hist_impressions"].sum())).to_numpy(float),
        )

    @classmethod
    def load(cls, data_dir: Optional[Path] = None) -> "FeatureStore":
        d = data_dir or out_dir("data")
        stats = json.loads((d / "feature_stats.json").read_text()) if (d / "feature_stats.json").exists() else None
        return cls(pd.read_parquet(d / "users.parquet"), pd.read_parquet(d / "listings.parquet"), stats)

    def _fit_stats(self) -> dict:
        raw = self._raw_numeric_all()
        return {"mean": raw.mean(0).tolist(), "std": (raw.std(0) + 1e-6).tolist()}

    def save_stats(self, d: Path) -> None:
        (d / "feature_stats.json").write_text(json.dumps(self.stats))

    # ---- numeric blocks -------------------------------------------------
    def _user_num(self, u: np.ndarray) -> np.ndarray:
        U = self.U
        return np.stack([np.log1p(U["hist_gmv"].to_numpy()[u]), U["repeat_prop"].to_numpy()[u], U["price_sens"].to_numpy()[u]], 1)

    def _list_num(self, l: np.ndarray, s: SupplyState) -> np.ndarray:
        L = self.L
        inv, hrs = s.inventory[l], s.hours_to_expiry[l]
        return np.stack([
            L["price_z"].to_numpy()[l], L["take_rate"].to_numpy()[l], L["sub_frac"].to_numpy()[l], L["ful_frac"].to_numpy()[l],
            np.log1p(inv), np.log1p(np.clip(hrs, 0, 400)), ((hrs < 48) & (inv > 0)).astype(float),
            L["accept_rate"].to_numpy()[l], L["cancel_rate"].to_numpy()[l], L["is_cold"].to_numpy()[l].astype(float),
            np.log1p(L["hist_impressions"].to_numpy()[l]), s.trailing_share[l] * 100.0, L["img_quality"].to_numpy()[l],
        ], 1)

    @staticmethod
    def _pair_num(raw: Dict[str, np.ndarray]) -> np.ndarray:
        h = raw["hour"] / 24.0 * 2 * np.pi
        return np.stack([
            raw["m1"], raw["m2"], raw["tier_match"], raw["price_gap"],
            np.sin(h), np.cos(h), np.log1p(raw["lead_days"]), raw["dist_km"], raw["eta"] / 60.0, raw["surge"], raw["weekend"],
        ], 1)

    def _raw_numeric(self, u, l, raw, s) -> np.ndarray:
        return np.concatenate([self._user_num(u), self._list_num(l, s), self._pair_num(raw)], 1)

    def _raw_numeric_all(self) -> np.ndarray:
        rng = np.random.default_rng(0)
        n = 4000
        u = rng.integers(0, len(self.U), n)
        l = rng.integers(0, len(self.L), n)
        raw = compute_pair_raw(self.U, self.L, u, l, rng.uniform(8, 23, n), rng.exponential(7, n), rng.integers(0, 2, n))
        return self._raw_numeric(u, l, raw, self.supply0 if hasattr(self, "supply0") else self._tmp_supply())

    def _tmp_supply(self) -> SupplyState:
        L = self.L
        return SupplyState(L["inventory"].to_numpy(float), L["hours_to_expiry"].to_numpy(float), (L["hist_impressions"] / max(1, L["hist_impressions"].sum())).to_numpy(float))

    # ---- public builders ----------------------------------------------------
    def ranker_inputs(self, u: np.ndarray, l: np.ndarray, raw: Dict[str, np.ndarray], supply: Optional[SupplyState] = None) -> Tuple[np.ndarray, np.ndarray]:
        s = supply or self.supply0
        num = self._raw_numeric(u, l, raw, s)
        num = ((num - np.asarray(self.stats["mean"])) / np.asarray(self.stats["std"])).astype(np.float32)
        cat = np.stack([self.U["tier"].to_numpy()[u], self.U["pref1"].to_numpy()[u], self.U["pref2"].to_numpy()[u], self.U["metro_idx"].to_numpy()[u],
                        self.L["cat_idx"].to_numpy()[l], self.L["metro_idx"].to_numpy()[l], self.L["price_tier"].to_numpy()[l]], 1).astype(np.int64)
        return num, cat

    def user_tower_inputs(self, u: np.ndarray, hour, lead_days, weekend) -> Tuple[np.ndarray, np.ndarray]:
        """User + context tower: user numerics, cats, and time context (no listing info)."""
        n = len(u)
        hour = np.broadcast_to(np.asarray(hour, float), (n,))
        h = hour / 24.0 * 2 * np.pi
        num = np.concatenate([self._user_num(u), np.stack([np.sin(h), np.cos(h), np.log1p(np.broadcast_to(np.asarray(lead_days, float), (n,))), np.broadcast_to(np.asarray(weekend, float), (n,))], 1)], 1)
        m, sd = np.asarray(self.stats["mean"][:3]), np.asarray(self.stats["std"][:3])
        num[:, :3] = (num[:, :3] - m) / sd
        cat = np.stack([self.U["tier"].to_numpy()[u], self.U["pref1"].to_numpy()[u], self.U["pref2"].to_numpy()[u], self.U["metro_idx"].to_numpy()[u], u], 1).astype(np.int64)
        return num.astype(np.float32), cat

    def listing_tower_inputs(self, l: np.ndarray, supply: Optional[SupplyState] = None) -> Tuple[np.ndarray, np.ndarray]:
        s = supply or self.supply0
        num = self._list_num(l, s)
        m, sd = np.asarray(self.stats["mean"][3:3 + num.shape[1]]), np.asarray(self.stats["std"][3:3 + num.shape[1]])
        num = ((num - m) / sd).astype(np.float32)
        cat = np.stack([self.L["cat_idx"].to_numpy()[l], self.L["metro_idx"].to_numpy()[l], self.L["price_tier"].to_numpy()[l], l], 1).astype(np.int64)
        return num, cat

    @property
    def n_ranker_num(self) -> int:
        return len(NUM_NAMES)
