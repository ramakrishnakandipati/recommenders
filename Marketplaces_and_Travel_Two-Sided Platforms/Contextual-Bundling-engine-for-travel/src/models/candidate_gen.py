"""Stage 1: constraint-driven GPU candidate generation.

1. Hard constraints as GPU boolean masks (destination/origin, party-size capacity, trip duration, corporate policy).
2. Dense retrieval signal: batched cosine similarity between account/destination query vector and item vectors
   (torch matmul on GPU; FAISS-GPU is used instead only if importable and requested).
3. XGBoost (GPU hist) per-vertical affinity models -> top M_h=12 / M_f=10 / M_a=10.
4. Batched Cartesian product (<=1,200 bundles) with bundle-level budget / policy / margin-floor masks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from config.settings import HUB_LIST, MARGIN_FLOOR, TOP_M, VERTICALS, get_settings, resolve_device, xgb_params
from src.data.catalog import Catalog, HUB_IDX
from src.data.feature_store import FeatureStore, query_vectors
from src.data.pricing_rules import POLICY_CAPS, bundle_totals, margin_after_discount

xgb.set_config(verbosity=0)
SIZE_IDX = {"SMB": 0, "Mid-Market": 1, "Enterprise": 2}
POL_IDX = {"Strict": 0, "Standard": 1, "Flex": 2}


@dataclass
class Candidates:
    h: torch.Tensor
    f: torch.Tensor
    a: torch.Tensor
    retail: torch.Tensor
    supplier: torch.Tensor
    affinity: torch.Tensor           # [C,3] standalone XGB scores
    policy_ok: torch.Tensor
    budget_ok: torch.Tensor
    stats: Dict[str, object] = field(default_factory=dict)

    def __len__(self):
        return int(self.h.shape[0])


def sessions_context_frame(sessions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    m = sessions.merge(accounts, on="account_id", how="left")
    return m


class CandidateGenerator:
    def __init__(self, catalog: Catalog, store: FeatureStore, device: Optional[str] = None):
        self.cat = catalog
        self.store = store
        self.device = device or resolve_device()
        self.models: Dict[str, xgb.XGBClassifier] = {}
        self.backend = "torch-cosine"
        try:  # optional FAISS-GPU path (Linux); torch batched cosine is the portable default
            import faiss  # noqa: F401
            self.backend = "faiss+torch-cosine"
        except Exception:
            pass

    # ------------------------------------------------------------------ training
    def _feature_matrix(self, v: str, ctx: np.ndarray, idx: np.ndarray, month: np.ndarray, qvec: np.ndarray) -> np.ndarray:
        it = torch.as_tensor(idx, device=self.device)
        mo = torch.as_tensor(month, dtype=torch.float32, device=self.device)
        feats = self.cat.item_feats(v, it, mo)
        cos = (self.cat.t[v]["vec"][it] * torch.as_tensor(qvec, device=self.device)).sum(1, keepdim=True)
        return np.concatenate([ctx, feats.cpu().numpy(), cos.cpu().numpy()], 1)

    def train(self, sessions: pd.DataFrame, accounts: pd.DataFrame, ctx: np.ndarray, qvec: np.ndarray,
              n_estimators: int = 250) -> Dict[str, float]:
        rng = np.random.default_rng(0)
        tr = rng.random(len(sessions)) < 0.8
        y = sessions.booked.values
        month = sessions.month.values
        metrics = {}
        for v in VERTICALS:
            idx = sessions[f"{v}_id"].map(self.cat.id2idx[v]).values
            X = self._feature_matrix(v, ctx, idx, month, qvec)
            clf = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=6, learning_rate=0.08, subsample=0.8,
                                    colsample_bytree=0.8, eval_metric="auc", random_state=0, **xgb_params(self.device))
            clf.fit(X[tr], y[tr], eval_set=[(X[~tr], y[~tr])], verbose=False)
            metrics[f"auc_{v}"] = float(roc_auc_score(y[~tr], clf.predict_proba(X[~tr])[:, 1]))
            self.models[v] = clf
        return metrics

    def save(self, d: Path) -> None:
        for v, m in self.models.items():
            m.save_model(str(Path(d) / f"xgb_affinity_{v}.json"))

    def load(self, d: Path) -> "CandidateGenerator":
        for v in VERTICALS:
            m = xgb.XGBClassifier(**xgb_params(self.device))
            m.load_model(str(Path(d) / f"xgb_affinity_{v}.json"))
            self.models[v] = m
        return self

    # ------------------------------------------------------------------ inference
    def _score(self, v, idx: torch.Tensor, ctx: np.ndarray, month: int, qvec: torch.Tensor) -> torch.Tensor:
        n = int(idx.shape[0])
        feats = self.cat.item_feats(v, idx, torch.tensor(float(month), device=self.device))
        cos = (self.cat.t[v]["vec"][idx] @ qvec).unsqueeze(1)
        X = np.concatenate([np.repeat(ctx[None, :], n, 0), feats.cpu().numpy(), cos.cpu().numpy()], 1)
        p = self.models[v].predict_proba(X)[:, 1]
        return torch.as_tensor(p, dtype=torch.float32, device=self.device)

    def generate(self, ctx: np.ndarray, trip: dict, account: dict, top_m: Optional[Dict[str, int]] = None) -> Candidates:
        top_m = top_m or TOP_M
        dev = self.device
        dest, org = HUB_IDX[trip["destination"]], HUB_IDX[trip["origin"]]
        party, dur, month = int(trip["party"]), int(trip["duration"]), int(trip["month"])
        pol = POL_IDX[account["policy_tier"]]
        remaining = float(account["remaining_budget_usd"])
        q = torch.as_tensor(query_vectors(np.array([dest]), np.array([SIZE_IDX[account["company_size"]]]),
                                          np.array([pol]), np.array([account["ind_idx"]]))[0], device=dev)
        T = self.cat.t
        notes: List[str] = []
        stats: Dict[str, object] = {"retrieval_backend": self.backend}

        masks = {
            "hotel": (T["hotel"]["city"] == dest) & (T["hotel"]["cap"] >= torch.ceil(party / T["hotel"]["occ"]))
                     & (T["hotel"]["min_days"] <= dur),
            "flight": (T["flight"]["origin"] == org) & (T["flight"]["city"] == dest) & (T["flight"]["cap"] >= party),
            "activity": (T["activity"]["city"] == dest) & (T["activity"]["cap"] >= party) & (T["activity"]["min_days"] <= dur),
        }
        sel, scores = {}, {}
        policy_relaxed = False
        for v in VERTICALS:
            m = masks[v] & (T[v]["elig"][:, pol] == 1)
            if not bool(m.any()):                       # policy exception path: keep capacity/destination, drop policy
                m = masks[v]
                policy_relaxed = True
                notes.append(f"no {v} satisfies {account['policy_tier']} policy; policy exception applied")
            idx = torch.nonzero(m).squeeze(1)
            stats[f"n_{v}_filtered"] = int(idx.numel())
            if idx.numel() == 0:
                raise ValueError(f"No {v} inventory for {trip['origin']}->{trip['destination']} party={party}")
            sc = self._score(v, idx, ctx, month, q)
            k = min(top_m[v], int(idx.numel()))
            top = torch.topk(sc, k)
            sel[v], scores[v] = idx[top.indices], top.values

        nh, nf, na = (len(sel[v]) for v in VERTICALS)
        H, F, A = torch.meshgrid(torch.arange(nh, device=dev), torch.arange(nf, device=dev), torch.arange(na, device=dev),
                                 indexing="ij")
        H, F, A = H.reshape(-1), F.reshape(-1), A.reshape(-1)
        h, f, a = sel["hotel"][H], sel["flight"][F], sel["activity"][A]
        affinity = torch.stack([scores["hotel"][H], scores["flight"][F], scores["activity"][A]], 1)
        th, tf, ta = T["hotel"], T["flight"], T["activity"]
        dur_t, party_t = torch.tensor(float(dur), device=dev), torch.tensor(float(party), device=dev)
        retail, supplier = bundle_totals(th["price"][h], th["net"][h], th["occ"][h], tf["price"][f], tf["net"][f],
                                         ta["price"][a], ta["net"][a], dur_t, party_t)
        stats["n_combos_raw"] = int(h.numel())
        policy_ok = (th["elig"][h, pol] == 1) & (tf["elig"][f, pol] == 1) & (ta["elig"][a, pol] == 1) & \
                    (retail / party <= POLICY_CAPS[pol]["trip_pp"])
        budget_ok = retail <= remaining
        floor_ok = margin_after_discount(retail, supplier, 0.0) >= MARGIN_FLOOR
        valid = floor_ok & policy_ok & budget_ok
        if not bool(valid.any()):
            valid = floor_ok & policy_ok
            if bool(valid.any()):
                notes.append("no bundle fits remaining budget; showing over-budget options for approval")
            else:
                valid = floor_ok
                notes.append("no policy-compliant bundle; showing policy exceptions for approval")
        if not bool(valid.any()):
            valid = torch.ones_like(floor_ok)
            notes.append("margin floor cannot be met at retail parity; manual review")
        vi = torch.nonzero(valid).squeeze(1)
        stats["n_combos_valid"] = int(vi.numel())
        stats["notes"] = notes
        stats["policy_relaxed"] = policy_relaxed
        return Candidates(h[vi], f[vi], a[vi], retail[vi], supplier[vi], affinity[vi], policy_ok[vi], budget_ok[vi], stats)
