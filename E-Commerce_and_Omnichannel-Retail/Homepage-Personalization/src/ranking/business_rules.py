"""Omnichannel hard filters: online inventory, BOPIS store stock, geo-fencing, purchase suppression."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, Optional, Set

import numpy as np
import torch

from src.data.dataset import FeatureStore


class BusinessRules:
    """Vectorized availability filters over a candidate id tensor."""

    def __init__(self, fs: FeatureStore, data: Dict[str, Any], suppress_days: int = 30) -> None:
        self.fs = fs
        self.store_region = torch.as_tensor(data["store_region"], device=fs.device)
        ev, it = data["events"], data["item"]
        now = data["cfg_dims"]["n_days"]
        m = (ev["purchase"] > 0) & (ev["ts"] >= now - suppress_days) & it["durable"][ev["item"]]
        self.recent: Dict[int, Set[int]] = defaultdict(set)
        for u, i in zip(ev["user"][m], ev["item"][m]):
            self.recent[int(u)].add(int(i))

    def recent_purchases(self, user: int, extra: Optional[Iterable[int]] = None) -> Set[int]:
        """Durable items bought recently (historical log plus live-session purchases)."""
        s = set(self.recent.get(int(user), ()))
        if extra:
            s |= {int(i) for i in extra if bool(self.fs.item_durable[int(i)])}
        return s

    def apply(self, user: int, cand: torch.Tensor, store: int, bopis_only: bool = False,
              extra_purchased: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        """Return keep-mask, per-candidate fulfillment flags and a stage-by-stage funnel."""
        fs = self.fs
        region = self.store_region[store]
        store_ok = fs.store_stock[store, cand] > 0
        online_stock = fs.wh_stock[cand] > 0
        geo_ok = fs.ship_ok[cand, region]
        online_ok = online_stock & geo_ok
        n = len(cand)
        stage_inv = store_ok if bopis_only else (online_stock | store_ok)
        stage_geo = stage_inv & (store_ok if bopis_only else (geo_ok | store_ok))
        bought = self.recent_purchases(user, extra_purchased)
        if bought:
            b = torch.zeros(fs.dims["n_items"], dtype=torch.bool, device=fs.device)
            b[torch.as_tensor(sorted(bought), device=fs.device)] = True
            not_bought = ~b[cand]
        else:
            not_bought = torch.ones(n, dtype=torch.bool, device=fs.device)
        keep = stage_geo & not_bought
        counts = torch.stack([stage_inv.sum(), stage_geo.sum(), keep.sum()]).tolist()
        funnel = {"retrieved": n, "after_inventory": int(counts[0]), "after_geo_fence": int(counts[1]),
                  "after_purchase_suppression": int(counts[2])}
        return {"keep": keep, "online_ok": online_ok, "store_ok": store_ok, "funnel": funnel}


def fulfillment_badge(online_ok: bool, store_ok: bool, store: int) -> str:
    """Human-readable fulfillment badge."""
    if online_ok and store_ok:
        return f"Ship or Pick up today (Store #{store})"
    if store_ok:
        return f"Pick up today (Store #{store})"
    if online_ok:
        return "Ships online"
    return "Unavailable"
