"""Deterministic, auditable omnichannel checkout guardrails applied after ranking."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.dataset import CatalogIndex

BOPIS, SHIP = "BOPIS", "SHIP_TO_HOME"


@dataclass
class RuleParams:
    """Tunable rule settings (defaults come from ``configs/config.yaml``)."""
    max_price_ratio: float = 0.45
    max_per_l2: int = 2
    substitute_suppression: bool = True
    enforce_bopis_stock: bool = True
    price_cap_enabled: bool = True


@dataclass
class RulesResult:
    """Final carousel ids, reason-coded audit of dropped items and funnel counts."""
    final: list[int]
    audit: list[dict[str, Any]] = field(default_factory=list)
    funnel: dict[str, int] = field(default_factory=dict)


class RulesEngine:
    """Applies, in order: cart dedupe -> BOPIS parity -> substitute suppression -> price cap -> diversity."""

    def __init__(self, cat: CatalogIndex, stock: np.ndarray, locations: list[str]) -> None:
        self.cat, self.stock, self.loc_idx = cat, stock, {l: i for i, l in enumerate(locations)}

    def store_stock(self, sku_id: int, store_id: str) -> int:
        """Units of an item at a location."""
        return int(self.stock[sku_id, self.loc_idx[store_id]])

    def apply(self, ranked: list[int], scores: list[float], cart: list[int], mode: str, store_id: str | None,
              threshold: float, top_k: int, params: RuleParams, n_retrieved: int | None = None) -> RulesResult:
        """Filter an ordered candidate list (best first) and return the carousel plus audit trail."""
        cat = self.cat
        cart_total = float(cat.price[cart].sum())
        cart_l3 = {int(cat.l3[i]) for i in cart}
        cart_set = set(cart)
        gap = threshold - cart_total
        audit: list[dict[str, Any]] = []
        funnel = {"retrieved": n_retrieved if n_retrieved is not None else len(ranked), "ranked": len(ranked)}

        def drop(i: int, s: float, code: str, detail: str) -> None:
            audit.append({"sku_id": cat.df.at[i, "sku_id"], "title": cat.df.at[i, "title"], "score": round(float(s), 5),
                          "price": float(cat.price[i]), "reason_code": code, "detail": detail})

        stages = [("after_dedupe", "ALREADY_IN_CART"), ("after_bopis", "BOPIS_STORE_OUT_OF_STOCK"),
                  ("after_substitute", "SUBSTITUTE_SAME_CATEGORY"), ("after_price_cap", "PRICE_ANCHOR_CAP")]
        cur = list(zip(ranked, scores))
        for key, code in stages:
            nxt = []
            for i, s in cur:
                if code == "ALREADY_IN_CART" and i in cart_set:
                    drop(i, s, code, "item already in cart"); continue
                if code == "BOPIS_STORE_OUT_OF_STOCK" and mode == BOPIS and params.enforce_bopis_stock:
                    if self.store_stock(i, store_id) <= 0:
                        drop(i, s, code, f"stock<=0 at {store_id}"); continue
                if code == "SUBSTITUTE_SAME_CATEGORY" and params.substitute_suppression and int(cat.l3[i]) in cart_l3 \
                        and not bool(cat.multi_buy[i]):
                    drop(i, s, code, f"same category_l3 '{cat.l3_names[cat.l3[i]]}' as a cart item"); continue
                if code == "PRICE_ANCHOR_CAP" and params.price_cap_enabled:
                    cap = params.max_price_ratio * cart_total
                    bridges = gap > 0 and cat.price[i] >= gap
                    if cat.price[i] > cap and not bridges:
                        drop(i, s, code, f"price {cat.price[i]:.2f} > cap {cap:.2f} ({params.max_price_ratio:.2f} x cart)"); continue
                nxt.append((i, s))
            cur = nxt
            funnel[key] = len(cur)
        final: list[int] = []
        per_l2: dict[int, int] = {}
        for i, s in cur:
            if len(final) >= top_k:
                break
            l2 = int(cat.l2[i])
            if per_l2.get(l2, 0) >= params.max_per_l2:
                drop(i, s, "DIVERSITY_CAP_L2", f"already {params.max_per_l2} items from '{cat.l2_names[l2]}'"); continue
            per_l2[l2] = per_l2.get(l2, 0) + 1
            final.append(i)
        funnel["final"] = len(final)
        return RulesResult(final, audit, funnel)
