"""Ranking and business metrics: HitRate@K, NDCG@K, Complementarity Score, Simulated AOV lift."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def hit_at_k(ranked: Sequence[int], target: int, k: int) -> float:
    """1.0 if ``target`` is among the first ``k`` ranked items."""
    return 1.0 if target in list(ranked)[:k] else 0.0


def ndcg_at_k(ranked: Sequence[int], target: int, k: int) -> float:
    """NDCG@K for a single relevant item (ideal DCG = 1)."""
    for pos, item in enumerate(list(ranked)[:k]):
        if item == target:
            return 1.0 / math.log2(pos + 2)
    return 0.0


def complementarity_score(recs: Sequence[int], cart: Sequence[int], l3: np.ndarray,
                          lift: np.ndarray, lift_min: float) -> float:
    """Share of recommendations that are non-substitutes *and* historically complementary.

    A recommendation counts when its ``category_l3`` differs from every cart item's and the
    category-pair lift P(c|cart_cat)/P(c) of at least one cart item reaches ``lift_min``.
    """
    if len(recs) == 0:
        return 0.0
    cart_l3 = {int(l3[i]) for i in cart}
    good = 0
    for r in recs:
        c = int(l3[r])
        if c in cart_l3:
            continue
        if max(lift[a, c] for a in cart_l3) >= lift_min:
            good += 1
    return good / len(recs)


def simulated_aov_lift_pct(hit_revenue: Sequence[float], cart_totals: Sequence[float]) -> float:
    """Simulated AOV lift in % = revenue of held-out items captured by the carousel / base cart value."""
    base = float(np.sum(cart_totals))
    return 100.0 * float(np.sum(hit_revenue)) / base if base > 0 else 0.0
