"""Hybrid SASRec + bandit scorer with exploration decay and MMR / sub-category diversity guardrail."""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np


def softmax(z, t=1.0):
    z = np.asarray(z, dtype=np.float64) / max(t, 1e-6); z = z - z.max(); e = np.exp(z); return e / e.sum()


def mmr_select(scores: np.ndarray, emb: np.ndarray, subcats: np.ndarray, k: int, lam: float = 0.7) -> List[int]:
    """Maximal Marginal Relevance: lam*rel - (1-lam)*max cosine sim to chosen (+ extra penalty for repeated sub-category)."""
    s = np.asarray(scores, dtype=np.float64)
    rel = (s - s.min()) / (np.ptp(s) + 1e-9)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    chosen: List[int] = []; remaining = list(range(len(s)))
    while remaining and len(chosen) < k:
        if not chosen:
            best = max(remaining, key=lambda i: rel[i])
        else:
            C = e[chosen]
            def val(i):
                sim = float((C @ e[i]).max()); dup = sum(subcats[i] == subcats[j] for j in chosen)
                return lam * rel[i] - (1 - lam) * (sim + 0.25 * dup)
            best = max(remaining, key=val)
        chosen.append(best); remaining.remove(best)
    return chosen


def enforce_diversity(order: List[int], scores: np.ndarray, subcats: np.ndarray, fold: int = 6, min_sub: int = 3) -> List[int]:
    """Guarantee >= min_sub distinct sub-categories among the first `fold` slots (swap in best candidates from new sub-categories)."""
    order = list(order)
    if len(set(subcats[order[:fold]])) >= min_sub or len(set(subcats)) < min_sub:
        return order
    pool = [i for i in np.argsort(-scores) if i not in order[:fold]]
    while len(set(subcats[order[:fold]])) < min_sub:
        present = set(subcats[order[:fold]])
        cand = next((i for i in pool if subcats[i] not in present), None)
        if cand is None: break
        # drop the lowest-scored fold item belonging to the most duplicated sub-category
        counts = {s: sum(subcats[j] == s for j in order[:fold]) for s in present}
        dup_items = [j for j in order[:fold] if counts[subcats[j]] > 1]
        victim = min(dup_items, key=lambda j: scores[j])
        pos = order.index(victim); pool.remove(cand)
        if cand in order:                      # candidate already in the tail of the slate -> swap, never duplicate
            q = order.index(cand); order[pos], order[q] = cand, victim
        else:
            order[pos] = cand
    return order


class HybridReranker:
    def __init__(self, cfg):
        self.r = cfg.retrieval

    def slate(self, cand_idx: np.ndarray, sas: Optional[np.ndarray], mu: np.ndarray, var: np.ndarray, alpha: float,
              emb: np.ndarray, subcats: np.ndarray, margin: np.ndarray, top_k: int, lam: Optional[float] = None,
              bonus_weight: Optional[float] = None, temperature: Optional[float] = None, extra: Optional[np.ndarray] = None) -> Dict:
        """cand_idx: catalog row indices of candidates; mu/var: per-candidate bandit mean & variance (via its arm)."""
        lam = self.r["mmr_lambda"] if lam is None else lam
        bw = self.r["bonus_weight"] if bonus_weight is None else bonus_weight
        T = self.r["temperature"] if temperature is None else temperature
        z = lambda v: (v - v.mean()) / (v.std() + 1e-6)
        exploit = z(mu) if sas is None else z(sas) + 0.5 * z(mu)
        bonus = bw * alpha * 0.45 * z(np.sqrt(var))  # alpha here is relative to the configured alpha0 (1.0 at t=0 with defaults)
        if extra is not None: bonus = bonus + extra     # cold-start exposure bonus (decays with impressions)
        final = exploit + bonus
        order = mmr_select(final, emb[cand_idx], subcats[cand_idx], top_k, lam)
        order = enforce_diversity(order, final, subcats[cand_idx], self.r["above_fold"], self.r["min_subcats"])
        probs = softmax(final, T)
        # an item is "explore" iff it would NOT be in the slate without the bandit bonus (same MMR + guardrail, bonus=0)
        o_ex = mmr_select(exploit, emb[cand_idx], subcats[cand_idx], top_k, lam)
        o_ex = enforce_diversity(o_ex, exploit, subcats[cand_idx], self.r["above_fold"], self.r["min_subcats"])
        exploit_top = set(o_ex)
        out = []
        for rank, i in enumerate(order):
            out.append(dict(row=int(cand_idx[i]), rank=rank + 1, score=float(final[i]), exploit_score=float(exploit[i]),
                            ucb_bonus=float(bonus[i]), propensity=float(probs[i]),
                            mode="exploit" if i in exploit_top else "explore"))
        return {"items": out, "n_explore": sum(o["mode"] == "explore" for o in out),
                "n_exploit": sum(o["mode"] == "exploit" for o in out),
                "n_subcats_above_fold": len(set(subcats[cand_idx[order[:self.r["above_fold"]]]]))}
