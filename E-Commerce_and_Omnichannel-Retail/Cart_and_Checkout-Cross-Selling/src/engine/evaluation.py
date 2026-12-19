"""Offline evaluation of baselines, single retrievers, the hybrid and the multi-objective ranker."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.data.dataset import Corpus
from src.engine.rules_engine import RuleParams, RulesEngine, SHIP
from src.models.ranker import AttachRanker, bridges_free_shipping, build_features, final_score
from src.models.retrieval import HybridRetriever
from src.models.sasrec import encode_carts
from src.utils.device import get_logger
from src.utils.metrics import complementarity_score, hit_at_k, ndcg_at_k, simulated_aov_lift_pct

log = get_logger("eval")

MODELS = ["Popularity", "PMI/Swing", "SASRec", "VisualCompat", "Hybrid (RRF)", "Hybrid + Ranker (P only)",
          "Full Hybrid + Multi-Objective Ranker", "Full + Guardrails (ship-to-home)"]


def _rank(score: np.ndarray, cart: list[int]) -> list[int]:
    s = score.astype(np.float64).copy()
    s[cart] = -np.inf
    top = np.argpartition(-s, 50)[:50]
    return [int(i) for i in top[np.argsort(-s[top])]]


def evaluate(corpus: Corpus, retriever: HybridRetriever, ranker: AttachRanker, prior: np.ndarray, lift: np.ndarray,
             rules: RulesEngine, cfg: dict[str, Any], max_carts: int | None = None) -> dict[str, Any]:
    """Leave-last-out evaluation on the time-held-out test baskets (cart = prefix, target = last item)."""
    cat, ec, rk = corpus.cat, cfg["eval"], cfg["ranker"]
    carousel = ec["carousel_k"]
    idx = [i for i in corpus.splits["test"] if len(corpus.baskets[i]) >= 2][:max_carts]
    carts = [corpus.baskets[i][:-1] for i in idx]
    uvecs = encode_carts(retriever.sasrec, carts, retriever.device)
    pop = np.zeros(cat.n)
    for i in corpus.splits["retrieval"]:
        for it in corpus.baskets[i]:
            pop[it] += 1
    acc = {m: {"h5": [], "h10": [], "n10": [], "comp": [], "rev": [], "c10": []} for m in MODELS}
    cart_totals, cand_recall, ranker_pos = [], [], []
    p = RuleParams(cfg["rules"]["max_price_ratio"], cfg["rules"]["max_per_l2"])
    for bi, cart, u in zip(idx, carts, uvecs):
        target = corpus.baskets[bi][-1]
        thr = float(corpus.thresholds[bi])
        total = float(cat.price[cart].sum())
        cart_totals.append(total)
        cand = retriever.retrieve(cart, u)
        d = cand.dense
        X = build_features(cat, cart, cand, thr, prior)
        prob = ranker.predict(X)
        bridge = bridges_free_shipping(cat.price[cand.ids], total, thr)
        fs = final_score(prob, cat.price[cand.ids], cat.margin[cand.ids], bridge, rk["alpha"], rk["beta"])
        cand_recall.append(float(target in set(cand.ids.tolist())))
        ranked_full = [int(cand.ids[j]) for j in np.argsort(-fs)]
        lists = {
            "Popularity": _rank(pop, cart),
            "PMI/Swing": _rank(d["pmi"] / (d["pmi"].max() + 1e-9) + d["swing"] / (d["swing"].max() + 1e-9), cart),
            "SASRec": _rank(d["sasrec"], cart), "VisualCompat": _rank(d["visual"], cart),
            "Hybrid (RRF)": [int(i) for i in cand.ids],
            "Hybrid + Ranker (P only)": [int(cand.ids[j]) for j in np.argsort(-prob)],
            "Full Hybrid + Multi-Objective Ranker": ranked_full,
        }
        top50 = ranked_full[:cfg["retrieval"]["n_ranked"]]
        sc = {int(i): float(s) for i, s in zip(cand.ids, fs)}
        res = rules.apply(top50, [sc[i] for i in top50], cart, SHIP, None, thr, 10, p)
        lists["Full + Guardrails (ship-to-home)"] = res.final
        for m, r in lists.items():
            a = acc[m]
            a["h5"].append(hit_at_k(r, target, 5)); a["h10"].append(hit_at_k(r, target, 10))
            a["n10"].append(ndcg_at_k(r, target, 10))
            a["c10"].append(float(int(cat.l3[target]) in {int(cat.l3[i]) for i in r[:10]}))
            a["comp"].append(complementarity_score(r[:carousel], cart, cat.l3, lift, ec["complement_lift_min"]))
            a["rev"].append(float(cat.price[target]) if hit_at_k(r, target, carousel) else 0.0)
    out: dict[str, Any] = {"n_test_carts": len(idx), "candidate_recall@150": float(np.mean(cand_recall)), "models": {}}
    for m, a in acc.items():
        out["models"][m] = {"HitRate@5": float(np.mean(a["h5"])), "HitRate@10": float(np.mean(a["h10"])),
                            "NDCG@10": float(np.mean(a["n10"])), "CategoryHitRate@10": float(np.mean(a["c10"])), "Complementarity_Score": float(np.mean(a["comp"])),
                            "Simulated_AOV_Lift_%": simulated_aov_lift_pct(a["rev"], cart_totals)}
    return out
