"""End-to-end flows: four scenarios x two real held-out examples, traced stage by stage with metrics.

Every example is a real test basket (cart = basket prefix, target = the item the shopper actually added next), so each
stage can be judged against ground truth: was the target retrieved, where did the ranker place it, did a guardrail
block it, did it reach the carousel. A population scan over all test baskets gives the same stage metrics at scale.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any

import numpy as np

from src.engine.pipeline import CartCrossSellPipeline
from src.engine.rules_engine import BOPIS, SHIP
from src.utils.device import get_logger
from src.utils.paths import METRIC_DIR

log = get_logger("flows")

FLOW_DEFS: list[dict[str, str]] = [
    {"id": "free_shipping", "title": "Free-shipping bridge",
     "description": "A ship-to-home cart sits just below the free-shipping threshold. The ranker boosts items that close the gap "
                    "(score x (1 + beta)) so the shopper can add one item and unlock free delivery.",
     "focus": "ranking"},
    {"id": "bopis", "title": "BOPIS store parity",
     "description": "The shopper picks up in store. Strong candidates that are out of stock at that store must never be shown; "
                    "every drop is logged with a reason code.",
     "focus": "rules"},
    {"id": "guardrails", "title": "Substitute suppression & price anchoring",
     "description": "High-scoring candidates that duplicate a cart item (same category_l3) or whose price anchors above "
                    "0.45 x cart total are removed unless they bridge free shipping.",
     "focus": "rules"},
    {"id": "vlm_look", "title": "Complete the Look with the VLM stylist",
     "description": "Cart images and the final carousel go to qwen3-vl-30b-a3b-instruct, which returns a headline, one-sentence "
                    "rationale per item and a visual-harmony score. If the server is down a deterministic template is used.",
     "focus": "vlm"},
]


def _first(lst: list[str], x: str) -> int | None:
    return lst.index(x) + 1 if x in lst else None


def stage_metrics(res: dict[str, Any], truth: str) -> dict[str, Any]:
    """Per-stage metrics of one traced recommendation, judged against the held-out target item."""
    tr, lat, kp = res["trace"], res["latency_ms"], res["kpis"]
    final = [r["sku_id"] for r in res["recommendations"]]
    reasons = Counter(a["reason_code"] for a in res["audit_log"])
    blocked = [a["reason_code"] for a in res["audit_log"] if a["sku_id"] == truth]
    rrf_rank, rk_rank = _first(tr["candidate_skus"], truth), _first(tr["ranked_skus"], truth)
    probs = tr["ranked_probs"]
    return {
        "retrieval": {"n_candidates": len(tr["candidate_skus"]), "source_counts": tr["source_counts"],
                      "multi_source": tr["multi_source"], "target_in_candidates": rrf_rank is not None,
                      "target_rrf_rank": rrf_rank, "ms": lat["retrieval_ms"]},
        "ranking": {"n_ranked": len(tr["ranked_skus"]), "top1_attach_prob": round(probs[0], 4) if probs else 0.0,
                    "mean_top10_attach_prob": round(float(np.mean(probs[:10])), 4) if probs else 0.0,
                    "bridging_in_ranked": int(sum(tr["ranked_bridges"])), "target_ranker_rank": rk_rank,
                    "rank_gain_vs_rrf": (rrf_rank - rk_rank) if (rrf_rank and rk_rank) else None, "ms": lat["ranking_ms"]},
        "rules": {"funnel": res["funnel"], "drops_by_reason": dict(reasons), "n_dropped": len(res["audit_log"]),
                  "target_blocked_by": blocked[0] if blocked else None, "ms": lat["rules_ms"]},
        "carousel": {"n_final": len(final), "target_in_carousel": truth in final,
                     "target_position": _first(final, truth),
                     "bridging_in_carousel": int(sum(r["bridges_free_shipping"] for r in res["recommendations"])),
                     "kpis": kp, "total_ms": lat["total_ms"]},
    }


def _describe(pipe: CartCrossSellPipeline, skus: list[str]) -> list[dict[str, Any]]:
    d = pipe.cat.df.set_index("sku_id")
    return [{"sku_id": s, "title": d.at[s, "title"], "category_l3": d.at[s, "category_l3"], "price": float(d.at[s, "price"]),
             "image_path": d.at[s, "image_path"]} for s in skus]


def _scan(pipe: CartCrossSellPipeline, max_carts: int | None) -> list[dict[str, Any]]:
    """Run every test basket through the live pipeline in its own fulfilment mode, keeping traces."""
    c, ses, out = pipe.corpus, pipe.corpus.sessions, []
    for bi in c.splits["test"][:max_carts]:
        b = c.baskets[bi]
        if len(b) < 2:
            continue
        row = ses.iloc[bi]
        cart = [pipe.cat.df.at[i, "sku_id"] for i in b[:-1]]
        truth = pipe.cat.df.at[b[-1], "sku_id"]
        mode, store = row["fulfillment_mode"], row["store_id"] if row["fulfillment_mode"] == BOPIS else None
        thr = float(row["free_ship_threshold"])
        res = pipe.recommend(cart, mode, store, thr, 6, False, trace=True)
        out.append({"bi": int(bi), "cart": cart, "truth": truth, "mode": mode, "store": store, "thr": thr,
                    "theme": row["theme"], "res": res, "m": stage_metrics(res, truth),
                    "gap": thr - res["kpis"]["cart_total"], "truth_price": float(pipe.cat.price[b[-1]])})
    return out


def _aggregate(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Population-level stage metrics for a list of scan records."""
    if not recs:
        return {"n_carts": 0}
    m = [r["m"] for r in recs]
    f = lambda k: float(np.mean(k))  # noqa: E731
    drops = Counter()
    for x in m:
        drops.update(x["rules"]["drops_by_reason"])
    ranked = [x["ranking"]["target_ranker_rank"] for x in m]
    fun = {k: f([x["rules"]["funnel"].get(k, 0) for x in m]) for k in
           ("retrieved", "ranked", "after_dedupe", "after_bopis", "after_substitute", "after_price_cap", "final")}
    tot = [x["carousel"]["total_ms"] for x in m]
    return {
        "n_carts": len(recs),
        "retrieval": {"target_recall@150": f([x["retrieval"]["target_in_candidates"] for x in m]),
                      "mean_multi_source_candidates": f([x["retrieval"]["multi_source"] for x in m]),
                      "mean_ms": f([x["retrieval"]["ms"] for x in m])},
        "ranking": {"target_hit@10": f([(r is not None and r <= 10) for r in ranked]),
                    "target_hit@50": f([r is not None for r in ranked]),
                    "mean_top1_attach_prob": f([x["ranking"]["top1_attach_prob"] for x in m]),
                    "mean_bridging_in_ranked": f([x["ranking"]["bridging_in_ranked"] for x in m]),
                    "mean_ms": f([x["ranking"]["ms"] for x in m])},
        "rules": {"mean_funnel": {k: round(v, 1) for k, v in fun.items()},
                  "drops_per_cart": {k: round(v / len(recs), 2) for k, v in drops.items()},
                  "target_blocked_rate": f([x["rules"]["target_blocked_by"] is not None for x in m]),
                  "mean_ms": f([x["rules"]["ms"] for x in m])},
        "carousel": {"target_hit@6": f([x["carousel"]["target_in_carousel"] for x in m]),
                     "mean_expected_attach_rate": f([x["carousel"]["kpis"]["expected_attach_rate"] for x in m]),
                     "mean_expected_aov_lift_usd": f([x["carousel"]["kpis"]["expected_aov_lift"] for x in m]),
                     "mean_expected_margin_lift_usd": f([x["carousel"]["kpis"]["expected_margin_lift"] for x in m]),
                     "mean_bridging_in_carousel": f([x["carousel"]["bridging_in_carousel"] for x in m]),
                     "p50_total_ms": float(np.percentile(tot, 50)), "p95_total_ms": float(np.percentile(tot, 95))},
    }


def _pick(recs: list[dict[str, Any]], pred: Any, n: int = 2, distinct: str = "theme", rank_key: Any = None) -> list[dict[str, Any]]:
    """First ``n`` records satisfying ``pred`` with distinct ``distinct`` values (deterministic)."""
    pool = [r for r in recs if pred(r)]
    if rank_key:
        pool.sort(key=rank_key)
    chosen: list[dict[str, Any]] = []
    for r in pool:
        if all(r[distinct] != c[distinct] for c in chosen):
            chosen.append(r)
        if len(chosen) == n:
            return chosen
    for r in pool:  # relax distinctness if needed
        if r not in chosen:
            chosen.append(r)
        if len(chosen) == n:
            break
    return chosen


def _example(pipe: CartCrossSellPipeline, rec: dict[str, Any], label: str, why: str, mode: str, store: str | None,
             use_vlm: bool = False) -> dict[str, Any]:
    """Re-run one chosen basket with the flow's explicit settings and package everything the UI/README need."""
    res = pipe.recommend(rec["cart"], mode, store, rec["thr"], 6, use_vlm, trace=True)
    m = stage_metrics(res, rec["truth"])
    ex = {"label": label, "why": why, "session_theme": rec["theme"], "fulfillment_mode": mode, "store_id": store,
          "free_shipping_threshold": rec["thr"], "cart": _describe(pipe, rec["cart"]), "target": _describe(pipe, [rec["truth"]])[0],
          "stages": m, "recommendations": res["recommendations"], "audit_log": res["audit_log"][:15], "styling": res["styling"],
          "latency_ms": res["latency_ms"], "ranked_preview": list(zip(res["trace"]["ranked_skus"][:10],
                                                                      [round(p, 4) for p in res["trace"]["ranked_probs"][:10]]))}
    return ex


def run_flows(pipe: CartCrossSellPipeline, use_vlm: bool = True, max_carts: int | None = None, save: bool = True) -> dict[str, Any]:
    """Build the four flows (two examples each), population stage metrics and overall scorecard."""
    t0 = time.time()
    recs = _scan(pipe, max_carts)
    log.info("scanned %d test carts in %.1fs", len(recs), time.time() - t0)
    vlm_live = bool(use_vlm and pipe.stylist.is_available())
    flows: list[dict[str, Any]] = []
    pop_ship = [r for r in recs if r["mode"] == SHIP and r["gap"] > 0]
    pop_bopis = [r for r in recs if r["mode"] == BOPIS]

    def block_codes(r: dict[str, Any]) -> list[str]:
        return [a["reason_code"] for a in r["res"]["audit_log"]]

    # 1) free-shipping bridge: target bridges the gap and is recommended
    ex1 = _pick(pop_ship, lambda r: r["truth_price"] >= r["gap"] and r["m"]["carousel"]["target_in_carousel"]
                and r["m"]["carousel"]["bridging_in_carousel"] > 0, rank_key=lambda r: r["bi"])
    flows.append({**FLOW_DEFS[0], "population": _aggregate(pop_ship), "examples": [
        _example(pipe, r, f"Example {i + 1}: {r['theme'].replace('_', ' ')} cart ${r['res']['kpis']['cart_total']:.0f}, "
                          f"${r['gap']:.0f} from free shipping",
                 f"The shopper actually added a ${r['truth_price']:.0f} item that closed the ${r['gap']:.0f} gap.", SHIP, None)
        for i, r in enumerate(ex1)]})
    # 2) BOPIS: strong candidates blocked for being out of stock in the store, carousel still contains the target
    ex2 = _pick(pop_bopis, lambda r: "BOPIS_STORE_OUT_OF_STOCK" in block_codes(r) and r["m"]["carousel"]["target_in_carousel"],
                distinct="store", rank_key=lambda r: r["bi"])
    flows.append({**FLOW_DEFS[1], "population": _aggregate(pop_bopis), "examples": [
        _example(pipe, r, f"Example {i + 1}: {r['store']} pickup, {r['theme'].replace('_', ' ')} cart",
                 f"{sum(c == 'BOPIS_STORE_OUT_OF_STOCK' for c in block_codes(r))} strong candidate(s) were out of stock at {r['store']}.",
                 BOPIS, r["store"]) for i, r in enumerate(ex2)]})
    # 3) guardrails: one substitute-suppression case, one price-anchoring case
    sub = _pick(recs, lambda r: "SUBSTITUTE_SAME_CATEGORY" in block_codes(r), n=1, rank_key=lambda r: r["bi"])
    anc = _pick([r for r in recs if r not in sub], lambda r: any(a["reason_code"] == "PRICE_ANCHOR_CAP" and a["score"] > 0 for a in r["res"]["audit_log"])
                and r["m"]["carousel"]["n_final"] >= 4, n=1, rank_key=lambda r: -r["m"]["rules"]["drops_by_reason"].get("PRICE_ANCHOR_CAP", 0))
    g3 = []
    for r, kind in [(x, "substitute") for x in sub] + [(x, "price") for x in anc]:
        why = ("A near-identical item from a category already in the cart ranked high and was suppressed."
               if kind == "substitute" else "Expensive candidates anchored far above the cart value and were capped.")
        g3.append(_example(pipe, r, f"Example {len(g3) + 1}: {'substitute suppression' if kind == 'substitute' else 'price anchoring'} "
                                    f"({r['theme'].replace('_', ' ')})", why, r["mode"], r["store"]))
    flows.append({**FLOW_DEFS[2], "population": _aggregate(recs), "examples": g3})
    # 4) VLM look: boho outfit + espresso setup
    def theme_pick(theme: str) -> list[dict[str, Any]]:
        return _pick(recs, lambda r: r["theme"] == theme and len(r["cart"]) >= 2 and r["m"]["carousel"]["target_in_carousel"],
                     n=1, rank_key=lambda r: r["bi"])
    g4 = []
    for t in ("boho", "espresso"):
        picked = theme_pick(t)
        if picked:
            g4.append(_example(pipe, picked[0], f"Example {len(g4) + 1}: {t.replace('_', ' ')}",
                               "Images + attributes are sent to the VLM for styling rationale.", SHIP, None, use_vlm))
    flows.append({**FLOW_DEFS[3], "population": _aggregate(recs), "examples": g4})

    ms = [e["stages"] for f in flows for e in f["examples"]]
    overall = {
        "n_flows": len(flows), "n_examples": len(ms), "vlm_live": vlm_live,
        "examples": {"target_retrieved": float(np.mean([m["retrieval"]["target_in_candidates"] for m in ms])),
                     "target_in_carousel": float(np.mean([m["carousel"]["target_in_carousel"] for m in ms])),
                     "mean_total_ms": float(np.mean([m["carousel"]["total_ms"] for m in ms]))},
        "population": _aggregate(recs),
    }
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "flows": flows, "overall": overall}
    if save:
        (METRIC_DIR / "flow_results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
        log.info("flow results saved (%d flows, %d examples, %.1fs)", len(flows), len(ms), time.time() - t0)
    return out


def flow_plot(results: dict[str, Any], path: Any) -> None:
    """Bar charts: per-flow population stage hit-rates and example latencies."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fl = results["flows"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    keys = [("retrieval", "target_recall@150", "Retrieved"), ("ranking", "target_hit@10", "Ranked top-10"),
            ("carousel", "target_hit@6", "In carousel")]
    w = 0.26
    for j, (st, k, lab) in enumerate(keys):
        ax[0].bar(np.arange(len(fl)) + (j - 1) * w, [f["population"][st][k] for f in fl], w, label=lab)
    ax[0].set_xticks(range(len(fl))); ax[0].set_xticklabels([f["title"].replace(" & ", "\n& ") for f in fl], fontsize=7)
    ax[0].set_title("Target-item survival by stage (population per flow)"); ax[0].legend()
    lab, vals = [], []
    for f in fl:
        for e in f["examples"]:
            lab.append(f"{f['id'][:6]}-{e['label'].split(':')[0][-1]}")
            vals.append([e["latency_ms"][k] for k in ("retrieval_ms", "ranking_ms", "rules_ms", "vlm_ms")])
    v = np.array(vals); bot = np.zeros(len(v))
    for j, n in enumerate(("retrieval", "ranking", "rules", "vlm")):
        ax[1].bar(lab, v[:, j], bottom=bot, label=n); bot += v[:, j]
    ax[1].set_yscale("symlog"); ax[1].set_title("Latency per example (ms)"); ax[1].legend(fontsize=7)
    plt.setp(ax[1].get_xticklabels(), rotation=30, fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    from src.utils.paths import PLOT_DIR
    r = run_flows(CartCrossSellPipeline())
    flow_plot(r, PLOT_DIR / "flow_metrics.png")
