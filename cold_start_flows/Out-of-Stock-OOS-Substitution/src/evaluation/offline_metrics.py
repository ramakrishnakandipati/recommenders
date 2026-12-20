"""Offline evaluation on held-out sessions + latency benchmark.

Policies: Graph-only, Content-only (no facet/price guardrails; same leaf + stock pool), Hybrid and Hybrid+XGBoost
(all guardrails). Ground truth = the SKU the shopper switched to AND whose cart was recovered.
Counterfactual CTR / cart-recovery use self-normalised IPS with the *logged* propensities (off-support picks earn no credit).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import settings
from src.models.hybrid_retriever import HybridRetriever
from src.utils import plot_style as ps
from src.utils.io_utils import write_json
from src.utils.logging_utils import get_logger, jlog

log = get_logger("pipeline")
import matplotlib.pyplot as plt  # noqa: E402

KS = [1, 3, 5, 10]
POLICIES = ["Graph-only", "Content-only", "Hybrid", "Hybrid+XGBoost"]
W_CLIP = 25.0
MIN_SUPPORT = 30


def tier_of(n: int) -> str:
    return "cold (N=0)" if n == 0 else "low (1-4)" if n < 5 else "mid (5-24)" if n < 25 else "high (25+)"


def _rank_lists(rt: HybridRetriever, ev: pd.DataFrame) -> Dict[Any, Dict[str, np.ndarray]]:
    """policy -> ordered candidate indices, per unique (source, node)."""
    pairs = list(ev[["oos_sku", "node"]].drop_duplicates().itertuples(index=False, name=None))
    base, hyb = {}, {}
    for key in pairs:
        base[key] = rt.candidates(*key, apply_facets=False, apply_price=False)
        hyb[key] = rt.candidates(*key)
    p_all = np.array([])
    if rt.ranker is not None:
        X = np.vstack([hyb[k]["X"] for k in pairs if len(hyb[k]["surv"])])
        p_all = rt.ranker.predict(X)
    out: Dict[Any, Dict[str, np.ndarray]] = {}
    off = 0
    for key in pairs:
        b, h = base[key], hyb[key]
        d: Dict[str, np.ndarray] = {}
        if len(b["surv"]):
            d["Graph-only"] = b["surv"][np.argsort(-b["graph"], kind="stable")]
            d["Content-only"] = b["surv"][np.argsort(-b["cos"], kind="stable")]
        if len(h["surv"]):
            d["Hybrid"] = h["surv"][np.argsort(-h["hybrid"], kind="stable")]
            n = len(h["surv"])
            d["Hybrid+XGBoost"] = h["surv"][np.argsort(-p_all[off:off + n], kind="stable")] if len(p_all) else d["Hybrid"]
            off += n
        for pol in POLICIES:
            d.setdefault(pol, np.array([], dtype=np.int64))
        d["_compat"] = rt.store.compat_mask(key[0])  # type: ignore[assignment]
        d["_N"] = rt.n_events(key[0])  # type: ignore[assignment]
        out[key] = d
    return out


def evaluate_events(rt: HybridRetriever, ev: pd.DataFrame) -> pd.DataFrame:
    ranks = _rank_lists(rt, ev)
    st = rt.store
    rows: List[Dict[str, Any]] = []
    for r in ev.itertuples(index=False):
        d = ranks[(r.oos_sku, r.node)]
        tgt = st.idx[r.switched_sku]
        w_ip = min(1.0 / max(r.propensity, 1e-9), W_CLIP)
        for pol in POLICIES:
            lst = d[pol]
            pos = np.where(lst == tgt)[0]
            rk = int(pos[0]) + 1 if len(pos) else 0
            row = {"event_id": r.event_id, "policy": pol, "leaf": r.leaf, "node": r.node, "tier": tier_of(d["_N"]),
                   "cold": d["_N"] == 0, "is_pos": bool(r.cart_recovered), "rank": rk,
                   "w": w_ip if (len(lst) and lst[0] == tgt) else 0.0, "clicked": r.clicked, "recovered": r.cart_recovered,
                   "n_list": len(lst)}
            for k in KS:
                top = lst[:k]
                row["aep@%d" % k] = float(d["_compat"][top].mean()) if len(top) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def agg(df: pd.DataFrame) -> Dict[str, float]:
    pos = df[df["is_pos"]]
    m: Dict[str, float] = {"n_events": int(df["event_id"].nunique()), "n_positive": int(len(pos))}
    for k in KS:
        hit = (pos["rank"] > 0) & (pos["rank"] <= k)
        m["recall@%d" % k] = float(hit.mean()) if len(pos) else np.nan
        dcg = np.where(hit, 1.0 / np.log2(pos["rank"].clip(lower=1) + 1), 0.0)
        m["ndcg@%d" % k] = float(dcg.mean()) if len(pos) else np.nan
        m["aep@%d" % k] = float(df["aep@%d" % k].mean())
    inrank = (df["rank"] > 0) & (df["rank"] <= 3)
    m["ctr_replay@3"] = float((inrank & (df["clicked"] == 1)).mean())  # clicked SKU is in the top-3 list
    m["cart_recovery_replay@3"] = float((inrank & (df["recovered"] == 1)).mean())  # recovering SKU is in the top-3 list
    m["mrr"] = float(np.where(pos["rank"] > 0, 1.0 / pos["rank"].clip(lower=1), 0.0).mean()) if len(pos) else np.nan
    sw = df["w"].sum()
    n_sup = int((df["w"] > 0).sum())
    ok = sw > 0 and n_sup >= MIN_SUPPORT  # too few matched events -> estimate is noise, report NaN
    m["n_support"] = n_sup
    m["ctr@1_snips"] = float((df["w"] * df["clicked"]).sum() / sw) if ok else np.nan
    m["cart_recovery@1_snips"] = float((df["w"] * df["recovered"]).sum() / sw) if ok else np.nan
    m["top1_support_frac"] = float((df["w"] > 0).mean())
    return m


def _plot_recall_ndcg(summary: Dict[str, Any]) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, met, title in zip(axs, ("recall", "ndcg"), ("Recall@K (hit rate of the recovered SKU)", "NDCG@K")):
        for pol in POLICIES:
            y = [summary["overall"][pol]["%s@%d" % (met, k)] for k in KS]
            ax.plot(KS, y, color=ps.POLICY_COLORS[pol], marker=ps.POLICY_MARKERS[pol], lw=3 if pol == "Hybrid+XGBoost" else 2, label=pol)
            ax.annotate("%.3f" % y[-1], (KS[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=ps.INK2)
        ax.set_xticks(KS); ax.set_xlabel("K"); ax.set_title(title); ps.style_ax(ax, "both"); ax.set_xlim(0.8, 11.6)
    axs[0].legend(loc="lower right")
    ps.save_fig(fig, settings.p("plots", "recall_ndcg_at_k_comparison.png"))


def _plot_cold_warm(summary: Dict[str, Any]) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2))
    segs = ["cold", "warm"]
    for ax, met, title in zip(axs, ("ctr_replay@3", "cart_recovery_replay@3"),
                              ("Substitution CTR @3 (clicked SKU shown in top-3)", "Cart Recovery Rate @3 (recovering SKU in top-3)")):
        w = 0.19
        peak = max(summary["cold_vs_warm"][s][p][met] for s in segs for p in POLICIES)
        for i, pol in enumerate(POLICIES):
            vals = [summary["cold_vs_warm"][s][pol][met] for s in segs]
            xs = np.arange(2) + (i - 1.5) * w
            ax.bar(xs, vals, w * 0.92, color=ps.POLICY_COLORS[pol], label=pol)
            for x, v in zip(xs, vals):
                ax.text(x, v + peak * 0.012, "%.3f" % v, ha="center", fontsize=8, color=ps.INK2)
        ax.set_ylim(0, peak * 1.32)
        for j, s in enumerate(segs):
            cw = summary["cold_vs_warm"][s]
            best = max(cw["Graph-only"][met], cw["Content-only"][met])
            ax.text(j, peak * 1.27, "vs best baseline: %+.0f%%" % (100 * (cw["Hybrid+XGBoost"][met] / best - 1)),
                    ha="center", va="top", fontsize=9.5, color=ps.INK, fontweight="bold")
        ax.set_xticks(range(2)); ax.set_xticklabels(["cold-start SKUs (N=0)", "warm SKUs (N>0)"]); ax.set_title(title, fontsize=11)
        ps.style_ax(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    ps.save_fig(fig, settings.p("plots", "cold_vs_warm_slice_lift.png"))


def run_offline_eval(rt: Optional[HybridRetriever] = None, events: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    t0 = time.time()
    if rt is None:
        from src.models.runtime import load_retriever
        rt = load_retriever()
    if events is None:
        events = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    ev = events[events["split"] == "test"].reset_index(drop=True)
    df = evaluate_events(rt, ev)
    overall = {p: agg(df[df["policy"] == p]) for p in POLICIES}
    cw = {s: {p: agg(df[(df["policy"] == p) & (df["cold"] == (s == "cold"))]) for p in POLICIES} for s in ("cold", "warm")}
    rows: List[Dict[str, Any]] = []
    for stype, col in (("category", "leaf"), ("fulfillment_node", "node"), ("cold_start_tier", "tier")):
        for val, g in df.groupby(col):
            for p in POLICIES:
                m = agg(g[g["policy"] == p])
                rows.append({"slice_type": stype, "slice": val, "policy": p, **m})
    slices = pd.DataFrame(rows)
    slices.to_csv(settings.p("metrics", "offline_eval_slices.csv"), index=False)
    summary = {
        "protocol": {"test_events": int(len(ev)), "positives": int(ev["cart_recovered"].sum()),
                     "positive_definition": "switched SKU with cart_recovered=1", "ks": KS, "ips_weight_clip": W_CLIP,
                     "safety_stock_min": settings.safety_stock_min, "max_price_increase_pct": settings.max_price_increase_pct,
                     "tau": settings.tau, "note": "Synthetic acceptance model: numbers validate the pipeline, not real-world lift. "
                     "Graph-/Content-only skip facet+price guardrails; AEP = share of top-K that satisfy the source's hard facets. "
                     "SNIPS credits only recommendations the logging policy could have shown."},
        "overall": overall, "cold_vs_warm": cw,
        "attribute_equivalence_precision@5": {p: overall[p]["aep@5"] for p in POLICIES},
        "seconds": round(time.time() - t0, 1),
    }
    write_json(settings.p("metrics", "offline_eval_summary.json"), summary)
    _plot_recall_ndcg(summary)
    _plot_cold_warm(summary)
    jlog(log, "offline_eval_done", **{p: {k: round(overall[p][k], 4) for k in ("recall@1", "recall@5", "ndcg@5", "mrr", "aep@5")}
                                      for p in POLICIES})
    return summary


def latency_benchmark(rt: Optional[HybridRetriever] = None, n: int = 300) -> Dict[str, Any]:
    from src.llm.qwen_vl_client import QwenVLClient
    if rt is None:
        from src.models.runtime import load_retriever
        rt = load_retriever()
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    ev = ev[ev["split"] == "test"].sample(n, random_state=settings.seed)
    rt.retrieve(ev.iloc[0].oos_sku, ev.iloc[0].node)  # warm-up (CUDA kernels, caches)
    samples: Dict[str, List[float]] = {}
    for r in ev.itertuples(index=False):
        res = rt.retrieve(r.oos_sku, r.node, k=5)
        for k, v in res["latency_ms"].items():
            samples.setdefault(k, []).append(v)
    out: Dict[str, Any] = {"n_requests": n, "device": settings.device, "index_backend": rt.index.backend}
    cli = QwenVLClient()
    h = cli.health()
    out["vlm_status"] = h["status"]
    if h["status"] == "online":
        sub = ev.iloc[:5]
        for r in sub.itertuples(index=False):
            res = rt.retrieve(r.oos_sku, r.node, k=3)
            items = [{"rec": rt.store.row(c["sku_id"]), "diff": c["diff"], "badges": c["badges"]} for c in res["candidates"]]
            if not items:
                continue
            t = time.perf_counter()
            cli._cache.clear()
            cli.rationales(rt.store.row(r.oos_sku), items)
            samples.setdefault("vlm_rationale_ms", []).append((time.perf_counter() - t) * 1e3)
    stages = {}
    for k, v in samples.items():
        a = np.array(v)
        stages[k] = {"p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
                     "p99": round(float(np.percentile(a, 99)), 3), "mean": round(float(a.mean()), 3), "n": int(len(a))}
    out["stages_ms"] = stages
    write_json(settings.p("metrics", "latency_benchmark.json"), out)
    jlog(log, "latency_benchmark", total=stages.get("total_ms"), vlm=stages.get("vlm_rationale_ms"))
    return out


if __name__ == "__main__":
    run_offline_eval()
    latency_benchmark()
