"""End-to-end flow report: five shopper flows x >=2 worked examples, with metrics at every pipeline stage and overall.

A *flow* is a population of held-out OOS events that stress one behaviour of the system:
  warm_high       N_i >= 25   - alpha >= 0.62, behaviour-led
  warm_blend      1 <= N_i < 25 - alpha 0.06-0.62, graph and content blended
  cold_start      N_i = 0     - alpha = 0, 100 % multimodal content
  stock_pressure  top quartile of "share of facet-compatible alternatives that are out of stock at the node"
  facet_conflict  unguarded content-only top-5 contains non-equivalent items (AEP@5 <= 0.2)
Populations overlap by design (a cold-start event can also be under stock pressure).

Stage metrics (per flow and per example, over its held-out events):
  1 pool        FAISS top-N U graph neighbours      -> size, target retention
  2 facets      same leaf + hard-attribute rules    -> size, retention, equivalence precision
  3 stock       node stock >= safety_stock_min      -> size, retention
  4 price       price rise <= cap (= eligible set)  -> size, retention
  5 fusion      alpha*graph + (1-alpha)*content     -> Recall@5, NDCG@5, MRR
  6 ranker      XGBoost P(accept)                   -> Recall@5, NDCG@5, MRR
  7 presented   top-K shown                         -> AEP@5, CTR@3, cart-recovery@3 (replay)
"retention" = share of recovered (positive) targets still in the candidate set after the stage.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import settings
from src.evaluation.offline_metrics import POLICIES, agg, evaluate_events
from src.models.hybrid_retriever import HybridRetriever
from src.utils import plot_style as ps
from src.utils.io_utils import write_json
from src.utils.logging_utils import get_logger, jlog

log = get_logger("pipeline")
import matplotlib.pyplot as plt  # noqa: E402

FLOWS: Dict[str, Dict[str, str]] = {
    "warm_high": {"title": "Flow 1 · Warm SKU, strong behavioural evidence",
                  "rule": "N_i ≥ 25 → α ≥ 0.62: graph-led ranking, content breaks ties",
                  "what": "Popular SKU with many historical switches: the co-visitation graph dominates the fusion score."},
    "warm_blend": {"title": "Flow 2 · Warm SKU, thin evidence (blended)",
                   "rule": "1 ≤ N_i < 25 → α 0.06–0.62: graph and CLIP content share the score",
                   "what": "Few observed switches: the graph alone is noisy, so content similarity carries real weight."},
    "cold_start": {"title": "Flow 3 · Cold-start SKU (no history)",
                   "rule": "N_i = 0 → α = 0: 100 % multimodal content, safety nets do the rest",
                   "what": "New SKU with zero graph evidence: FAISS image+text neighbours, hard-facet guardrails, XGBoost re-rank."},
    "stock_pressure": {"title": "Flow 4 · Stock pressure at the node",
                       "rule": "top quartile of out-of-stock share among facet-compatible alternatives",
                       "what": "Most look-alikes are also unavailable at this fulfilment node, so the stock guardrail removes the bulk."},
    "facet_conflict": {"title": "Flow 5 · Look-alikes that are not equivalent",
                       "rule": "unguarded content-only AEP@5 ≤ 0.2",
                       "what": "Visually similar items that break a hard attribute (size, diet, wattage…): guardrails must catch them."},
}
STAGES = ["pool", "facets", "stock", "price"]
STAGE_LABEL = {"pool": "1 · Candidate pool (FAISS ∪ graph)", "facets": "2 · Same leaf + hard facets",
               "stock": "3 · Node stock ≥ safety", "price": "4 · Price-rise cap (eligible set)"}


def _pair_info(rt: HybridRetriever, src: str, node: str, compat_cache: Dict[str, np.ndarray]) -> Dict[str, Any]:
    st = rt.store
    c = rt.candidates(src, node)
    si, nk = st.idx[src], st.nodes.index(node)
    if src not in compat_cache:
        compat_cache[src] = st.compat_mask(src)
    compat = compat_cache[src]
    pool = c["pool"]
    leaf = pool[st.leaf[pool] == st.leaf[si]]
    fac = leaf[compat[leaf]]
    stk = fac[st.stock[fac, nk] >= c.get("safety", settings.safety_stock_min)]
    prc = stk[st.price[stk] / st.price[si] - 1.0 <= settings.max_price_increase_pct / 100.0]
    sets = {"pool": pool, "facets": fac, "stock": stk, "price": prc}
    n_compat_leaf = int(compat[leaf].sum()) if len(leaf) else 0
    n_oos = int((st.stock[fac, nk] < settings.safety_stock_min).sum()) if len(fac) else 0
    return {"N": c["N"], "alpha": c["alpha"], "sets": {k: set(v.tolist()) for k, v in sets.items()},
            "size": {k: int(len(v)) for k, v in sets.items()}, "equiv": {k: float(compat[v].mean()) if len(v) else np.nan for k, v in sets.items()},
            "oos_share": (n_oos / len(fac)) if len(fac) else 0.0, "n_compat_leaf": n_compat_leaf}


def _stage_metrics(ev: pd.DataFrame, df: pd.DataFrame, pinfo: Dict[Any, Dict[str, Any]], st: Any) -> Dict[str, Any]:
    """Metrics at every stage for the events in `ev` (df = per-event/per-policy ranking table)."""
    pos = ev[ev["cart_recovered"] == 1]
    out: Dict[str, Any] = {"n_events": int(len(ev)), "n_positive": int(len(pos)), "stages": [], "policies": {}}
    for s in STAGES:
        sizes = [pinfo[(r.oos_sku, r.node)]["size"][s] for r in ev.itertuples()]
        eq = [pinfo[(r.oos_sku, r.node)]["equiv"][s] for r in ev.itertuples()]
        kept = [st.idx[r.switched_sku] in pinfo[(r.oos_sku, r.node)]["sets"][s] for r in pos.itertuples()]
        out["stages"].append({"stage": s, "label": STAGE_LABEL[s], "median_size": float(np.median(sizes)) if sizes else 0.0,
                              "target_retention": float(np.mean(kept)) if kept else float("nan"),
                              "equivalence_precision": float(np.nanmean(eq)) if len(eq) else float("nan")})
    sub = df[df["event_id"].isin(ev["event_id"])]
    for p in POLICIES:
        out["policies"][p] = agg(sub[sub["policy"] == p])
    return out


def _trace(rt: HybridRetriever, src: str, node: str, ev: pd.DataFrame, df: pd.DataFrame) -> Dict[str, Any]:
    """One concrete walk through the pipeline for a (source SKU, node) pair."""
    st = rt.store
    full = rt.retrieve(src, node, k=5, use_ranker=True)
    hyb = rt.retrieve(src, node, k=5, use_ranker=False)
    base = rt.candidates(src, node, apply_facets=False, apply_price=False)
    compat = st.compat_mask(src)
    content_top = []
    if len(base["surv"]):
        for o in np.argsort(-base["cos"], kind="stable")[:3]:
            j = int(base["surv"][o]); rec = st.records[j]
            content_top.append({"sku_id": rec["sku_id"], "title": rec["title"], "cos": round(float(base["cos"][o]), 3),
                                "equivalent": bool(compat[j]), "price": rec["price"]})
    targets = set(ev["switched_sku"][ev["cart_recovered"] == 1])
    def slim(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{"rank": c["rank"], "sku_id": c["sku_id"], "title": c["title"], "price": c["price"], "unit_price": c["unit_price"],
                 "stock_qty": c["stock_qty"], "scores": c["scores"], "badges": c["badges"],
                 "is_observed_recovery": c["sku_id"] in targets} for c in items]
    sub = df[df["event_id"].isin(ev["event_id"])]
    obs = []
    for r in ev.itertuples():
        rk = {p: int(sub[(sub["event_id"] == r.event_id) & (sub["policy"] == p)]["rank"].iloc[0]) for p in POLICIES}
        obs.append({"switched_sku": r.switched_sku, "title": st.row(r.switched_sku)["title"], "node": r.node,
                    "clicked": int(r.clicked), "cart_recovered": int(r.cart_recovered), "rank_by_policy": rk})
    srec = st.row(src)
    return {"source": src, "title": srec["title"], "leaf": srec["leaf"], "vertical": srec.get("vertical"), "node": node,
            "price": srec["price"], "N_i": full["N_i"], "alpha": full["alpha"], "tau": full["tau"], "pool_size": full["pool_size"],
            "n_eligible": full["n_eligible"], "rejection_counts": full["rejection_counts"],
            "rejected_sample": full["rejected"][:6], "hybrid_top": slim(hyb["candidates"]), "final_top": slim(full["candidates"]),
            "unguarded_content_top3": content_top, "observed_switches": obs[:8], "latency_ms": full["latency_ms"]}


def _pick_examples(ev: pd.DataFrame, n: int = 2) -> List[str]:
    g = ev.groupby("oos_sku").agg(pos=("cart_recovered", "sum"), n=("event_id", "count"), leaf=("leaf", "first")).reset_index()
    g = g.sort_values(["pos", "n", "oos_sku"], ascending=[False, False, True])
    g = g[g["pos"] >= 2] if (g["pos"] >= 2).sum() >= n else g
    picked: List[str] = []
    leaves: set = set()
    for r in g.itertuples():
        if r.leaf not in leaves:
            picked.append(r.oos_sku); leaves.add(r.leaf)
        if len(picked) == n:
            return picked
    for r in g.itertuples():
        if r.oos_sku not in picked:
            picked.append(r.oos_sku)
        if len(picked) == n:
            break
    return picked


def _plot(report: Dict[str, Any]) -> None:
    flows = list(report["flows"])
    labels = ["Warm\nhigh N", "Warm\nblend", "Cold\nstart", "Stock\npressure", "Facet\nconflict"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    w = 0.2
    peak = max(report["flows"][f]["overall"]["policies"][p]["recall@5"] for f in flows for p in POLICIES)
    for i, p in enumerate(POLICIES):
        vals = [report["flows"][f]["overall"]["policies"][p]["recall@5"] for f in flows]
        xs = np.arange(len(flows)) + (i - 1.5) * w
        ax.bar(xs, vals, w * 0.92, color=ps.POLICY_COLORS[p], label=p)
        for x, v in zip(xs, vals):
            ax.text(x, v + peak * 0.012, "%.2f" % v, ha="center", fontsize=7.5, color=ps.INK2)
    ax.set_xticks(range(len(flows))); ax.set_xticklabels(labels, fontsize=9); ax.set_ylim(0, peak * 1.18)
    ax.set_title("Overall Recall@5 per flow and policy"); ps.style_ax(ax); ax.legend(ncol=2, loc="upper left", fontsize=8.5)
    ax = axs[1]
    xl = ["Pool", "Facets", "Stock", "Price", "Fusion\nR@5", "XGB\nR@5"]
    ends = []
    for i, f in enumerate(flows):
        o = report["flows"][f]["overall"]
        y = [s["target_retention"] for s in o["stages"]] + [o["policies"]["Hybrid"]["recall@5"], o["policies"]["Hybrid+XGBoost"]["recall@5"]]
        ax.plot(range(len(y)), y, color=ps.CAT[i], marker="o", lw=2, label=labels[i].replace("\n", " "))
        ends.append((y[-1], i))
    last, ypos = len(xl) - 1, {}
    for v, i in sorted(ends):  # dodge end labels so near-equal values stay readable
        ypos[i] = max(v, ypos[max(ypos, key=ypos.get)] + 0.035) if ypos else v
    for v, i in ends:
        ax.annotate("%.2f" % v, (last, v), xytext=(8, (ypos[i] - v) * 180), textcoords="offset points", va="center", fontsize=8, color=ps.INK2)
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, fontsize=9); ax.set_xlim(-0.2, len(xl) - 0.4); ax.set_ylim(0, 1.05)
    ax.axvline(3.5, color=ps.AXIS, lw=1, ls=":")
    ax.set_title("Target kept at each stage, then ranking quality"); ps.style_ax(ax, "both"); ax.legend(fontsize=8.5, loc="lower left")
    ps.save_fig(fig, settings.p("plots", "end_to_end_flow_metrics.png"))


def build_flow_report(rt: Optional[HybridRetriever] = None, events: Optional[pd.DataFrame] = None,
                      examples_per_flow: int = 2) -> Dict[str, Any]:
    t0 = time.time()
    if rt is None:
        from src.models.runtime import load_retriever
        rt = load_retriever()
    if events is None:
        events = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    ev = events[events["split"] == "test"].reset_index(drop=True)
    df = evaluate_events(rt, ev)
    st = rt.store
    compat_cache: Dict[str, np.ndarray] = {}
    pinfo = {k: _pair_info(rt, k[0], k[1], compat_cache) for k in ev[["oos_sku", "node"]].drop_duplicates().itertuples(index=False, name=None)}
    ev = ev.assign(N=[pinfo[(r.oos_sku, r.node)]["N"] for r in ev.itertuples()],
                   oos_share=[pinfo[(r.oos_sku, r.node)]["oos_share"] for r in ev.itertuples()])
    cont = df[df["policy"] == "Content-only"].set_index("event_id")["aep@5"]
    ev["content_aep5"] = ev["event_id"].map(cont)
    thr = float(ev["oos_share"].quantile(0.75))
    masks = {"warm_high": ev["N"] >= 25, "warm_blend": (ev["N"] >= 1) & (ev["N"] < 25), "cold_start": ev["N"] == 0,
             "stock_pressure": ev["oos_share"] >= thr, "facet_conflict": ev["content_aep5"] <= 0.2}
    report: Dict[str, Any] = {"protocol": {
        "test_events": int(len(ev)), "stock_pressure_threshold": round(thr, 3), "safety_stock_min": settings.safety_stock_min,
        "max_price_increase_pct": settings.max_price_increase_pct, "tau": settings.tau,
        "note": "Synthetic data. Flows overlap. retention = share of recovered targets still in the candidate set after a stage; "
                "equivalence precision = share of the set satisfying the source's hard facets; replay CTR/cart-recovery @3 = "
                "observed click/recovery SKU is inside the top-3 list."}, "flows": {}}
    for f, meta in FLOWS.items():
        sub = ev[masks[f]]
        entry: Dict[str, Any] = {**meta, "overall": _stage_metrics(sub, df, pinfo, st), "examples": []}
        for src in _pick_examples(sub, examples_per_flow):
            es = sub[sub["oos_sku"] == src]
            node = es["node"].value_counts().index[0]
            e_stage = _stage_metrics(es, df, pinfo, st)
            tr = _trace(rt, src, node, es[es["node"] == node], df)
            entry["examples"].append({"source": src, "trace": tr, "metrics": e_stage})
        report["flows"][f] = entry
    report["seconds"] = round(time.time() - t0, 1)
    write_json(settings.p("metrics", "flow_report.json"), report)
    _plot(report)
    jlog(log, "flow_report_done", seconds=report["seconds"], flows={f: report["flows"][f]["overall"]["n_events"] for f in report["flows"]})
    return report


if __name__ == "__main__":
    r = build_flow_report()
    for f, v in r["flows"].items():
        o = v["overall"]
        print(f, o["n_events"], o["n_positive"], {p: round(o["policies"][p]["recall@5"], 3) for p in POLICIES},
              [round(s["target_retention"], 3) for s in o["stages"]], [e["source"] for e in v["examples"]])
