"""Worked end-to-end flows: concrete requests pushed through all 4 stages, with metrics captured at every stage.

Each flow has >= 2 examples. For every example we run three policies (pure relevance, margin-only, balanced) and
record per-stage metrics plus oracle expected outcomes (per 1,000 identical sessions). Saved to outputs/reports/flows.{json,md}.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import out_dir
from src.ranking.pipeline import FeedPipeline, RankRequest

log = logging.getLogger("flows")
STAY, DINING = (0, 1, 2), (3, 4, 5)

FLOWS: List[Dict[str, Any]] = [
    {"id": "distressed_stay", "title": "Flow 1 · Last-minute stay with distressed inventory", "lever": "liquidity_boost",
     "story": "A traveller searches a few hours before check-in. Rooms expiring in <48 h are perishable revenue: Stage 4 lifts them when they are still relevant.",
     "examples": [
         {"name": "A · Miami budget traveller, tonight", "metro": "Miami", "tier": 0, "pref": STAY, "hour": 20.0, "lead_days": 0.5, "weekend": True, "weights": {"liquidity_boost": 1.0, "fairness_strength": 0.3}},
         {"name": "B · San Francisco luxury guest, tomorrow", "metro": "San Francisco", "tier": 2, "pref": STAY, "hour": 17.0, "lead_days": 1.0, "weekend": False, "weights": {"liquidity_boost": 0.9}}]},
    {"id": "cold_start", "title": "Flow 2 · Cold-start seller discovery (Lagrangian fairness)", "lever": "fairness_strength",
     "story": "New sellers have no interaction history. Dual multipliers mu_s plus a cold-start prior give them exposure that pure relevance never would.",
     "examples": [
         {"name": "A · Austin mid-tier user, fairness 1.0", "metro": "Austin", "tier": 1, "pref": None, "hour": 13.0, "lead_days": 5.0, "weekend": False, "weights": {"fairness_strength": 1.0}},
         {"name": "B · New York budget user, fairness 0.9", "metro": "New York", "tier": 0, "pref": None, "hour": 21.0, "lead_days": 7.0, "weekend": True, "weights": {"fairness_strength": 0.9}}]},
    {"id": "margin_cancel", "title": "Flow 3 · Margin vs cancellation-risk trade-off", "lever": "w_margin / lambda_eta",
     "story": "Margin-heavy weights favour high take-rate sellers; the pCancel factor and friction penalty keep flaky sellers from taking over.",
     "examples": [
         {"name": "A · New York luxury guest, margin 0.8 + friction 0.6", "metro": "New York", "tier": 2, "pref": STAY, "hour": 19.0, "lead_days": 10.0, "weekend": False, "weights": {"w_margin": 0.8, "w_gmv": 0.1, "lambda_eta": 0.6}},
         {"name": "B · Miami mid-tier guest, margin 0.8", "metro": "Miami", "tier": 1, "pref": STAY, "hour": 15.0, "lead_days": 4.0, "weekend": True, "weights": {"w_margin": 0.8, "w_gmv": 0.1}}]},
    {"id": "dinner_ads", "title": "Flow 4 · Dinner-time delivery with sponsored slots (GSP + diversity)", "lever": "diversity_lambda + ads",
     "story": "Dining feeds are repetitive. DPP diversity spreads categories and price tiers, and the GSP auction fills slots 3 and 8 only with ads that pass the quality/CVR guardrail.",
     "examples": [
         {"name": "A · San Francisco diner, Friday 19:00", "metro": "San Francisco", "tier": 1, "pref": DINING, "hour": 19.0, "lead_days": 0.0, "weekend": False, "weights": {"diversity_lambda": 0.9}},
         {"name": "B · Austin lunch order, 12:30", "metro": "Austin", "tier": 0, "pref": DINING, "hour": 12.5, "lead_days": 0.0, "weekend": False, "weights": {"diversity_lambda": 0.9}}]},
]
POLICIES = [("pure_relevance", "Pure relevance"), ("margin_only", "Margin-only"), ("balanced", "Balanced (constrained)")]


def resolve_user(pipe: FeedPipeline, ex: Dict[str, Any]) -> int:
    U = pipe.fs.U
    m = (U["metro"] == ex["metro"]) & (U["tier"] == ex["tier"])
    if ex.get("pref"):
        m &= U["pref1"].isin(ex["pref"])
    return int(U.index[m][0])


def run_example(pipe: FeedPipeline, ex: Dict[str, Any], user_id: Optional[int] = None) -> Dict[str, Any]:
    """Run one request through the three policies with a frozen dual state (deterministic)."""
    uid = user_id if user_id is not None else resolve_user(pipe, ex)
    out: Dict[str, Any] = {"user_id": uid, "name": ex.get("name", ""), "context": {k: ex[k] for k in ("metro", "hour", "lead_days", "weekend", "weights") if k in ex}, "policies": {}}
    u = pipe.fs.U.iloc[uid]
    out["persona"] = {"tier": u["tier_name"], "home_metro": u["metro"], "pref1": int(u["pref1"])}
    for pol, label in POLICIES:
        req = RankRequest(user_id=uid, metro=ex.get("metro"), hour=ex["hour"], lead_days=ex["lead_days"], weekend=ex["weekend"], weights=ex.get("weights", {}), policy=pol, detail=True)
        r = pipe.rank(req)
        outcomes = pipe.expected_outcomes(r["items"], uid, ex["hour"], ex["lead_days"], ex["weekend"])
        out["policies"][pol] = {"label": label, "waterfall": r["waterfall"], "latency_ms": r["latency_ms"], "stage_metrics": r["stage_metrics"], "outcomes": outcomes,
                                "top5": r["items"][:5],
                                "items": r["items"]}
    base, bal = out["policies"]["pure_relevance"]["outcomes"], out["policies"]["balanced"]["outcomes"]
    out["balanced_vs_relevance_pct"] = {k: (100.0 * (bal[k] - base[k]) / base[k] if abs(base[k]) > 1e-9 else None) for k in ("gmv", "net_margin", "bookings", "distressed_bookings", "cold_start_bookings")}
    out["balanced_vs_relevance_abs"] = {"cancel_rate": bal["cancel_rate"] - base["cancel_rate"], "ad_revenue": bal["ad_revenue"] - base["ad_revenue"]}
    return out


def generate_flows(pipe: Optional[FeedPipeline] = None) -> Dict[str, Any]:
    pipe = pipe or FeedPipeline.load()
    pipe.reset_state()
    pipe.rank(RankRequest(user_id=0, detail=True))  # warm-up (CUDA kernels, caches) so latencies are steady-state
    res = {"flows": []}
    for f in FLOWS:
        ex_res = [run_example(pipe, ex) for ex in f["examples"]]
        res["flows"].append({k: f[k] for k in ("id", "title", "lever", "story")} | {"examples": ex_res})
        log.info("flow %s done", f["id"])
    # strip the bulky per-item lists from the saved JSON (top-5 kept)
    slim = json.loads(json.dumps(res, default=float))
    for f in slim["flows"]:
        for e in f["examples"]:
            for p in e["policies"].values(): p.pop("items", None)
    (out_dir("reports") / "flows.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    (out_dir("reports") / "flows.md").write_text(to_markdown(slim), encoding="utf-8")
    return slim


def to_markdown(res: Dict[str, Any]) -> str:
    L: List[str] = []
    for f in res["flows"]:
        L += [f"#### {f['title']}", f"_{f['story']}_", ""]
        for e in f["examples"]:
            b = e["policies"]["balanced"]; r = e["policies"]["pure_relevance"]; sm = b["stage_metrics"]
            c = e["context"]
            L += [f"**{e['name']}** — user {e['user_id']} ({e['persona']['tier']}), {c['metro']}, hour {c['hour']:g}, lead {c['lead_days']:g} d, levers `{c['weights']}`", "",
                  "| Stage | Metrics (balanced policy) |", "|---|---|",
                  f"| 1 Geo + ANN | catalog {sm['stage1_geo_ann']['catalog']} → geo {sm['stage1_geo_ann']['after_geo_filter']} → in stock {sm['stage1_geo_ann']['after_availability']} → retrieved {sm['stage1_geo_ann']['retrieved_top_k']}; backend `{sm['stage1_geo_ann']['ann_backend']}`; {sm['stage1_geo_ann']['latency_ms']:.1f} ms |",
                  f"| 2 PLE | mean pCTR {sm['stage2_ple']['pCTR_mean']:.3f}, pCVR {sm['stage2_ple']['pCVR_mean']:.3f}, pCancel {sm['stage2_ple']['pCancel_mean']:.3f} (p90 {sm['stage2_ple']['pCancel_p90']:.3f}), E[GMV] ${sm['stage2_ple']['e_gmv_mean']:.0f}; {sm['stage2_ple']['latency_ms']:.1f} ms |",
                  f"| 3 Utility | mean U {sm['stage3_utility']['utility_mean']:.3f} (max {sm['stage3_utility']['utility_max']:.3f}), mean net margin ${sm['stage3_utility']['net_margin_mean']:.1f}, negative-margin share {sm['stage3_utility']['negative_margin_share']:.0%}; {sm['stage3_utility']['latency_ms']:.1f} ms |",
                  f"| 4 Re-rank | cold-start in feed {sm['stage4_rerank']['cold_start_in_feed']}, distressed {sm['stage4_rerank']['distressed_in_feed']}, ads {sm['stage4_rerank']['ads_shown']} (guardrail rejected {sm['stage4_rerank']['ads_rejected_by_guardrail']}), top-10 overlap with relevance {sm['stage4_rerank']['top10_overlap_with_relevance']}/10, diversity {sm['stage4_rerank']['diversity_feed']:.2f} vs {sm['stage4_rerank']['diversity_topk_by_score']:.2f}; {sm['stage4_rerank']['latency_ms']:.1f} ms |", "",
                  "| Policy (per 1,000 sessions) | GMV | Net margin | Cancel rate | Distressed bookings | Cold-start bookings | Ad revenue |", "|---|---|---|---|---|---|---|"]
            for pol in e["policies"].values():
                o = pol["outcomes"]
                L.append(f"| {pol['label']} | ${o['gmv']:,.0f} | ${o['net_margin']:,.0f} | {o['cancel_rate']:.3f} | {o['distressed_bookings']:.1f} | {o['cold_start_bookings']:.1f} | ${o['ad_revenue']:,.0f} |")
            L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    from src.utils.device import setup_logging
    setup_logging("flows")
    generate_flows()
