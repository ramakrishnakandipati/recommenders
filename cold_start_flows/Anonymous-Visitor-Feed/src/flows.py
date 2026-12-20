"""End-to-end anonymous-visitor flows: 5 flows x 2 examples, with metrics at every stage and overall.

A *stage* = one feed served to the visitor (t=0, t=1, ...). After each stage a scripted visitor acts (click / dwell / add-to-cart / purchase /
bounce) on the best intent-matching item in the feed (or navigates to it via search when the feed has none). Every action goes through the
real feedback path (session state + online GPU bandit update). The bandit state is restored afterwards so flows are reproducible.
"""
from __future__ import annotations
import copy, json
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch
from .config import get_config, setup_logging, logger
from .data_generator import encode_context, TAXONOMY, CTX_DIM, _intent_matrix


def _ctx(src, dev, hour, geo="us-west", camp="organic", ref=None):
    refs = {"tiktok": "tiktok.com", "google": "google.com", "instagram": "instagram.com", "facebook": "facebook.com", "email": "mail", "direct": "none"}
    return dict(utm_source=src, utm_campaign=camp, referrer=ref or refs[src], device_os=dev, geo_region=geo, hour_of_day=hour)


def S(action, sub=None, cat=None, **kw):
    return dict(action=action, intent_sub=sub, intent_cat=cat, **kw)


FLOWS = [
    dict(id="F1", title="Zero-click landing (t=0 bandit)",
         description="No history at all. The contextual bandit picks the slate from arrival context only; the visitor then clicks the best-matching item.",
         examples=[dict(name="TikTok / iOS / 9pm", context=_ctx("tiktok", "ios", 21, camp="influencer_drop"), likely_intent=True, steps=[S("click")]),
                   dict(name="Google / Windows / 10am", context=_ctx("google", "windows", 10, "us-east", "brand_search"), likely_intent=True, steps=[S("click")])]),
    dict(id="F2", title="Intent lock-in (t=0 -> SASRec hybrid hand-off)",
         description="Visitor has a specific interest. Each interaction should move the feed from bandit exploration to SASRec intent lock-in.",
         examples=[dict(name="Trail shoes (Google / Windows)", context=_ctx("google", "windows", 10, "us-east", "brand_search"),
                        steps=[S("click", "Trail Shoes"), S("dwell_10s", "Trail Shoes"), S("dwell_10s", "Trail Shoes"), S("add_to_cart", "Trail Shoes")]),
                   dict(name="Serums (Instagram / iOS)", context=_ctx("instagram", "ios", 20, "us-west", "influencer_drop"),
                        steps=[S("click", "Serums"), S("dwell_10s", "Serums"), S("click", "Serums"), S("add_to_cart", "Serums")])]),
    dict(id="F3", title="Cart -> purchase conversion & reward shaping",
         description="Full funnel with the shaped rewards (click +0.1, ATC +0.5, purchase 2 x margin, bounce -1). Example B abandons the cart.",
         examples=[dict(name="Earbuds: purchase", context=_ctx("google", "android", 13, "uk", "brand_search"),
                        steps=[S("click", "Earbuds"), S("dwell_10s", "Earbuds"), S("add_to_cart", "Earbuds"), S("purchase", "Earbuds")]),
                   dict(name="Yoga mats: cart abandon", context=_ctx("facebook", "ios", 19, "us-south", "retarget"),
                        steps=[S("click", "Yoga Mats"), S("add_to_cart", "Yoga Mats"), S("bounce", "Yoga Mats")])]),
    dict(id="F4", title="Mid-session intent shift",
         description="Visitor changes interest after 3 actions (re-enters via search/filter). Measures how fast the feed re-targets the new intent.",
         examples=[dict(name="Road Shoes -> Smartwatches", context=_ctx("google", "macos", 8, "us-west", "brand_search"),
                        steps=[S("click", "Road Shoes"), S("dwell_10s", "Road Shoes"), S("dwell_10s", "Road Shoes"),
                               S("filter_click", "Smartwatches", force_catalog=True), S("dwell_10s", "Smartwatches"), S("click", "Smartwatches"), S("dwell_10s", "Smartwatches")]),
                   dict(name="Lipstick -> Tents", context=_ctx("tiktok", "android", 22, "latam", "influencer_drop"),
                        steps=[S("click", "Lipstick"), S("dwell_10s", "Lipstick"), S("dwell_10s", "Lipstick"),
                               S("filter_click", "Tents", force_catalog=True), S("dwell_10s", "Tents"), S("click", "Tents"), S("dwell_10s", "Tents")])]),
    dict(id="F5", title="Cold-start SKU ingestion -> surfacing -> conversion",
         description="A brand-new SKU with zero history is enriched by qwen3-vl, embedded, hot-added to the index, then must surface for matching visitors.",
         examples=[dict(name="New trail runner", ingest=dict(name="AeroGlide Trail Runner X", description="Ultra-light trail running shoe with aggressive grip and rock plate.",
                                                            category="Footwear", sub_category="Trail Shoes", price=129.0, margin=0.35),
                        context=_ctx("google", "windows", 10, "us-east", "brand_search"),
                        steps=[S("click", "Trail Shoes"), S("dwell_10s", "Trail Shoes"), S("dwell_10s", "Trail Shoes"), S("click", "Trail Shoes", target_cold=True), S("purchase", "Trail Shoes", target_cold=True)]),
                   dict(name="New vitamin-C serum", ingest=dict(name="LumiGlow Vitamin C Serum", description="Brightening vitamin C face serum with hyaluronic acid.",
                                                               category="Beauty", sub_category="Serums", price=38.0, margin=0.5),
                        context=_ctx("instagram", "ios", 20, "us-west", "influencer_drop"),
                        steps=[S("click", "Serums"), S("dwell_10s", "Serums"), S("dwell_10s", "Serums"), S("click", "Serums", target_cold=True), S("add_to_cart", "Serums", target_cold=True)])]),
]


def likely_category(ctx: Dict, seed: int) -> str:
    """Category the simulator's latent-intent model considers most likely for this arrival context."""
    cats = list(TAXONOMY)
    W = _intent_matrix(np.random.default_rng(seed + 7), len(cats))
    return cats[int(np.argmax(encode_context(ctx) @ W))]


def _snapshot(b):
    return {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in b.state().items()}


def _stage_metrics(pipe, rec, tsub, tcat, cold_id=None):
    items = rec["items"]; n = len(items)
    sub_m = float(np.mean([i["sub_category"] == tsub for i in items])) if tsub else None
    cat_m = float(np.mean([i["category"] == tcat for i in items])) if tcat else None
    fold = items[:pipe.cfg.retrieval["above_fold"]]
    first = next((i["rank"] for i in items if (tsub and i["sub_category"] == tsub) or (not tsub and tcat and i["category"] == tcat)), None)
    E = pipe.content[[pipe.row_of[i["item_id"]] for i in items]]
    ild = float(1 - ((E @ E.T).sum() - n) / (n * (n - 1))) if n > 1 else 0.0
    lat = rec["latency_ms"]
    return dict(stage_name=rec["stage"], t=rec["t"], alpha=round(rec["alpha"], 4), sub_match=sub_m, cat_match=cat_m, first_match_rank=first,
                above_fold_match=(float(np.mean([i["sub_category"] == tsub for i in fold])) if tsub else (float(np.mean([i["category"] == tcat for i in fold])) if tcat else None)),
                subcats_above_fold=rec["subcats_above_fold"], ild=round(ild, 4), n_explore=rec["exploration"]["explore"], n_exploit=rec["exploration"]["exploit"],
                mean_propensity=round(float(np.mean([i["propensity"] for i in items])), 5),
                cold_rank=(next((i["rank"] for i in items if i["item_id"] == cold_id), None) if cold_id else None),
                **{"lat_" + k: v for k, v in lat.items()})


def run_example(pipe, flow: Dict, ex: Dict, sid: Optional[str] = None, policy: str = "hybrid") -> Dict:
    import hashlib
    sid = sid or "flow-%s-%s-%s" % (flow["id"], policy, hashlib.md5(ex["name"].encode()).hexdigest()[:6])
    ctx = dict(ex["context"]); cat_of = pipe.catalog.drop_duplicates("sub_category").set_index("sub_category")["category"].to_dict()
    steps = ex["steps"]; stages: List[Dict] = []; total_reward = 0.0; margin_won = 0.0; outcome = "engaged_click"; ingest = None; cold_id = None
    likely_cat = likely_category(ctx, pipe.cfg.seed) if ex.get("likely_intent") else None
    pipe.store.delete(sid); pipe._session(sid, ctx)
    if ex.get("ingest"):
        spec = ex["ingest"]; hit = pipe.catalog[pipe.catalog.name == spec["name"]]
        import time as _t; t0 = _t.perf_counter()
        if len(hit):  # idempotent: reuse a previously ingested SKU of the same name (and reset its exposure counter)
            cold_id = int(hit.item_id.iloc[0]); ingest = dict(item_id=cold_id, reused=True, llm_used=None, enrichment=json.loads(hit.tags.iloc[0]) if hit.tags.iloc[0] else {})
            pipe.cold[cold_id] = 0
        else:
            r = pipe.add_cold_start_item(**spec); cold_id = r["item_id"]; ingest = dict(item_id=cold_id, reused=False, llm_used=r["llm_used"], enrichment=r["enrichment"])
        ingest.update(ingest_ms=round((_t.perf_counter() - t0) * 1e3, 1), faiss_total=pipe.index.ntotal, n_intent_tags=len(ingest["enrichment"].get("intent_tags", [])))
    for i in range(len(steps) + 1):
        nxt = steps[i] if i < len(steps) else steps[-1]
        tsub = nxt.get("intent_sub"); tcat = cat_of.get(tsub) if tsub else likely_cat
        rec = pipe.recommend(sid, ctx, None, 10, record=False, policy=policy)
        m = _stage_metrics(pipe, rec, tsub, tcat, cold_id); m["stage"] = i; m["target"] = tsub or tcat
        if i < len(steps):
            st = steps[i]; picked = None; src = "feed"
            slate = rec["items"]; seen = {e["item_id"] for e in pipe.store.get(sid)["events"]}
            def match(it): return (it["sub_category"] == tsub) if tsub else (it["category"] == tcat)
            if st.get("target_cold") and cold_id is not None:
                picked = next((it for it in slate if it["item_id"] == cold_id), None)
                if picked is None: src = "catalog"; picked = dict(item_id=cold_id)
            elif not st.get("force_catalog"):
                picked = next((it for it in slate if match(it) and it["item_id"] != cold_id), None)
            if picked is None:
                src = "catalog"   # visitor navigates via search / filter instead of the feed
                pool = pipe.catalog[(pipe.catalog.sub_category == tsub) & (~pipe.catalog.item_id.isin(seen | set(pipe.cold)))] if tsub else \
                    pipe.catalog[(pipe.catalog.category == tcat) & (~pipe.catalog.item_id.isin(seen | set(pipe.cold)))]
                picked = dict(item_id=int(pool.sort_values("popularity", ascending=False).item_id.iloc[0]))
            fb = pipe.feedback(sid, picked["item_id"], st["action"])
            total_reward += fb["reward"]
            if st["action"] == "purchase": margin_won = float(pipe.catalog.iloc[pipe.row_of[picked["item_id"]]].margin); outcome = "first_session_purchase"
            elif st["action"] == "add_to_cart" and outcome != "first_session_purchase": outcome = "add_to_cart"
            elif st["action"] == "bounce": outcome = "cart_abandon_bounce" if outcome == "add_to_cart" else "immediate_bounce"
            m.update(action=st["action"], picked_item=picked["item_id"], picked_name=pipe.catalog.iloc[pipe.row_of[picked["item_id"]]]["name"], picked_source=src,
                     reward=fb["reward"], bandit_updates=fb["bandit_updates"])
        else:
            m.update(action="(end)", picked_item=None, picked_name="", picked_source="", reward=0.0, bandit_updates=int(pipe.bandit.k))
        stages.append(m)
        if i < len(steps) and steps[i]["action"] == "bounce": break
    pipe.store.delete(sid)
    # ---- overall metrics ----
    first_h = next((s["stage"] for s in stages if s["stage_name"] == "hybrid_sasrec_bandit"), None)
    key = "cat_match"   # primary: share of the feed in the visitor's intent category (sub-category match is capped by the MMR diversity penalty)
    t0m, fm = stages[0][key], stages[-1][key]
    sub_t0, sub_f = stages[0]["sub_match"], stages[-1]["sub_match"]
    # intent shift recovery: actions after the shift until the new intent category fills >=40% of the feed
    rec_ev = None; shift = next((j for j in range(1, len(steps)) if steps[j].get("intent_sub") != steps[j - 1].get("intent_sub")), None)
    if shift is not None:
        rec_ev = next((s["stage"] - shift for s in stages if s["stage"] > shift and (s["cat_match"] or 0) >= 0.4), None)
    cold_stages = [s for s in stages if s.get("cold_rank")]
    lat = [s["lat_total"] for s in stages]
    overall = dict(n_stages=len(stages), n_actions=sum(1 for s in stages if s["action"] != "(end)"), outcome=outcome, total_shaped_reward=round(total_reward, 4),
                   margin_won=round(margin_won, 4), match_metric=key, sub_match_t0=None if sub_t0 is None else round(sub_t0, 3), sub_match_final=None if sub_f is None else round(sub_f, 3), match_t0=round(t0m, 3), match_final=round(fm, 3), match_lift=round(fm - t0m, 3),
                   handoff_stage=first_h, first_intent_in_fold=next((s["stage"] for s in stages if (s["above_fold_match"] or 0) > 0), None),
                   min_subcats_above_fold=min(s["subcats_above_fold"] for s in stages), explore_share_t0=round(stages[0]["n_explore"] / 10, 2),
                   explore_share_final=round(stages[-1]["n_explore"] / 10, 2), alpha_t0=stages[0]["alpha"], alpha_final=stages[-1]["alpha"],
                   latency_mean_ms=round(float(np.mean(lat)), 2), latency_max_ms=round(float(np.max(lat)), 2), latency_sum_ms=round(float(np.sum(lat)), 2),
                   feed_pick_rate=round(float(np.mean([s["picked_source"] == "feed" for s in stages if s["picked_source"]])), 2) if any(s["picked_source"] for s in stages) else None,
                   shift_recovery_actions=rec_ev, cold_first_stage=(cold_stages[0]["stage"] if cold_stages else None), cold_best_rank=(min(s["cold_rank"] for s in cold_stages) if cold_stages else None),
                   cold_converted=(bool(ex.get("ingest")) and outcome in ("first_session_purchase", "add_to_cart")),
                   random_baseline_match=round(1 / 8, 4))
    if likely_cat: overall["likely_category"] = likely_cat
    return dict(flow_id=flow["id"], example=ex["name"], context=ctx, ingest=ingest, stages=stages, overall=overall)


def run_all(pipe, only: Optional[List[str]] = None, policy: str = "hybrid") -> Dict:
    snap = _snapshot(pipe.bandit); out = {"flows": []}
    try:
        for f in FLOWS:
            if only and f["id"] not in only: continue
            exs = [run_example(pipe, f, ex, policy=policy) for ex in f["examples"]]
            num = {k: float(np.mean([e["overall"][k] for e in exs])) for k in ("total_shaped_reward", "match_t0", "match_final", "match_lift", "latency_mean_ms", "min_subcats_above_fold")}
            out["flows"].append(dict(id=f["id"], title=f["title"], description=f["description"], examples=exs, aggregate={k: round(v, 3) for k, v in num.items()}))
    finally:
        pipe.bandit.load_state(snap)   # flows are what-if runs: undo their online learning
    allx = [e["overall"] for f in out["flows"] for e in f["examples"]]
    out["overall"] = dict(n_flows=len(out["flows"]), n_examples=len(allx), mean_match_lift=round(float(np.mean([a["match_lift"] for a in allx])), 3),
                          mean_latency_ms=round(float(np.mean([a["latency_mean_ms"] for a in allx])), 2), max_latency_ms=round(float(np.max([a["latency_max_ms"] for a in allx])), 2),
                          purchases=sum(a["outcome"] == "first_session_purchase" for a in allx), min_subcats_above_fold=int(min(a["min_subcats_above_fold"] for a in allx)),
                          all_under_30ms_mean=bool(all(a["latency_mean_ms"] < 30 for a in allx)))
    return out


def plot_flows(res: Dict, cfg):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fl = res["flows"]; fig, ax = plt.subplots(1, len(fl), figsize=(3.6 * len(fl), 3.4), sharey=True); cols = ["#2a6fdb", "#e07b22"]
    for a, f in zip(np.atleast_1d(ax), fl):
        for j, e in enumerate(f["examples"]):
            k = e["overall"]["match_metric"]; y = [s[k] for s in e["stages"]]
            a.plot(range(len(y)), y, marker="o", color=cols[j], label=e["example"][:26])
        a.set_title("%s" % f["id"], fontweight="bold"); a.set_xlabel("stage (events so far)"); a.legend(fontsize=6); a.grid(alpha=.25)
        a.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(ax)[0].set_ylabel("share of feed in intent category")
    fig.suptitle("Intent-category share of the 10-item feed, by stage", fontweight="bold"); fig.tight_layout()
    p = cfg.sub("visualizations") / "flows_intent_match.png"; fig.savefig(p, dpi=160); plt.close(fig); return p


def save(res: Dict, cfg):
    m = cfg.sub("metrics"); (m / "flows.json").write_text(json.dumps(res, indent=2, default=str))
    rows = [dict(flow=f["id"], example=e["example"], stage=s["stage"], **{k: v for k, v in s.items() if k != "stage"}) for f in res["flows"] for e in f["examples"] for s in e["stages"]]
    pd.DataFrame(rows).to_csv(m / "flows_stage_metrics.csv", index=False)
    pd.DataFrame([dict(flow=f["id"], example=e["example"], **e["overall"]) for f in res["flows"] for e in f["examples"]]).to_csv(m / "flows_overall_metrics.csv", index=False)


def main():
    from .pipeline import Pipeline
    cfg = get_config(); setup_logging("flows.log"); pipe = Pipeline(cfg); res = run_all(pipe); save(res, cfg); plot_flows(res, cfg)
    logger.info("flows overall: %s" % res["overall"])
    for f in res["flows"]:
        for e in f["examples"]:
            o = e["overall"]; logger.info("%s | %-32s | %-22s | match %.2f -> %.2f | reward %.2f | handoff@%s | %.1f ms" % (f["id"], e["example"], o["outcome"], o["match_t0"], o["match_final"], o["total_shaped_reward"], o["handoff_stage"], o["latency_mean_ms"]))


if __name__ == "__main__":
    main()
