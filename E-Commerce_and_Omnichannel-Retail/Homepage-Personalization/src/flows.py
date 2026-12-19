"""End-to-end flow scenarios: 4 flows x 2 examples, each run through all stages with stage-level metrics.

Flows
  1. long_term_loyalist  - stable taste, homepage load for two different power shoppers
  2. session_shift       - shopper browses a favourite category, then shifts to a new one (real-time intent)
  3. bopis               - omnichannel shopper, online+store vs. BOPIS-only at two different stores
  4. cold_start          - anonymous visitors who warm up with a few clicks
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.ranking.reranker import Objective

FLOW_ORDER = ["long_term_loyalist", "session_shift", "bopis", "cold_start"]


def _last_hist(eng: Any) -> Dict[int, List[int]]:
    ev = eng.data["events"]
    out: Dict[int, List[int]] = {}
    for r in np.where(ev["hist_len"] >= 5)[0]:
        out[int(ev["user"][r])] = [int(h) - 1 for h in ev["hist"][r] if h > 0]
    return out


def build_flows(eng: Any) -> List[Dict[str, Any]]:
    """Define the flows and their examples (users, stores, scripted sessions) from the loaded dataset."""
    d = eng.data
    u, it = d["user"], d["item"]
    names, cats = d["category_names"], it["cat"]
    warm_pop = it["pop"] * (~it["is_new"])
    hist = _last_hist(eng)

    def popular(cat: int, n: int) -> List[int]:
        return [int(i) for i in np.argsort(-(warm_pop * (cats == cat)))[:n]]

    def top_cats(user: int) -> List[int]:
        return [int(c) for c in np.argsort(-u["aff_true"][user])]

    def pick(mask: np.ndarray, key: np.ndarray, n: int, need_hist: bool = False, distinct_store: bool = False) -> List[int]:
        out: List[int] = []
        for x in np.argsort(-key):
            if not mask[x] or (need_hist and int(x) not in hist):
                continue
            if distinct_store and any(u["store"][x] == u["store"][o] for o in out):
                continue
            out.append(int(x))
            if len(out) == n:
                break
        return out

    seg = u["seg"]
    aff_max = u["aff_true"].max(1)
    loyal = pick(seg == 0, aff_max, 2, need_hist=True)
    mid = pick((seg <= 1) & (aff_max > 0.25) & (aff_max < 0.6), aff_max, 2)
    bopis_users = pick((seg == 2) & (u["has_local_store"] == 1), aff_max, 2, need_hist=True, distinct_store=True)
    cold_users = [int(x) for x in np.where(seg == 3)[0][:2]]

    flows: List[Dict[str, Any]] = []
    flows.append({
        "id": "long_term_loyalist", "title": "Flow 1 - Long-term loyalist",
        "description": "Stable taste and a session consistent with it. Expect high pCTR, Top Picks concentrated in "
                       "the favourite categories, and MMR keeping some variety.",
        "examples": [{"title": f"Example {k + 1}: user #{x} ({names[top_cats(x)[0]]} fan)", "user_id": x, "store_id": int(u["store"][x]),
                      "steps": [{"label": "Homepage load (history + recent session)", "session": hist[x], "bopis_only": False}]}
                     for k, x in enumerate(loyal)]})
    shift_examples = []
    for k, x in enumerate(mid):
        a, b = top_cats(x)[0], top_cats(x)[3]
        sa, sb = popular(a, 4), popular(b, 6)
        shift_examples.append({
            "title": f"Example {k + 1}: user #{x} ({names[a]} -> {names[b]})", "user_id": x, "store_id": int(u["store"][x]),
            "target_category": names[b],
            "steps": [{"label": f"Browsing favourite category ({names[a]})", "session": sa, "bopis_only": False},
                      {"label": f"Shifts intent: 6 clicks in {names[b]}", "session": (sa + sb)[-10:], "bopis_only": False}]})
    flows.append({"id": "session_shift", "title": "Flow 2 - Real-time session shift",
                  "description": "Clicks move the user's intent to a new category. The session encoder should move "
                                 "retrieval and the Continue carousel toward the new category within one request.",
                  "examples": shift_examples})
    flows.append({
        "id": "bopis", "title": "Flow 3 - Omnichannel BOPIS shopper",
        "description": "Same user, same session, first with online + store fulfilment and then BOPIS-only. Hard rules must "
                       "shrink the candidate set to items in stock at the local store.",
        "examples": [{"title": f"Example {k + 1}: user #{x} at store #{int(u['store'][x])}", "user_id": x, "store_id": int(u["store"][x]),
                      "steps": [{"label": "Online + store fulfilment", "session": hist[x], "bopis_only": False},
                                {"label": "BOPIS only (pick up today)", "session": hist[x], "bopis_only": True}]}
                     for k, x in enumerate(bopis_users)]})
    cold_examples = []
    for k, x in enumerate(cold_users):
        c = [7, 8][k]  # warm-up category differs by example
        cold_examples.append({
            "title": f"Example {k + 1}: anonymous visitor #{x} warming up in {names[c]}", "user_id": x, "store_id": int(u["store"][x]),
            "context": {"device": 2 if k else 0, "tod": 3 if k else 1, "channel": 1 if k else 0},
            "steps": [{"label": "First visit: no history, no session", "session": [], "bopis_only": False},
                      {"label": f"After 4 clicks in {names[c]}", "session": popular(c, 4), "bopis_only": False}]})
    flows.append({"id": "cold_start", "title": "Flow 4 - Cold-start visitor",
                  "description": "No long-term signal. Retrieval relies on context and content; the page should warm up as "
                                 "clicks arrive, while Thompson Sampling surfaces zero-interaction new arrivals.",
                  "examples": cold_examples})
    return flows


def _summarize_step(eng: Any, ex: Dict[str, Any], step: Dict[str, Any], obj: Objective) -> Dict[str, Any]:
    out = eng.recommend(ex["user_id"], ex["store_id"], step["bopis_only"], step["session"], obj, True,
                        ex.get("context"), with_gates=False, trace=True)
    page = [i for c in out["carousels"] for i in c["items"]]
    cat_share = Counter(i["category"] for i in page)
    target = ex.get("target_category")
    res = {
        "label": step["label"], "session_items": [eng.item_info(i)["name"] for i in step["session"]],
        "bopis_only": step["bopis_only"], "latency_ms": out["latency_ms"], "funnel": out["funnel"], "trace": out["trace"],
        "page_category_share": {k: v / max(len(page), 1) for k, v in cat_share.most_common()},
        "target_category_share_page": (cat_share.get(target, 0) / max(len(page), 1)) if target else None,
        "target_category_share_continue": (np.mean([i["category"] == target for i in out["carousels"][0]["items"]])
                                           if target and out["carousels"] else None),
        "carousels": [{"id": c["id"], "title": c["title"], "items": [
            {k: i[k] for k in ("item_id", "name", "category", "price", "badge", "is_new_arrival", "score")}
            | {"pCTR": i["probs"]["pCTR"], "pCVR": i["probs"]["pCVR"], "pReturn": i["probs"]["pReturn"]}
            for i in c["items"]]} for c in out["carousels"]]}
    res["target_category_share_continue"] = None if res["target_category_share_continue"] is None else float(res["target_category_share_continue"])
    return res


def run_flows(eng: Any, pm: Optional[Any] = None) -> Dict[str, Any]:
    """Run every flow/example/step; aggregates per-flow metrics and optionally writes ``flow_results.json``."""
    obj = eng.objective
    p0 = eng.presets[0]
    for _ in range(3):  # warm the traced code path so the first example is not penalised by one-off kernel setup
        eng.recommend(p0["user_id"], p0["store_id"], False, p0["initial_session"], trace=True)
    torch.manual_seed(int(eng.cfg["seed"]))  # Thompson Sampling is stochastic; seed so flow results are reproducible
    result: Dict[str, Any] = {"flows": []}
    for fl in build_flows(eng):
        agg: List[Dict[str, float]] = []
        examples = []
        for ex in fl["examples"]:
            steps = [_summarize_step(eng, ex, s, obj) for s in ex["steps"]]
            for s in steps:
                a, r = s["trace"]["assembly"], s["trace"]["rules"]
                agg.append({"latency_ms": s["latency_ms"]["total"], "pass_rate": r["pass_rate"],
                            "page_gini_simpson": a["page_gini_simpson"], "new_arrivals": a["new_arrivals"],
                            "mean_pCTR": float(np.mean([v["mean_pCTR"] for v in a["per_carousel"].values()])),
                            "expected_net_margin": float(sum(v["expected_net_margin"] for v in a["per_carousel"].values())),
                            "bopis_pickup_share": a["per_carousel"]["bopis"]["store_pickup_share"],
                            "duplicates": a["duplicates"]})
            examples.append({**{k: v for k, v in ex.items() if k != "steps"}, "steps": steps,
                             "segment": eng.data["segment_names"][int(eng.data["user"]["seg"][ex["user_id"]])]})
        result["flows"].append({"id": fl["id"], "title": fl["title"], "description": fl["description"], "examples": examples,
                                "aggregate": {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}})
    if pm is not None:
        with open(pm.metric("flow_results.json"), "w") as f:
            json.dump(result, f, indent=2, default=float)
    return result


def main() -> None:
    """CLI: ``python -m src.flows`` writes outputs/metrics/flow_results.json."""
    from src.engine import Engine
    from src.utils.paths import PathManager, load_config
    cfg = load_config()
    pm = PathManager(cfg)
    res = run_flows(Engine(cfg, pm), pm)
    for fl in res["flows"]:
        print(fl["title"], {k: round(v, 3) for k, v in fl["aggregate"].items()})


if __name__ == "__main__":
    main()
