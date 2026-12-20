"""Compare every model/policy across the 5 end-to-end flows and on offline metrics.

Policies: random, popularity, bandit_only (LinUCB), thompson (linear TS), sasrec_only, hybrid (production: SASRec + bandit + MMR + guardrail).
Every policy is run through the same 10 scripted journeys (src/flows.py) so stage- and flow-level metrics are directly comparable.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from .config import get_config, setup_logging, logger

POLICIES = [("random", "Random"), ("popularity", "Popularity"), ("bandit_only", "LinUCB bandit"), ("thompson", "Thompson sampling"),
            ("sasrec_only", "SASRec only"), ("hybrid", "Hybrid (SASRec + bandit)")]


def _agg(res):
    """Per-flow and overall aggregates for one policy run."""
    out = {"flows": {}}; allx = []
    for f in res["flows"]:
        rows = []
        for e in f["examples"]:
            st = e["stages"]; o = e["overall"]
            rows.append(dict(mean_intent_share=float(np.mean([s["cat_match"] for s in st])), final_intent_share=float(st[-1]["cat_match"]), first_intent_in_fold=o["first_intent_in_fold"],
                             feed_pick_rate=o["feed_pick_rate"], subcats_above_fold=float(np.mean([s["subcats_above_fold"] for s in st])), ild=float(np.mean([s["ild"] for s in st])),
                             latency_ms=o["latency_mean_ms"], cold_best_rank=o["cold_best_rank"], cold_first_stage=o["cold_first_stage"], lift=o["match_lift"]))
        keys = ["mean_intent_share", "final_intent_share", "feed_pick_rate", "subcats_above_fold", "ild", "latency_ms", "lift"]
        agg = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 3) for k in keys}
        fi = [r["first_intent_in_fold"] for r in rows if r["first_intent_in_fold"] is not None]
        agg["first_intent_in_fold"] = round(float(np.mean(fi)), 2) if fi else None
        agg["cold_surfaced"] = sum(r["cold_first_stage"] is not None for r in rows) if f["id"] == "F5" else None
        out["flows"][f["id"]] = agg; allx += rows
    keys = ["mean_intent_share", "final_intent_share", "feed_pick_rate", "subcats_above_fold", "ild", "latency_ms", "lift"]
    out["overall"] = {k: round(float(np.mean([r[k] for r in allx if r[k] is not None])), 3) for k in keys}
    return out


def main():
    from .pipeline import Pipeline
    from . import flows
    from .evaluate import run_ranking
    cfg = get_config(); setup_logging("model_comparison.log"); pipe = Pipeline(cfg)
    ev = json.loads((cfg.sub("metrics") / "evaluation.json").read_text()); ope = ev["ope"]["policies"]; base = ev["ope"]["logging_policy"]; regret = ev["regret_final"]
    res = {}
    order = [p for p in POLICIES if p[0] == "hybrid"] + [p for p in POLICIES if p[0] != "hybrid"]   # hybrid first == identical to src.flows output
    for key, label in order:
        logger.info("running policy %s" % key)
        fl = flows.run_all(pipe, policy=key)
        if key == "hybrid": flows.save(fl, cfg); flows.plot_flows(fl, cfg)   # single source of truth for flows.json / flow plots
        rk = run_ranking(cfg, pipe, 600, policy=key)
        # latency at stage>=1 (2 events) and t=0
        import time
        ctx = dict(utm_source="tiktok", utm_campaign="influencer_drop", referrer="tiktok.com", device_os="ios", geo_region="us-west", hour_of_day=20)
        ev2 = [dict(item_id=5, action="view", ts=0.0), dict(item_id=53, action="dwell_10s", ts=12.0)]; lat = {}
        for nm, evs in (("t0", []), ("t2", ev2)):
            for _ in range(20): pipe.recommend("lat", ctx, evs, 10, record=False, policy=key)
            v = [pipe.recommend("lat", ctx, evs, 10, record=False, policy=key)["latency_ms"]["total"] for _ in range(150)]
            lat[nm] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99))}
        pipe.store.delete("lat")
        res[key] = dict(label=label, flows=_agg(fl)["flows"], overall=_agg(fl)["overall"], flow_detail=fl,
                        ranking={k: rk[k] for k in ("hybrid_slate_HR@10", "hybrid_slate_NDCG@10", "catalog_coverage", "intra_list_diversity", "mean_subcats_above_fold", "pct_slates_ge3_subcats")}, latency=lat)
    ope_map = {"random": "Uniform random", "popularity": "Global best arm (non-contextual)", "bandit_only": "LinUCB bandit (t=0)", "thompson": "Thompson sampling (t=0)"}
    for k, name in ope_map.items():
        p = ope[name]; res[k]["ope_t0"] = dict(bounce_dr=p["bounce_rate"]["DR"], cvr_dr=p["cvr"]["DR"], bounce_snips=p["bounce_rate"]["SNIPS"], cvr_snips=p["cvr"]["SNIPS"],
                                                 sim_true_bounce=p["simulated_true_bounce_rate"], ess=p["bounce_rate"]["ess"], policy_name=name)
    res["hybrid"]["ope_t0"] = dict(res["bandit_only"]["ope_t0"], note="hybrid serves the LinUCB slate at t=0")
    res["sasrec_only"]["ope_t0"] = dict(note="not applicable: SASRec needs history; at t=0 it falls back to popularity")
    for k, r in regret.items():
        key = {"LinUCB (alpha decay)": "bandit_only", "Thompson": "thompson", "Random": "random"}[k]; res[key]["cum_regret_6000"] = r
    res["_logging_policy"] = base; res["_next_item"] = {"sasrec_next_item_HR@10": ev["ranking"]["sasrec_next_item_HR@10"], "sasrec_next_item_NDCG@10": ev["ranking"]["sasrec_next_item_NDCG@10"]}
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "flow_detail"} if isinstance(v, dict) and "flow_detail" in v else v) for k, v in res.items()}
    (cfg.sub("metrics") / "model_comparison.json").write_text(json.dumps(slim, indent=2, default=str))
    # per-stage comparison file for appendix
    rows = []
    for key, label in POLICIES:
        for f in res[key]["flow_detail"]["flows"]:
            for e in f["examples"]:
                for s in e["stages"]: rows.append(dict(policy=key, flow=f["id"], example=e["example"], stage=s["stage"], cat_match=s["cat_match"], sub_match=s["sub_match"], subcats_above_fold=s["subcats_above_fold"],
                                                       n_explore=s["n_explore"], ild=s["ild"], lat_total=s["lat_total"], cold_rank=s.get("cold_rank")))
    pd.DataFrame(rows).to_csv(cfg.sub("metrics") / "model_comparison_stage_metrics.csv", index=False)
    pd.DataFrame([dict(policy=k, label=l, **res[k]["overall"], **{"hr10": res[k]["ranking"]["hybrid_slate_HR@10"], "ndcg10": res[k]["ranking"]["hybrid_slate_NDCG@10"], "p99_t2_ms": res[k]["latency"]["t2"]["p99"]}) for k, l in POLICIES]).to_csv(cfg.sub("metrics") / "model_comparison_overall.csv", index=False)
    plot(res, cfg)
    for k, l in POLICIES: logger.info("%-26s overall %s | HR@10 %.3f | p99(t2) %.1f ms" % (l, res[k]["overall"], res[k]["ranking"]["hybrid_slate_HR@10"], res[k]["latency"]["t2"]["p99"]))


def plot(res, cfg):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["#9aa5b1", "#c9a227", "#2a6fdb", "#7b5ea7", "#2e9e6b", "#e07b22"]; fl = ["F1", "F2", "F3", "F4", "F5"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 1.3]})
    w = 0.13
    for j, (k, l) in enumerate(POLICIES):
        ax[0].bar(np.arange(5) + (j - 2.5) * w, [res[k]["flows"][f]["mean_intent_share"] for f in fl], w, label=l, color=cols[j])
        ax[1].bar(j, res[k]["overall"]["mean_intent_share"], 0.7, color=cols[j]); ax[1].text(j, res[k]["overall"]["mean_intent_share"] + .01, "%.2f" % res[k]["overall"]["mean_intent_share"], ha="center", fontsize=8)
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels(fl); ax[0].set_ylabel("mean intent-category share of feed (over stages)"); ax[0].set_title("By flow", fontweight="bold"); ax[0].legend(fontsize=7, ncol=3)
    ax[1].set_xticks(range(6)); ax[1].set_xticklabels(["Rnd", "Pop", "UCB", "TS", "SAS", "Hyb"]); ax[1].set_title("All 10 journeys", fontweight="bold")
    for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(cfg.sub("visualizations") / "model_comparison_flows.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
