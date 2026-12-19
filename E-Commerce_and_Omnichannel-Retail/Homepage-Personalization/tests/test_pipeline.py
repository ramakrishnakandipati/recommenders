"""Tests for omnichannel rules, MMR, carousel dedup, metrics and artifact generation."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.metrics import gini_simpson, run_offline_eval
from src.evaluation.visualizer import render_all
from src.ranking.reranker import Objective, mmr_select, _mmr_core, thompson_scores


def _rec(eng, preset="loyalist", **kw):
    p = next(x for x in eng.presets if x["preset_id"] == preset)
    return p, eng.recommend(p["user_id"], kw.pop("store", p["store_id"]), kw.pop("bopis", p["bopis_only"]),
                            kw.pop("session", p["initial_session"]), **kw)


def test_bopis_only_returns_items_in_local_store_stock(tiny_env):
    _, _, eng = tiny_env
    p, out = _rec(eng, "bopis", bopis=True)
    assert out["carousels"]
    for c in out["carousels"]:
        for it in c["items"]:
            assert eng.data["item"]["store_stock"][p["store_id"], it["item_id"]] > 0
            assert it["store_pickup"]


def test_every_item_is_available_online_or_in_store(tiny_env):
    _, _, eng = tiny_env
    _, out = _rec(eng)
    for c in out["carousels"]:
        for it in c["items"]:
            assert it["ships_online"] or it["store_pickup"]
            assert it["badge"] != "Unavailable"
    bopis_car = next(c for c in out["carousels"] if c["id"] == "bopis")
    assert all(i["store_pickup"] for i in bopis_car["items"])


def test_cross_carousel_deduplication(tiny_env):
    _, _, eng = tiny_env
    for preset in ("loyalist", "shifter", "bopis", "cold"):
        _, out = _rec(eng, preset)
        ids = [i["item_id"] for c in out["carousels"] for i in c["items"]]
        assert len(ids) == len(set(ids)) > 0
        assert out["funnel"]["displayed"] == len(ids)


def test_recently_purchased_durable_items_are_suppressed(tiny_env):
    _, _, eng = tiny_env
    durable = np.where(eng.data["item"]["durable"])[0]
    _, base = _rec(eng)
    shown = [i["item_id"] for c in base["carousels"] for i in c["items"] if eng.data["item"]["durable"][i["item_id"]]]
    if not shown:
        pytest.skip("no durable items displayed in this tiny catalog")
    _, out = _rec(eng, purchased=shown)
    now = {i["item_id"] for c in out["carousels"] for i in c["items"]}
    assert not (now & set(shown))
    assert durable.size > 0


def test_funnel_is_monotonic_and_latency_reported(tiny_env):
    _, _, eng = tiny_env
    _, out = _rec(eng)
    f = out["funnel"]
    assert f["retrieved"] >= f["after_inventory"] >= f["after_geo_fence"] >= f["after_purchase_suppression"] >= f["displayed"] > 0
    assert {"user_encoding", "retrieval", "business_rules", "mmoe_scoring", "rerank_assembly", "total"} <= set(out["latency_ms"])
    assert set(out["expert_gates"]) == {"pCTR", "pATC", "pCVR", "pReturn", "pRetention"}


def test_mmr_increases_diversity_over_pure_relevance(tiny_env):
    _, _, eng = tiny_env
    gs_pure, gs_mmr = [], []
    for preset in ("loyalist", "shifter", "bopis", "cold"):
        for mmr, acc in ((False, gs_pure), (True, gs_mmr)):
            _, out = _rec(eng, preset, mmr=mmr, objective=Objective.from_cfg(eng.cfg).update({"mmr_lambda": 0.3}))
            items = next(c for c in out["carousels"] if c["id"] == "top_picks")["items"]
            acc.append(gini_simpson([i["category_id"] for i in items]))
    assert np.mean(gs_mmr) >= np.mean(gs_pure)


def test_mmr_select_graph_matches_eager_and_respects_mask():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)
    n = 200
    rel = torch.randn(n, device=dev)
    e = torch.nn.functional.normalize(torch.randn(n, 16, device=dev), dim=1)
    sim, allowed = e @ e.T, torch.rand(n, device=dev) > 0.3
    a = mmr_select(rel, sim, 10, 0.6, allowed)
    idx, val = _mmr_core(rel, sim, torch.tensor(0.6, device=dev), allowed, 10)
    assert a.tolist() == idx[val > -float("inf")].tolist()
    assert allowed[a].all() and len(set(a.tolist())) == len(a)
    assert mmr_select(rel, sim, 10, 0.6, torch.zeros(n, dtype=torch.bool, device=dev)).numel() == 0
    pure = mmr_select(rel, sim, 5, 1.0, allowed)
    assert pure.tolist() == rel.masked_fill(~allowed, -1e9).topk(5).indices.tolist()


def test_thompson_sampling_variance_grows_with_exploration():
    p = torch.full((4000,), 0.2)
    lo, hi = thompson_scores(p, 0.0).std(), thompson_scores(p, 1.0).std()
    assert hi > lo * 2


def test_cold_start_items_are_never_in_training_events(tiny_env):
    _, _, eng = tiny_env
    ev, sp = eng.data["events"], eng.data["split"]
    assert not eng.data["item"]["is_new"][ev["item"][sp == 0]].any()


def test_metrics_and_visual_artifacts_are_generated(tiny_env):
    cfg, pm, eng = tiny_env
    summary = run_offline_eval(eng, pm, cfg)
    for name in ("offline_eval_summary.json", "task_metrics.csv", "two_tower_history.csv", "mmoe_history.csv",
                 "latency_benchmarks.json"):
        assert pm.metric(name).exists(), name
    s = json.loads(pm.metric("offline_eval_summary.json").read_text())
    for k in ("recall@50", "recall@200", "recall@500", "cold_start_recall@50"):
        assert k in s["retrieval"]
    assert {"catalog_coverage", "gini_diversity", "net_margin@10"} <= set(s["homepage"])
    assert {"p50", "p95", "p99"} <= set(json.loads(pm.metric("latency_benchmarks.json").read_text())["total"])
    assert len(pd.read_csv(pm.metric("task_metrics.csv"))) == 5
    assert s["retrieval"]["recall@500"] > s["retrieval"]["random_recall@500"]
    render_all(eng, pm, cfg)
    plots = ["two_tower_training_curves", "mmoe_multitask_loss_and_auc", "mmoe_roc_pr_curves",
             "mmr_diversity_vs_margin_tradeoff", "inference_latency_breakdown"]
    feats = ["item_embedding_umap_categories", "cold_vs_warm_item_alignment", "user_session_intent_drift",
             "mmoe_expert_gate_heatmap", "omnichannel_feature_distributions"]
    assert all(pm.plot(f"{n}.png").stat().st_size > 5000 for n in plots)
    assert all(pm.feature_viz(f"{n}.png").stat().st_size > 5000 for n in feats)
    for n in ("pipeline.log", "training_audit.jsonl", "eval_audit.jsonl"):
        assert pm.log(n).exists(), n
    for n in ("two_tower_best.pt", "mmoe_best.pt", "catalog_gpu.index", "item_embeddings.npy", "encoders.pkl"):
        assert pm.model(n).exists(), n
    assert summary["retrieval_backend"] in ("faiss-gpu", "torch-cuda", "faiss-cpu")
