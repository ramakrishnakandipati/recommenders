"""Pytest suite: utility math, GPU model forward passes, fairness/liquidity/DPP/GSP invariants, LLM fallback, Flask contracts."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from src.config import load_settings, out_dir
from src.models.ple_ranker import TASKS, PLERanker, multitask_loss
from src.models.two_tower import TwoTower, VectorIndex
from src.ranking import constrained_reranker as cr
from src.ranking.pipeline import FeedPipeline, RankRequest, gini
from src.ranking.utility import compute_utility, net_margin
from src.utils.device import get_device
from src.utils.llm_client import LLMClient, clamp_weights, extract_json, normalize_base_url

DEV = get_device()
CFG = load_settings()
W = {"w_ctr": 0.4, "w_margin": 0.4, "w_gmv": 0.3, "w_repeat": 0.2, "lambda_eta": 0.15}


@pytest.fixture(scope="session")
def pipe() -> FeedPipeline:
    if not (out_dir("models") / "ple.pt").exists():
        from src.models.train import main
        main()
    return FeedPipeline.load()


# ---------------------------------------------------------------- utility math
def test_net_margin_identity():
    nm = net_margin(torch.tensor([200.0]), torch.tensor([0.2]), torch.tensor([5.0]), torch.tensor([12.0]))
    assert nm.item() == pytest.approx(200 * 0.2 - 5 - 12)


def test_utility_hand_calculation():
    t = lambda x: torch.tensor([x])
    u = compute_utility(t(0.3), t(0.2), t(0.1), t(0.4), t(100.0), t(0.25), t(2.0), t(8.0), t(0.5), W, normalize=False)
    nm = 100 * 0.25 - 2 - 8
    expect = 0.4 * 0.3 + 0.4 * (0.2 * 0.9 * nm) + 0.3 * (0.2 * 100) + 0.2 * 0.4 - 0.15 * 0.5
    assert u.utility.item() == pytest.approx(expect, rel=1e-5)
    assert u.net_margin.item() == pytest.approx(nm)


def test_higher_cancel_lowers_utility():
    t = lambda x: torch.tensor([x, x])
    u = compute_utility(t(0.3), t(0.3), torch.tensor([0.05, 0.6]), t(0.3), t(150.0), t(0.2), t(0.0), t(10.0), t(0.1), W, normalize=False)
    assert u.utility[0] > u.utility[1]


def test_gini_bounds():
    assert gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)
    assert gini(np.r_[np.zeros(99), 1.0]) > 0.98


# ------------------------------------------------------------------- GPU models
def _ple():
    return PLERanker(27, [3, 6, 6, 4, 6, 4, 3], 32, 2, 2, 2).to(DEV)


def test_ple_heads_and_finite_loss_on_device():
    m, B = _ple(), 64
    num, cat = torch.randn(B, 27, device=DEV), torch.zeros(B, 7, dtype=torch.long, device=DEV)
    slot = torch.randint(1, 21, (B,), device=DEV)
    o = m(num, cat, slot)
    assert all(o[t].shape == (B,) for t in TASKS) and o["ctr_obs"].shape == (B,)
    y = {k: (torch.rand(B, device=DEV) > 0.5).float() for k in ("click", "book", "cancel", "completed", "repeat")}
    y["log_gmv"] = torch.randn(B, device=DEV)
    L = multitask_loss(o, y, {t: 1.0 for t in TASKS})
    assert torch.isfinite(L["total"]); L["total"].backward()
    assert next(m.parameters()).device.type == DEV.type


def test_pal_position_tower_inactive_at_inference():
    m = _ple().eval()
    num, cat = torch.randn(16, 27, device=DEV), torch.zeros(16, 7, dtype=torch.long, device=DEV)
    a, b = m(num, cat, torch.ones(16, dtype=torch.long, device=DEV)), m(num, cat, torch.full((16,), 20, device=DEV))
    assert torch.allclose(a["ctr"], b["ctr"])          # relevance logit is slot-independent
    assert not torch.allclose(a["ctr_obs"], b["ctr_obs"])  # the observed-click logit is position dependent
    p = m.predict(num, cat)
    assert torch.allclose(p["pCTR"], torch.sigmoid(a["ctr"]), atol=1e-6)


def test_two_tower_forward_unit_norm():
    m = TwoTower(50, 40, 7, 13, 32).to(DEV)
    u, v = m(torch.randn(8, 7, device=DEV), torch.zeros(8, 5, dtype=torch.long, device=DEV), torch.randn(8, 13, device=DEV), torch.zeros(8, 4, dtype=torch.long, device=DEV))
    assert torch.allclose(u.norm(dim=1), torch.ones(8, device=DEV), atol=1e-4) and u.shape == (8, 32)


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_vector_index_matches_bruteforce_and_is_fast(backend):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(1200, 64)).astype(np.float32); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx = VectorIndex(backend).build(emb)
    q = emb[:5] + 0.01
    allowed = torch.as_tensor(rng.random(1200) > 0.5)
    sc, ids = idx.search(torch.from_numpy(q), 200, allowed.to(DEV) if idx.backend.startswith("torch") else allowed)
    for r in range(5):
        bf = np.argsort(-(emb @ q[r]) + 1e9 * (~allowed.numpy()))[:200]
        assert len(set(bf) & set(ids[r][ids[r] >= 0])) >= 195
        assert allowed.numpy()[ids[r][ids[r] >= 0]].all()  # pre-filter honoured
    t = time.perf_counter()
    for _ in range(20): idx.search(torch.from_numpy(q[:1]), 200)
    assert (time.perf_counter() - t) / 20 * 1000 < 15


# -------------------------------------------------------------- constrained re-ranker
def _dual(n=10, cold=None):
    tgt = np.full(n, 1.0 / n)
    return cr.DualState(tgt, np.full(n, 1.0 / n), np.zeros(n, bool) if cold is None else cold, DEV, eta=0.5, mu_cap=3.0, decay=0.9)


def test_dual_multiplier_rises_for_underexposed_and_is_capped():
    d, prev = _dual(), 0.0
    for _ in range(30):  # seller 0 never shown; others share exposure
        d.update(torch.arange(1, 10, device=DEV), torch.ones(9, device=DEV))
        assert d.mu[0].item() >= prev - 1e-9; prev = d.mu[0].item()
    assert d.mu[0].item() > 1.0 and d.mu.max().item() <= 3.0 + 1e-6
    assert d.mu[1].item() < d.mu[0].item()
    for _ in range(50): d.update(torch.arange(10, device=DEV), torch.ones(10, device=DEV))
    assert d.mu[0].item() <= 3.0


def test_fairness_bonus_scales_with_strength_and_cold_flag():
    cold = np.zeros(10, bool); cold[3] = True
    d = _dual(cold=cold); d.mu = torch.ones(10, device=DEV)
    ids = torch.arange(10, device=DEV)
    assert torch.all(cr.fairness_bonus(d, ids, 0.0, 0.15, 0.25) == 0)
    b = cr.fairness_bonus(d, ids, 1.0, 0.15, 0.25)
    assert b[3] > b[0] and b[0].item() == pytest.approx(0.15)


def test_liquidity_bonus_only_when_distressed_and_in_stock():
    hours = torch.tensor([10.0, 10.0, 100.0, 47.9, 48.0], device=DEV); inv = torch.tensor([3.0, 0.0, 3.0, 2.0, 2.0], device=DEV)
    tr = torch.full((5,), 0.1, device=DEV)
    b, pen, dist = cr.liquidity_terms(hours, inv, tr, tr, 0.8, CFG)
    assert dist.tolist() == [True, False, False, True, False]
    assert (b > 0).tolist() == dist.tolist() and b[0] > b[3]  # closer to expiry -> larger boost


def test_scarcity_throttle_only_for_last_unit_overloaded_seller():
    hours = torch.full((3,), 200.0, device=DEV); inv = torch.tensor([1.0, 1.0, 5.0], device=DEV)
    tr, tg = torch.tensor([0.3, 0.1, 0.3], device=DEV), torch.full((3,), 0.1, device=DEV)
    _, pen, _ = cr.liquidity_terms(hours, inv, tr, tg, 0.4, CFG)
    assert (pen > 0).tolist() == [True, False, False]


def test_dpp_diversity_beats_topk_and_lambda0_is_identity():
    g = torch.Generator().manual_seed(0)
    n = 60
    cat = torch.randint(0, 3, (n,), generator=g).to(DEV); pt = torch.randint(0, 3, (n,), generator=g).to(DEV); sz = torch.randint(0, 4, (n,), generator=g).to(DEV)
    score = torch.randn(n, generator=g).to(DEV) + (cat == 0).float() * 1.5  # relevance concentrated in category 0
    S = cr.similarity_matrix(cat, pt, sz, (1.0, 0.6, 0.8))
    topk = torch.argsort(score, descending=True)[:10].tolist()
    assert cr.dpp_greedy(score, S, 10, 0.0) == topk
    dpp = cr.dpp_greedy(score, S, 10, 0.9)
    assert len(set(dpp)) == 10 and cr.intra_list_diversity(S, dpp) > cr.intra_list_diversity(S, topk)
    assert cr.intra_list_diversity(S, cr.mmr_greedy(score, S, 10, 0.6)) > cr.intra_list_diversity(S, topk)


def test_gsp_guardrail_and_second_price():
    bid = torch.tensor([5.0, 2.0, 1.5, 0.0, 1.0], device=DEV); ctr = torch.tensor([0.30, 0.25, 0.20, 0.5, 0.2], device=DEV)
    cvr = torch.tensor([0.002, 0.1, 0.1, 0.1, 0.1], device=DEV); q = torch.tensor([0.9, 0.8, 0.7, 0.9, 0.1], device=DEV)
    r = cr.gsp_auction(bid, ctr, cvr, q, 2, 0.01, 0.35)
    assert 0 not in r.winners and 4 not in r.winners and 3 not in r.winners  # low-CVR, low-quality and non-sponsored all excluded
    assert r.winners == [1, 2] and r.rejected_by_guardrail == 2
    assert r.prices[0] == pytest.approx(1.5 * 0.20 / 0.25, rel=1e-5) and r.prices[0] <= 2.0  # pays the min bid to keep rank 1


def test_blend_ads_positions():
    feed = cr.blend_ads(list(range(20)), [100, 101], [3, 8], 20)
    assert len(feed) == 20 and feed[2] == (100, True) and feed[7] == (101, True) and sum(a for _, a in feed) == 2


# ------------------------------------------------------------------- pipeline
def test_rank_waterfall_and_decomposition(pipe):
    r = pipe.rank(RankRequest(user_id=11, lead_days=1.0))
    w = r["waterfall"]
    assert w["all"] >= w["after_geo"] >= w["after_availability"] >= w["after_retrieval"] >= w["after_ranking"] == 20
    ids = [i["listing_id"] for i in r["items"]]
    assert len(set(ids)) == 20
    for k in ("pCTR", "pCVR", "pCancel", "e_gmv", "net_margin", "fairness_bonus", "liquidity_bonus"):
        assert k in r["items"][0]
    assert all(0 <= i["pCTR"] <= 1 and 0 <= i["pCancel"] <= 1 for i in r["items"])
    assert all(i["inventory"] > 0 for i in r["items"])
    assert set(r["latency_ms"]) >= {"stage1_geo_faiss", "stage2_ple_gpu", "stage3_utility", "stage4_constrained_rerank", "total"}


def test_ads_only_in_ad_slots_and_pass_guardrail(pipe):
    for u in range(0, 200, 25):
        for it in pipe.rank(RankRequest(user_id=u))["items"]:
            if it["is_ad"]:
                assert it["rank"] in CFG.ads.slots and "Sponsored" in it["badges"] and it["pCVR"] >= CFG.ads.min_pcvr


def test_fairness_strength_boosts_cold_start_items(pipe):
    pipe.reset_state()
    lo = sum(i["is_cold"] for u in range(40) for i in pipe.rank(RankRequest(user_id=u, weights={"fairness_strength": 0.0}))["items"])
    hi = sum(i["is_cold"] for u in range(40) for i in pipe.rank(RankRequest(user_id=u, weights={"fairness_strength": 1.0}))["items"])
    assert hi > lo


def test_liquidity_boost_promotes_distressed_inventory(pipe):
    lo = sum("Distressed <48h" in i["badges"] for u in range(40) for i in pipe.rank(RankRequest(user_id=u, weights={"liquidity_boost": 0.0}))["items"][:10])
    hi = sum("Distressed <48h" in i["badges"] for u in range(40) for i in pipe.rank(RankRequest(user_id=u, weights={"liquidity_boost": 1.0}))["items"][:10])
    assert hi >= lo


def test_simulation_balanced_beats_relevance_on_cold_share_and_margin(pipe):
    a, b = pipe.simulate("pure_relevance", n_sessions=60), pipe.simulate("balanced", n_sessions=60)
    assert b["cold_start_exposure_share"] > a["cold_start_exposure_share"] and b["net_margin"] > a["net_margin"]
    assert 0 <= b["exposure_gini"] <= 1 and 0 <= b["fill_rate"] <= 1


# -------------------------------------------------------------------- LLM client
def test_llm_unreachable_falls_back_to_mock_quickly():
    c = LLMClient(base_url="http://127.0.0.1:9", force_mock=False)
    t = time.perf_counter()
    assert c.status()["mode"] == "mock" and time.perf_counter() - t < 5
    r = c.policy_from_text("Maximize weekend hotel fill rate in Miami without hurting cancellation rate", {"liquidity_boost": 0.4, "lambda_eta": 0.15})
    assert r["mode"] == "mock" and r["weights"]["liquidity_boost"] > 0.4 and r["weights"]["lambda_eta"] > 0.15
    assert c.analyze_listing({"base_price": 120, "description": "renovated rooftop"}, None)["mode"] == "mock"


def test_llm_helpers():
    assert normalize_base_url("http://127.0.0.1:1234") == "http://127.0.0.1:1234/v1"
    assert normalize_base_url("http://x/v1/") == "http://x/v1"
    assert extract_json('Sure!\n```json\n{"a": 1,}\n```') == {"a": 1}
    assert clamp_weights({"w_gmv": 7, "bogus": 1, "w_ctr": -2}) == {"w_gmv": 1.0, "w_ctr": 0.0}


# ----------------------------------------------------------------------- Flask
@pytest.fixture()
def client(pipe):
    from src.api.app import create_app
    return create_app(pipeline=pipe, llm=LLMClient(force_mock=True)).test_client()


def test_health_and_docs(client):
    h = client.get("/health").get_json()
    assert h["status"] == "ok" and "device" in h["gpu"] and h["llm"]["mode"] == "mock" and "vector_backend" in h
    assert client.get("/apidocs/").status_code == 200 and "/api/v1/rank" in client.get("/apispec_1.json").get_json()["paths"]


def test_rank_endpoint_contract(client):
    r = client.post("/api/v1/rank", json={"user_id": 5, "weights": {"fairness_strength": 0.8, "w_margin": 0.6}})
    j = r.get_json()
    assert r.status_code == 200 and len(j["items"]) == 20 and "waterfall" in j and "total" in j["latency_ms"] and len(j["unconstrained"]["items"]) == 20
    assert r.headers.get("X-Request-ID")


@pytest.mark.parametrize("payload", [{}, {"user_id": -1}, {"user_id": 5, "weights": {"w_gmv": 3}}, {"user_id": 5, "metro": "Atlantis"}, {"user_id": 10**7}])
def test_rank_rejects_bad_input(client, payload):
    assert client.post("/api/v1/rank", json=payload).status_code == 400


def test_simulate_policy_endpoint(client):
    j = client.post("/api/v1/simulate_policy", json={"n_sessions": 20}).get_json()
    assert set(j["policies"]) == {"pure_relevance", "margin_only", "balanced"}
    assert {"gmv", "net_margin", "cancel_rate", "fill_rate", "exposure_gini"} <= set(j["policies"]["balanced"])


def test_llm_audit_endpoint_mock(client):
    j = client.post("/api/v1/llm/audit_feed", json={"mode": "policy_from_text", "goal": "Maximize weekend hotel fill rate in Miami without hurting cancellation rate"}).get_json()
    assert j["mode"] == "policy_from_text" and j["weights"]["liquidity_boost"] > 0.4
    e = client.post("/api/v1/llm/audit_feed", json={"mode": "explain", "user_id": 5}).get_json()
    assert len(e["explanations"]) == 5 and e["llm"] == "mock"
    v = client.post("/api/v1/llm/audit_feed", json={"mode": "listing_vlm", "listing_id": 3}).get_json()
    assert 0 <= v["analysis"]["quality_score"] <= 1
    assert client.post("/api/v1/llm/audit_feed", json={"mode": "policy_from_text"}).status_code == 400


# ------------------------------------------------------------------ end-to-end flows
def test_every_flow_has_at_least_two_examples_and_resolvable_users(pipe):
    from src.ranking.flows import FLOWS, resolve_user
    assert len(FLOWS) >= 4
    for f in FLOWS:
        assert len(f["examples"]) >= 2, f["id"]
        for ex in f["examples"]:
            uid = resolve_user(pipe, ex)
            assert pipe.fs.U["metro"].iat[uid] == ex["metro"] and pipe.fs.U["tier"].iat[uid] == ex["tier"]


def test_run_example_reports_metrics_at_every_stage(pipe):
    from src.ranking.flows import FLOWS, run_example
    r = run_example(pipe, FLOWS[0]["examples"][0])
    assert set(r["policies"]) == {"pure_relevance", "margin_only", "balanced"}
    sm = r["policies"]["balanced"]["stage_metrics"]
    assert set(sm) == {"stage1_geo_ann", "stage2_ple", "stage3_utility", "stage4_rerank"}
    s1 = sm["stage1_geo_ann"]
    assert s1["catalog"] >= s1["after_geo_filter"] >= s1["after_availability"] >= s1["retrieved_top_k"] > 0
    assert 0 <= sm["stage2_ple"]["pCancel_mean"] <= 1 and sm["stage2_ple"]["pCTR_p90"] >= sm["stage2_ple"]["pCTR_mean"] * 0.5
    assert sm["stage3_utility"]["utility_max"] >= sm["stage3_utility"]["utility_mean"] >= sm["stage3_utility"]["utility_min"]
    assert 0 <= sm["stage4_rerank"]["top10_overlap_with_relevance"] <= 10
    o = r["policies"]["balanced"]["outcomes"]
    assert o["gmv"] > 0 and 0 <= o["cancel_rate"] <= 1 and o["bookings"] >= o["distressed_bookings"] >= 0
    assert r["policies"]["pure_relevance"]["outcomes"]["ad_revenue"] == 0  # relevance feed carries no ads


def test_fairness_flow_gives_cold_start_sellers_more_bookings(pipe):
    from src.ranking.flows import FLOWS, run_example
    f = next(f for f in FLOWS if f["id"] == "cold_start")
    for ex in f["examples"]:
        r = run_example(pipe, ex)
        assert r["policies"]["balanced"]["outcomes"]["cold_start_bookings"] > r["policies"]["pure_relevance"]["outcomes"]["cold_start_bookings"]


def test_flow_endpoint_contract(client):
    fl = client.get("/api/v1/flows").get_json()["flows"]
    assert all(len(f["examples"]) >= 2 for f in fl)
    r = client.post("/api/v1/flow", json={"flow_id": fl[0]["id"], "example_index": 1})
    j = r.get_json()
    assert r.status_code == 200 and len(j["policies"]["balanced"]["top5"]) == 5 and "balanced_vs_relevance_pct" in j
    assert client.post("/api/v1/flow", json={"flow_id": "nope"}).status_code == 400
    assert client.post("/api/v1/flow", json={"user_id": 5, "hour": 12}).status_code == 200
