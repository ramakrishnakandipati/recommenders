"""Pipeline tests: data, GPU tensor shapes, constraint guardrails, bandit, OPE math, Qwen fallback, Flask endpoints."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
import torch

from config.settings import ARMS, DISC_MAX, DISC_MIN, MARGIN_FLOOR, TOP_M, get_settings, resolve_device
from src.data.pricing_rules import POLICY_CAPS
from src.models.contextual_bandit import NBABandit
from src.models.ope_evaluator import (bootstrap_ci, doubly_robust, importance_weights, ips, qini_curve, qini_scores,
                                      snips)
from src.models.synergy_dcn import DCNv2, dynamic_discount, opaque_pricing
from src.services.qwen_client import QwenClient

S = get_settings()
DEAD_LLM = "http://127.0.0.1:9/v1"          # nothing listens here -> forces offline fallback


@pytest.fixture(scope="session")
def engine():
    from src.services.bundling_engine import BundlingEngine
    assert (S.model_dir / "bandit.pt").exists(), "run training first (python -m src.models.train_all)"
    return BundlingEngine(qwen=QwenClient(base_url=DEAD_LLM))


@pytest.fixture(scope="session")
def client(engine):
    from src.api.app import create_app
    return create_app(engine).test_client()


REQ = {"account_id": "ACC00010", "origin": "NYC", "destination": "LON", "trip_duration_days": 4, "party_size": 3,
       "departure_date": "2027-02-10", "use_llm_pitch": True}


# ----------------------------------------------------------------------------- data
def test_dataset_sizes_and_schema():
    d = S.data_dir
    acc = pd.read_parquet(d / "accounts.parquet")
    assert len(acc) == 2500
    for c in ("account_id", "company_size", "industry", "policy_tier", "quarterly_budget_usd", "remaining_budget_usd",
              "historical_ndr", "adopted_features", "telemetry_sparsity_score"):
        assert c in acc.columns
    for f in ("hotels", "flights", "activities"):
        df = pd.read_parquet(d / f"{f}.parquet")
        assert len(df) == 500 and len(df.vec.iloc[0]) == 32
        assert {"supplier_net_rate", "seasonal_demand_index", "lat", "lon", "elig_strict"} <= set(df.columns)
    logs = pd.read_parquet(d / "bandit_logs.parquet")
    assert len(logs) == 60000 and set(logs.arm_name.unique()) == set(ARMS)
    assert (logs.propensity > 0.05).all() and np.allclose(logs[[f"prop_{a}" for a in range(4)]].sum(1), 1.0)
    assert logs.margin_pct_realized.min() >= MARGIN_FLOOR - 1e-9


# ----------------------------------------------------------------------------- stage 1
def test_candidate_gen_shapes_and_constraints(engine):
    acct = engine.get_account("ACC00010", {"policy_tier": "Strict"})
    trip = engine.parse_trip(REQ)
    _, ctx, _ = engine._context(acct, trip)
    c = engine.cg.generate(ctx[0], trip, acct)
    n = len(c)
    assert 0 < n <= 1200 and c.stats["n_combos_raw"] <= TOP_M["hotel"] * TOP_M["flight"] * TOP_M["activity"]
    for t in (c.h, c.f, c.a, c.retail, c.supplier, c.policy_ok):
        assert t.shape[0] == n
    assert c.affinity.shape == (n, 3)
    assert c.h.device.type == engine.device
    assert len(torch.unique(c.h)) <= 12 and len(torch.unique(c.f)) <= 10 and len(torch.unique(c.a)) <= 10
    T = engine.cat.t
    pol = 0
    assert bool((T["hotel"]["city"][c.h] == 1).all())                          # LON index 1
    assert bool((T["flight"]["origin"][c.f] == 0).all() and (T["flight"]["city"][c.f] == 1).all())
    assert bool((T["flight"]["cap"][c.f] >= trip["party"]).all() and (T["activity"]["cap"][c.a] >= trip["party"]).all())
    rooms = torch.ceil(trip["party"] / T["hotel"]["occ"][c.h])
    assert bool((T["hotel"]["cap"][c.h] >= rooms).all())
    if not c.stats["policy_relaxed"]:                                          # Strict policy guardrails
        assert bool((T["hotel"]["price"][c.h] <= POLICY_CAPS[pol]["hotel"]).all())
        assert bool((T["flight"]["cabin"][c.f] <= POLICY_CAPS[pol]["cabin"]).all())
        assert bool((T["activity"]["price"][c.a] <= POLICY_CAPS[pol]["activity"]).all())
    assert bool((1 - c.supplier / c.retail >= MARGIN_FLOOR - 1e-6).all())


# ----------------------------------------------------------------------------- stage 2
def test_dcn_forward_and_scorer(engine):
    net = DCNv2(20)
    logit, m = net.eval()(torch.randn(7, 20))
    assert logit.shape == (7,) and m.shape == (7,) and (m >= 0).all() and (m <= 0.6).all()
    d = engine.scorer.in_dim
    p, mp = engine.scorer.predict(torch.randn(64, d))
    assert p.shape == (64,) and ((p >= 0) & (p <= 1)).all() and mp.shape == (64,)
    assert engine.scorer.amp == (resolve_device() == "cuda")


def test_opaque_pricing_guardrails():
    g = torch.Generator().manual_seed(0)
    retail = torch.rand(5000, generator=g) * 9000 + 500
    supplier = retail * (1 - (torch.rand(5000, generator=g) * 0.3 + 0.1))          # retail margin 10%..40%
    target = dynamic_discount(0.15, torch.rand(5000, generator=g))
    out = opaque_pricing(retail, supplier, target)
    d, pct = out["discount"], out["net_margin_pct"]
    assert bool(((d == 0) | ((d >= DISC_MIN - 1e-6) & (d <= DISC_MAX + 1e-6))).all())
    ok = (1 - supplier / retail) >= MARGIN_FLOOR                                    # bundles that start above the floor
    assert bool((pct[ok] >= MARGIN_FLOOR - 1e-5).all())                              # never pushed below the floor
    assert bool((out["package_total"] >= supplier).all())
    zero = opaque_pricing(retail, supplier, torch.zeros_like(retail))
    assert float(zero["discount"].abs().max()) == 0.0


# ----------------------------------------------------------------------------- bandit
def test_bandit_update_select_and_mask():
    d = 6
    b = NBABandit(d, 4, resolve_device())
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, d)).astype(np.float32)
    arms = rng.integers(0, 4, 3000)
    r = X[:, 0] * (arms == 1) + 1.0 * (arms == 2) + rng.normal(0, 0.1, 3000)
    b.fit_offline(X, arms, r, epochs=5)
    x = X[:1]
    _, s0 = b.score(x, "linucb")
    for _ in range(30):
        b.update(x, np.array([1]), np.array([0.5]))
    _, s1 = b.score(x, "linucb")
    assert s1[0, 1] < s0[0, 1] and s1[0, 0] == pytest.approx(s0[0, 0])               # only the updated arm tightens
    assert b.n_updates == 30
    A, Ai = b.lin.A[1], b.lin.A_inv[1]                                               # Sherman-Morrison stays exact
    assert torch.allclose(A @ Ai, torch.eye(d + 1, dtype=torch.float64, device=A.device), atol=1e-6)
    for pol in ("linucb", "neural_ts"):
        out = b.select(X[:50], pol, allowed=np.array([True, True, False, True]))
        assert (out["arm"] != 2).all() and np.allclose(out["probs"].sum(1), 1.0, atol=1e-5)
        assert (out["ucb"] >= out["lcb"]).all()


def test_bandit_prefers_better_arm():
    d = 4
    b = NBABandit(d, 4, resolve_device())
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, d)).astype(np.float32)
    arms = rng.integers(0, 4, 4000)
    r = np.where(arms == 3, 2.0, 0.0) + rng.normal(0, 0.2, 4000)
    b.fit_offline(X, arms, r, epochs=5)
    assert (b.select(X[:200], "linucb")["arm"] == 3).mean() > 0.95


# ----------------------------------------------------------------------------- OPE
def _toy(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    mu = np.array([[1.0, 2.0]])
    pb = np.array([0.7, 0.3])
    arm = (rng.random(n) < pb[1]).astype(int)
    prop = pb[arm]
    r = mu[0, arm] + rng.normal(0, 0.5, n)
    return arm, prop, r, mu


def test_ope_estimators_unbiased_on_toy():
    arm, prop, r, mu = _toy()
    pi = np.tile([0.2, 0.8], (len(arm), 1))                                           # true value 0.2*1 + 0.8*2 = 1.8
    w = importance_weights(pi, arm, prop)
    assert ips(r, w) == pytest.approx(1.8, abs=0.05)
    assert snips(r, w) == pytest.approx(1.8, abs=0.05)
    q_true = np.tile(mu, (len(arm), 1))
    assert doubly_robust(r, w, q_true, pi, arm) == pytest.approx(1.8, abs=0.02)      # correct q -> low variance
    q_bad = np.tile([[5.0, -5.0]], (len(arm), 1))
    assert doubly_robust(r, w, q_bad, pi, arm) == pytest.approx(1.8, abs=0.08)       # DR stays unbiased with exact propensities
    assert min(r) <= snips(r, w) <= max(r)
    lo, hi = bootstrap_ci(r, w, q_true, pi, arm, n_boot=100)["dr"]
    assert lo < 1.8 < hi


def test_qini_ranks_good_scores_above_random():
    rng = np.random.default_rng(0)
    n = 40000
    tau = rng.normal(0, 1, n)
    T = (rng.random(n) < 0.5).astype(int)
    Y = 0.5 * tau * T + rng.normal(0, 1, n)
    e = np.full(n, 0.5)
    good = qini_scores(tau, T, Y, e, oracle_score=tau)
    rev = qini_scores(-tau, T, Y, e)
    rnd = qini_scores(rng.normal(size=n), T, Y, e)
    assert good["qini_coefficient"] > 0.05 > abs(rnd["qini_coefficient"]) and rev["qini_coefficient"] < 0
    assert good["qini_vs_oracle"] == pytest.approx(1.0)
    c = qini_curve(tau, T, Y, e)
    assert c["x"][-1] == 1.0 and len(c["gain"]) == n


# ----------------------------------------------------------------------------- LLM fallback
def test_qwen_offline_fallback_is_fast_and_deterministic(engine):
    q = QwenClient(base_url=DEAD_LLM)
    t0 = time.time()
    h = q.health(force=True)
    assert not h["reachable"] and h["mode"] == "fallback" and time.time() - t0 < 2.5
    res = engine.recommend({**REQ, "use_llm_pitch": True}, record=False)
    assert res["pitch"]["source"] == "template" and len(res["pitch"]["text"]) > 80
    chart = next(S.chart_dir.glob("*.png"))
    a = q.audit_chart(chart, engine.metrics())
    assert a["source"] == "heuristic" and a["summary"]


# ----------------------------------------------------------------------------- engine behaviours
def test_discount_suppressed_for_sure_things(engine, monkeypatch):
    real = engine.uplift.predict

    def neg(X, interval=False):
        o = real(X, interval)
        o = {k: v.copy() for k, v in o.items()}
        o["value"] = -np.abs(o["value"]) - 0.1
        return o
    monkeypatch.setattr(engine.uplift, "predict", neg)
    res = engine.recommend(REQ, record=False)
    assert res["uplift"]["discount_suppressed"] and res["bandit"]["arm"] != "BUDGET_SAVER_OPAQUE"
    assert all(b["pricing"]["discount_applied_pct"] == 0 and b["pricing"]["savings_usd"] == 0 for b in res["bundles"])


# ----------------------------------------------------------------------------- Flask
def test_health_and_docs(client):
    h = client.get("/health").get_json()
    assert h["status"] == "ok" and "gpu" in h and "llm" in h and h["models"]["stage2_dcnv2"]
    assert h["gpu"]["cuda_available"] == torch.cuda.is_available()
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec.json").get_json()
    assert "/api/v1/recommend_bundle" in spec["paths"]


def test_accounts_endpoint(client):
    r = client.get("/api/v1/accounts?limit=5&size=Enterprise").get_json()
    assert r["total"] > 0 and len(r["accounts"]) == 5
    assert all(a["company_size"] == "Enterprise" and "telemetry" in a for a in r["accounts"])


def test_recommend_bundle_contract(client):
    r = client.post("/api/v1/recommend_bundle", json=REQ)
    assert r.status_code == 200
    j = r.get_json()
    assert j["bandit"]["arm"] in ARMS and len(j["bandit"]["arms"]) == 4
    for a in j["bandit"]["arms"]:
        assert a["lcb"] <= a["mean"] <= a["ucb"]
    assert {"tau_ndr_90d", "tau_feature_adoption", "segment", "discount_suppressed"} <= set(j["uplift"])
    assert len(j["bundles"]) == 3
    assert [b["rank"] for b in j["bundles"]] == [1, 2, 3]
    assert j["bundles"][0]["scores"]["expected_margin_value"] > 0
    for b in j["bundles"]:
        p = b["pricing"]
        assert p["net_margin_pct"] >= MARGIN_FLOOR - 1e-6 and p["floor_ok"]
        assert p["discount_applied_pct"] == 0 or DISC_MIN * 100 - 1e-6 <= p["discount_applied_pct"] <= DISC_MAX * 100 + 1e-6
        assert p["package_total"] <= p["unbundled_retail_total"] + 1e-6
        assert {"policy_compliant", "within_budget", "margin_floor_ok"} <= set(b["badges"])
        assert {"hotel", "flight", "activity"} <= set(b)
    assert {"stage1_gpu_ms", "stage2_dcn_ms", "stage3_bandit_ms", "total_ms"} <= set(j["latency_ms"])
    assert j["pitch"]["text"]


def test_recommend_validation_errors(client):
    assert client.post("/api/v1/recommend_bundle", json={**REQ, "destination": "XXX"}).status_code == 400
    assert client.post("/api/v1/recommend_bundle", json={**REQ, "origin": "LON"}).status_code == 400
    assert client.post("/api/v1/recommend_bundle", json={**REQ, "party_size": 0}).status_code == 400
    assert client.post("/api/v1/recommend_bundle", json={**REQ, "departure_date": "not-a-date"}).status_code == 400
    assert client.post("/api/v1/recommend_bundle", json={**REQ, "account_id": "NOPE"}).status_code == 404
    assert client.post("/api/v1/recommend_bundle", data="x").status_code == 400


def test_policy_override_changes_compliance(client):
    strict = client.post("/api/v1/recommend_bundle", json={**REQ, "policy_tier": "Strict", "use_llm_pitch": False}).get_json()
    flex = client.post("/api/v1/recommend_bundle", json={**REQ, "policy_tier": "Flex", "use_llm_pitch": False}).get_json()
    assert strict["account"]["policy_tier"] == "Strict" and flex["account"]["policy_tier"] == "Flex"
    assert all(b["flight"]["cabin"] == 0 for b in strict["bundles"] if b["badges"]["policy_compliant"])


def test_feedback_updates_bandit(client, engine):
    client.post("/api/v1/bandit/reset")
    j = client.post("/api/v1/recommend_bundle", json=REQ).get_json()
    n0 = engine.bandit.n_updates
    body = {"account_id": "ACC00010", "arm_chosen": j["bandit"]["arm"], "converted": True, "net_margin": 640.0, "feature_adopted": True}
    r = client.post("/api/v1/feedback", json=body)
    assert r.status_code == 200
    f = r.get_json()
    assert engine.bandit.n_updates == n0 + 1 and f["reward"] > 0
    assert f["posterior"]["linucb_std_after"] <= f["posterior"]["linucb_std_before"]
    assert client.post("/api/v1/feedback", json={**body, "arm_chosen": "BAD"}).status_code == 400
    assert client.post("/api/v1/feedback", json={"account_id": "ACC00010"}).status_code == 400
    assert (S.data_dir / "feedback_events.jsonl").exists()
    client.post("/api/v1/bandit/reset")


def test_ope_and_analytics_endpoints(client):
    j = client.get("/api/v1/ope_metrics").get_json()
    tab = {r["policy"]: r for r in j["ope"]["table"]}
    for k in ("ips", "snips", "dr", "dr_lo", "dr_hi", "true_value"):
        assert k in tab["Neural-TS"]
    assert "auuc" in j["qini"]["ndr"] and j["ope"]["per_arm_reward"]
    for pol in ("LinUCB (greedy)", "Neural-TS"):                                   # bandit beats the logging policy
        assert tab[pol]["true_value"] > tab["Logging policy"]["true_value"]
    assert abs(tab["LinUCB (greedy)"]["dr"] - tab["LinUCB (greedy)"]["true_value"]) < 0.15
    assert j["margin_audit"]["logged"]["BUDGET_SAVER_OPAQUE"]["violations"] == 0
    a = client.get("/api/v1/analytics").get_json()
    assert a["uplift"]["spearman_ndr_vs_oracle"] > 0.5 and a["bandit"]["regret"]["linucb"]["final_cum_regret"] < a["bandit"]["regret"]["random"]["final_cum_regret"]
    t = client.get("/api/v1/telemetry").get_json()
    assert "gpu" in t and "llm" in t
    ca = client.get("/api/v1/chart_audit?chart=qini_ndr_uplift.png").get_json()
    assert ca["charts"][0]["summary"] and "executive_summary" in ca
    assert client.get("/api/v1/charts/qini_ndr_uplift.png").mimetype == "image/png"


def test_flows_endpoint_two_examples_per_flow_all_checks_pass(client):
    d = client.get("/api/v1/flows").get_json()
    assert [f["key"] for f in d["flows"]] == ["cold_start", "persuadable", "sure_thing", "guardrails", "learning"]
    for f in d["flows"]:
        assert len(f["examples"]) == 2, f["key"]
        assert f["examples"][0]["account"]["account_id"] != f["examples"][1]["account"]["account_id"]
        for ex in f["examples"]:
            ids = [s["id"] for s in ex["stages"]]
            assert ids[:5] == ["s1", "s2", "s3a", "s3b", "s4"] and "s5" in ids
            assert all(c["passed"] for c in ex["checks"]), (f["key"], [c for c in ex["checks"] if not c["passed"]])
            assert ex["overall"]["margin_pct"] >= 12 - 1e-6
    st = {x["flow"]: x for f in d["flows"] for x in f["examples"][:1]}
    assert st["sure_thing"]["overall"]["discount_pct"] == 0 and st["sure_thing"]["overall"]["segment"] == "Sure Thing"
    up, dn = d["flows"][4]["examples"]
    assert up["trajectory"][-1]["mean"] > up["trajectory"][0]["mean"] and dn["trajectory"][-1]["mean"] < dn["trajectory"][0]["mean"]
    assert d["overall"]["flows"]["checks_passed"] == d["overall"]["flows"]["checks_total"]
