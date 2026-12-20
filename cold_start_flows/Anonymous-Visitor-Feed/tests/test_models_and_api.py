import json, math
import numpy as np, pytest, torch
from src.config import get_config, DeviceManager
from src.models.sasrec import SASRec
from src.models.contextual_bandit import GPUContextualBandit
from src.retrieval.faiss_index import ItemIndex
from src.retrieval.reranker import mmr_select, enforce_diversity
from src.evaluate import ope_estimates
from src.data_generator import encode_context, CTX_DIM

DEV = DeviceManager().device


@pytest.fixture(scope="module")
def client():
    from api.app import create_app
    app = create_app(); app.testing = True
    return app.test_client()


def test_gpu_devices():
    if not torch.cuda.is_available(): pytest.skip("no CUDA")
    m = SASRec(np.random.randn(50, 16).astype("float32"), 16, 2, 1, 8).to(DEV)
    b = GPUContextualBandit(4, 6, device=DEV)
    assert next(m.parameters()).is_cuda and b.A.is_cuda and b.b.is_cuda
    assert ItemIndex(8, DEV).device.type == "cuda"


def test_sasrec_causal_masking():
    torch.manual_seed(0)
    m = SASRec(np.random.randn(40, 16).astype("float32"), 16, 2, 2, 8, 0.0).to(DEV).eval()
    it = torch.randint(1, 41, (2, 8), device=DEV); ac = torch.randint(1, 5, (2, 8), device=DEV); dt = torch.rand(2, 8, device=DEV) * 10
    h1 = m.encode(it, ac, dt)
    it2 = it.clone(); it2[:, 5:] = torch.randint(1, 41, (2, 3), device=DEV)   # change the future
    h2 = m.encode(it2, ac, dt)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)                       # past outputs unchanged
    assert not torch.allclose(h1[:, 6:], h2[:, 6:], atol=1e-5)
    pad = it.clone(); pad[:, :4] = 0
    assert not torch.isnan(m.encode(pad, ac, dt)).any()                          # left padding never NaN


def test_linucb_matches_ridge_closed_form():
    d, K = 5, 3; b = GPUContextualBandit(K, d, alpha0=1.0, ridge=2.0, device=DEV)
    rng = np.random.default_rng(0); X = rng.normal(size=(200, d)).astype("float32"); a = rng.integers(0, K, 200); r = rng.normal(size=200)
    for i in range(100): b.update(X[i], int(a[i]), float(r[i]))
    b.update_batch(X[100:], a[100:], r[100:])
    x = rng.normal(size=d).astype("float32"); mu, var = b.mean_and_var(x)
    for k in range(K):
        Xa = X[a == k].astype(np.float64); A = 2.0 * np.eye(d) + Xa.T @ Xa; th = np.linalg.solve(A, Xa.T @ r[a == k])
        assert np.isclose(mu[0, k].item(), x @ th, atol=1e-3)
        assert np.isclose(var[0, k].item(), x @ np.linalg.solve(A, x), atol=1e-3)
    assert b.k == 200 and b.counts.sum().item() == 200


def test_alpha_decay_and_ucb_shrinks():
    b = GPUContextualBandit(2, 4, alpha0=2.0, device=DEV)
    assert b.alpha(0) == 2.0 and math.isclose(b.alpha(3), 1.0)
    x = torch.ones(4, device=DEV); v0 = b.mean_and_var(x)[1][0, 0].item()
    for _ in range(50): b.update(x, 0, 1.0)
    assert b.mean_and_var(x)[1][0, 0].item() < v0 / 10
    assert b.mean_and_var(x)[0][0, 0] > 0.5      # learned positive reward
    assert b.thompson(x).shape == (1, 2)


def test_mmr_and_diversity_guardrail():
    rng = np.random.default_rng(1); n = 60
    sub = np.repeat(np.arange(6), 10); emb = rng.normal(size=(n, 8)) + sub[:, None] * 0.0
    scores = -sub.astype(float) + rng.normal(0, .01, n)       # sub 0 dominates relevance
    order = mmr_select(scores, emb, sub, 10, lam=0.9)
    order = enforce_diversity(order, scores, sub, 6, 3)
    assert len(set(sub[order[:6]])) >= 3 and len(set(order)) == len(order)
    # guardrail alone repairs a pathological ordering
    bad = list(np.where(sub == 0)[0][:10]); fixed = enforce_diversity(bad, scores, sub, 6, 3)
    assert len(set(sub[fixed[:6]])) >= 3


def test_ope_math_known_value():
    rng = np.random.default_rng(0); N, K = 40000, 3
    p_log = np.array([.5, .3, .2]); a = rng.choice(K, N, p=p_log); mean = np.array([.1, .5, .9]); y = (rng.random(N) < mean[a]).astype(float)
    pi = np.tile([0., 0., 1.], (N, 1)); q = np.zeros((N, K)) + mean          # perfect reward model
    est = ope_estimates(pi, a, p_log[a], y, q, clip=100, n_boot=20)
    assert abs(est["IPS"] - 0.9) < 0.03 and abs(est["SNIPS"] - 0.9) < 0.03 and abs(est["DR"] - 0.9) < 0.02
    assert abs(est["DM"] - 0.9) < 1e-9
    bad_q = np.zeros((N, K)); est2 = ope_estimates(pi, a, p_log[a], y, bad_q, clip=100, n_boot=20)   # DR stays consistent w/ wrong q
    assert abs(est2["DR"] - 0.9) < 0.03


def test_faiss_index_add_search_roundtrip(tmp_path):
    ix = ItemIndex(8, DEV); v = np.eye(8, dtype="float32")[:5] * 3
    ix.add(np.arange(1, 6), v); ix.add([99], np.ones((1, 8), "float32") * 0.1)
    assert ix.ntotal == 6
    s, i = ix.search(v[2], 2); assert i[0][0] == 3
    ix.save(tmp_path); ix2 = ItemIndex.load(tmp_path, 8, DEV); assert ix2.ntotal == 6


def test_context_encoding():
    x = encode_context(dict(utm_source="tiktok", device_os="ios", hour_of_day=6)); assert x.shape == (CTX_DIM,) and x[-1] == 1


# ---- API ------------------------------------------------------------------------------------
CTX = dict(utm_source="tiktok", referrer="tiktok.com", device="ios", geo="us-west", hour=21)


def test_api_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and j["faiss_index_count"] >= 2500 and "gpu" in j and "llm_online" in j


def test_api_recommend_stages_and_diversity(client):
    r = client.post("/api/v1/feed/recommend", json=dict(session_id="t1", context=CTX, top_k=10)).get_json()
    assert r["stage"] == "zero_click_bandit" and len(r["items"]) == 10 and r["latency_ms"]["total"] < 50
    assert r["subcats_above_fold"] >= 3 and all("propensity" in i for i in r["items"])
    assert r["exploration"]["explore"] + r["exploration"]["exploit"] == 10
    r = client.post("/api/v1/feed/recommend", json=dict(session_id="t1b", context=CTX, events=[dict(item_id=5), dict(item_id=53, action="dwell_10s")])).get_json()
    assert r["stage"] == "hybrid_sasrec_bandit" and r["subcats_above_fold"] >= 3
    assert not {5, 53} & {i["item_id"] for i in r["items"]}


def test_api_validation(client):
    assert client.post("/api/v1/feed/recommend", json={}).status_code == 400
    assert client.post("/api/v1/feed/recommend", json=dict(session_id="a", top_k=0)).status_code == 400
    assert client.post("/api/v1/feed/feedback", json=dict(session_id="a", item_id=1, action="dance")).status_code == 400
    assert client.post("/api/v1/feed/feedback", json=dict(session_id="a", item_id=999999, action="click")).status_code == 404


def test_api_feedback_updates_bandit_and_session(client):
    pipe = client.application.pipe; k0 = pipe.bandit.k
    client.post("/api/v1/feed/recommend", json=dict(session_id="t2", context=CTX))
    r = client.post("/api/v1/feed/feedback", json=dict(session_id="t2", item_id=7, action="purchase", margin=0.3)).get_json()
    assert math.isclose(r["reward"], 0.6) and pipe.bandit.k == k0 + 1 and r["events_in_session"] == 1
    r = client.post("/api/v1/feed/feedback", json=dict(session_id="t2", item_id=7, action="bounce")).get_json(); assert r["reward"] == -1.0
    r = client.post("/api/v1/feed/recommend", json=dict(session_id="t2", context=CTX)).get_json(); assert r["stage"] == "hybrid_sasrec_bandit"


def test_api_cold_start_hot_add(client):
    n0 = client.get("/health").get_json()["faiss_index_count"]
    j = client.post("/api/v1/catalog/cold-start", json=dict(name="Test Trail Shoe", description="light trail runner", category="Footwear", sub_category="Trail Shoes")).get_json()
    assert j["faiss_total"] == n0 + 1 and j["sub_category"] == "Trail Shoes" and j["enrichment"]["intent_tags"]
    assert client.get("/health").get_json()["faiss_index_count"] == n0 + 1


def test_api_explain_and_metrics(client):
    client.post("/api/v1/feed/recommend", json=dict(session_id="t3", context=CTX, events=[dict(item_id=5)]))
    j = client.post("/api/v1/session/explain", json=dict(session_id="t3")).get_json()
    assert len(j["explanation"]) > 20 and j["source"] in ("llm", "fallback")
    assert client.post("/api/v1/session/explain", json=dict(session_id="nope")).status_code == 404
    m = client.get("/api/v1/metrics").get_json(); assert "ope" in m and "live_serving" in m
    assert client.get("/apidocs/").status_code == 200


def test_cold_start_item_surfaces_only_for_matching_intent(client):
    pipe = client.application.pipeline if hasattr(client.application, "pipeline") else client.application.pipe
    j = client.post("/api/v1/catalog/cold-start", json=dict(name="Surfacing Test Trail Shoe", category="Footwear", sub_category="Trail Shoes")).get_json()
    cat = pipe.catalog; trail = cat[(cat.sub_category == "Trail Shoes") & (cat.item_id != j["item_id"])].item_id.values[:3]
    ev = [dict(item_id=int(i), action="view") for i in trail]
    r = client.post("/api/v1/feed/recommend", json=dict(session_id="cs1", context=CTX, events=ev)).get_json()
    assert set(pipe.cold) & {i["item_id"] for i in r["items"]}   # a cold Trail-Shoes SKU surfaces (MMR avoids showing near-duplicates twice)
    ser = cat[cat.sub_category == "Serums"].item_id.values[:3]
    r = client.post("/api/v1/feed/recommend", json=dict(session_id="cs2", context=CTX, events=[dict(item_id=int(i)) for i in ser])).get_json()
    assert not set(pipe.cold) & {i["item_id"] for i in r["items"]}


def test_flows_five_by_two_with_stage_and_overall_metrics(client):
    from src import flows
    pipe = client.application.pipe; k0 = pipe.bandit.k; A0 = pipe.bandit.A.clone()
    res = flows.run_all(pipe)
    assert pipe.bandit.k == k0 and torch.equal(pipe.bandit.A, A0)                    # what-if runs restore the bandit
    assert [f["id"] for f in res["flows"]] == ["F1", "F2", "F3", "F4", "F5"] and all(len(f["examples"]) >= 2 for f in res["flows"])
    for f in res["flows"]:
        for e in f["examples"]:
            st = e["stages"]; o = e["overall"]
            assert st[0]["stage_name"] == "zero_click_bandit" and all(s["subcats_above_fold"] >= 3 for s in st)
            assert all(s["lat_total"] > 0 for s in st) and o["n_stages"] == len(st) and o["handoff_stage"] == 1
    f3 = res["flows"][2]["examples"]
    assert f3[0]["overall"]["outcome"] == "first_session_purchase" and f3[1]["overall"]["total_shaped_reward"] < f3[0]["overall"]["total_shaped_reward"]
    assert all(e["overall"]["cold_first_stage"] is not None for e in res["flows"][4]["examples"])   # cold SKUs surface
    assert res["overall"]["n_examples"] == 10


def test_policy_parameter_returns_full_slates(client):
    pipe = client.application.pipe
    ctx = {"utm_source": "tiktok", "utm_campaign": "influencer_drop", "referrer": "tiktok.com", "device_os": "ios", "geo_region": "us-west", "hour_of_day": 21}
    for pol in ["random", "popularity", "bandit_only", "thompson", "sasrec_only", "hybrid"]:
        r = pipe.recommend("pol_" + pol, ctx, [], top_k=10, policy=pol)
        assert len(r["items"]) == 10 and len({i["item_id"] for i in r["items"]}) == 10, pol
