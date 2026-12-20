"""Flask API contract tests (in-process test client; index writes disabled via persist=False)."""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest

from config import settings

pytestmark = pytest.mark.skipif(not (settings.F_TWO_TOWER.exists() and settings.F_COLD_INDEX.exists()),
                                reason="run scripts/run_pipeline.py first")


@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    app = create_app(persist=False)
    app.svc()
    return app.test_client()


def _image_b64(style=2, cat="Outerwear", seed=3) -> str:
    from src.data.synthetic_catalog import render_product_image
    mix = np.full(5, 0.02)
    mix[style] = 0.92
    buf = io.BytesIO()
    render_product_image(mix, cat, seed).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.get_json()
    assert j["status"] == "ok"
    assert {"cuda", "device"} <= set(j["gpu"])
    assert j["models"]["two_tower_best.pt"]["exists"] and j["models"]["mmoe_ranker_best.pt"]["exists"]
    assert j["indices"]["warm"] == settings.N_WARM_SKUS and j["indices"]["cold_start"] >= settings.N_COLD_SKUS
    assert "reachable" in j["vlm"] and j["vlm"]["model"] == settings.VLM_MODEL


def test_recommend_known_user_fields_and_guardrails(client):
    r = client.post("/api/v1/recommend", json={"user_id": 5, "k": 10, "cold_slots": 3})
    assert r.status_code == 200
    j = r.get_json()
    assert len(j["items"]) == 10 and j["cold_in_slate"] >= 3
    for it in j["items"]:
        for key in ("pctr", "pcvr", "p_buy", "ucb_bonus", "is_cold_start", "impressions", "score"):
            assert key in it
        assert it["stock"] >= 3 and it["margin_pct"] >= 0.30
        assert 0 <= it["pctr"] <= 1 and 0 <= it["pcvr"] <= 1
    cold = [i for i in j["items"] if i["zero_click"] and i["is_cold_start"]]
    warm = [i for i in j["items"] if not i["is_cold_start"]]
    if cold and warm:
        assert max(c["ucb_bonus"] for c in cold) > max(w["ucb_bonus"] for w in warm)


def test_recommend_alpha_zero_removes_ucb_bonus(client):
    j = client.post("/api/v1/recommend", json={"user_id": 5, "alpha": 0.0, "cold_slots": 0}).get_json()
    assert all(i["ucb_bonus"] == 0 for i in j["items"])


def test_recommend_anonymous_and_cold_session(client):
    for body in ({}, {"style": "Streetwear"}, {"session_sku_ids": [1, 2, 3]}):
        r = client.post("/api/v1/recommend", json=body)
        assert r.status_code == 200 and r.get_json()["anonymous"] is True


def test_recommend_validation_and_not_found(client):
    assert client.post("/api/v1/recommend", json={"k": 0}).status_code == 422
    assert client.post("/api/v1/recommend", json={"user_id": 10**6}).status_code == 404
    assert client.post("/api/v1/recommend", json={"style": "Nope"}).status_code == 404


def test_recommend_with_rationale_has_text_and_source(client):
    j = client.post("/api/v1/recommend", json={"user_id": 1, "include_rationale": True, "rationale_limit": 1}).get_json()
    got = [i for i in j["items"] if i["rationale"]]
    assert len(got) == 1 and got[0]["rationale_source"] in ("vlm", "fallback")


def test_rationale_endpoint(client):
    r = client.post("/api/v1/rationale", json={"sku_id": settings.N_WARM_SKUS + 1, "user_id": 3})
    assert r.status_code == 200 and r.get_json()["rationale"]
    assert client.post("/api/v1/rationale", json={"sku_id": 10**7}).status_code == 404


def test_ingest_sku_hot_path(client):
    before = client.get("/health").get_json()["indices"]["cold_start"]
    body = {"title": "Test Storm Shell Jacket", "brand": "Summit Lab", "category": "Outerwear", "price": 199.0,
            "margin_pct": 0.45, "inventory": 60, "image_base64": _image_b64(), "enrich": False,
            "style_tags": ["techwear", "waterproof"]}
    client.post("/api/v1/ingest-sku", json=body)                      # warm-up (CUDA kernels)
    r = client.post("/api/v1/ingest-sku", json={**body, "title": "Test Storm Shell Jacket 2"})
    assert r.status_code == 200
    j = r.get_json()
    assert client.get("/health").get_json()["indices"]["cold_start"] == before + 2
    assert j["latency_ms"]["embed_to_index"] < 100, j["latency_ms"]
    assert len(j["target_users"]) == 10 and len(j["nearest_warm_skus"]) == 5
    sku = client.get(f"/api/v1/sku/{j['sku_id']}").get_json()
    assert sku["clicks"] == 0 and sku["impressions"] == 0 and sku["is_cold_start"] is True
    uid = j["target_users"][0]["user_id"]
    feed = client.post("/api/v1/recommend", json={"user_id": uid, "cold_slots": 5, "k": 10}).get_json()
    assert any(i["sku_id"] >= settings.N_WARM_SKUS + settings.N_COLD_SKUS for i in feed["items"]) or feed["cold_in_slate"] >= 3


def test_ingest_sku_with_enrichment_uses_vlm_or_fallback(client):
    r = client.post("/api/v1/ingest-sku", json={"title": "Enrich Me Tee", "category": "Tops", "price": 40,
                                                "image_base64": _image_b64(1, "Tops", 9), "enrich": True})
    assert r.status_code == 200
    v = r.get_json()["vlm"]
    assert v["source"] in ("vlm", "fallback") and len(v["style_tags"]) >= 3


def test_ingest_rejects_bad_input(client):
    assert client.post("/api/v1/ingest-sku", json={"title": "x y", "category": "Tops", "price": 5,
                                                   "image_base64": "not-an-image"}).status_code == 400
    assert client.post("/api/v1/ingest-sku", json={"title": "x y", "category": "Tops", "price": 5}).status_code == 400
    assert client.post("/api/v1/ingest-sku", json={"title": "x y", "category": "Hats", "price": 5,
                                                   "image_base64": _image_b64()}).status_code == 400
    assert client.post("/api/v1/ingest-sku", json={"title": "x y", "category": "Tops", "price": -1}).status_code == 422


def test_simulate_traffic_updates_counters(client):
    r0 = client.post("/api/v1/simulate-traffic", json={"steps": 1, "reset": True, "policy": "content_ucb"})
    assert r0.status_code == 200
    r = client.post("/api/v1/simulate-traffic", json={"steps": 2000, "policy": "content_ucb"})
    j = r.get_json()
    for key in ("discovery_rate", "median_ttfs_days", "graduation_rate", "sold_rate", "cold_impression_share"):
        assert key in j
    assert j["discovery_rate"] > 0.3 and j["cold_impression_share"] > 0.1
    top = j["top_cold_skus"][0]
    live = client.get(f"/api/v1/sku/{top['sku_id']}").get_json()
    assert live["impressions"] == top["impressions"] > 0            # live counters follow the simulator
    assert client.post("/api/v1/simulate-traffic", json={"policy": "bogus"}).status_code == 400


def test_metrics_and_artifacts(client):
    j = client.get("/api/v1/metrics").get_json()
    assert "offline_metrics.json" in j["metrics"] and "bandit_simulation_metrics.csv" in j["metrics"]
    assert any(p["name"] == "training_curves.png" for p in j["plots"])
    assert any(p["name"] == "multimodal_embedding_pca_umap.png" for p in j["feature_visualizations"])
    assert client.get(j["plots"][0]["url"]).status_code == 200
    assert client.get("/api/v1/metrics?file=nope.json").status_code == 404
    assert client.get("/api/v1/artifacts/plots/..%2Fx").status_code == 404


def test_swagger_and_request_logging(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec.json").get_json()
    assert "/api/v1/recommend" in spec["paths"] and "/api/v1/ingest-sku" in spec["paths"]
    n0 = sum(1 for _ in open(settings.F_API_LOG, encoding="utf-8"))
    client.get("/health")
    lines = open(settings.F_API_LOG, encoding="utf-8").read().strip().splitlines()
    assert len(lines) == n0 + 1 and '"path": "/health"' in lines[-1] and "latency_ms" in lines[-1]


# ------------------------------------------------------------------ end-to-end flows
FLOW_IDS = {"onboarding", "feed_known", "feed_anonymous", "bandit_graduation", "guardrails_diversity", "vlm_rationale"}


def test_flows_catalog_has_six_flows_with_two_examples(client):
    cat = client.get("/api/v1/flows").get_json()
    assert {f["id"] for f in cat} == FLOW_IDS
    assert all(len(f["examples"]) >= 2 for f in cat)


def test_flow_onboarding_is_dry_run_and_reports_every_stage(client):
    before = client.get("/health").get_json()["indices"]["cold_start"]
    r = client.post("/api/v1/flows/onboarding/run", json={})
    assert r.status_code == 200
    j = r.get_json()
    assert len(j["examples"]) == 2
    for e in j["examples"]:
        names = [s["name"] for s in e["stages"]]
        assert names == ["VLM enrichment", "GPU encoding", "Item Tower", "Cold index insert", "Target-user discovery"]
        assert e["stages"][3]["metrics"]["size_after"] == e["stages"][3]["metrics"]["size_before"] + 1
        assert e["overall"]["target_style_precision_at_10"] >= 0.6
    assert client.get("/health").get_json()["indices"]["cold_start"] == before, "flows must not touch the live index"


def test_flow_unknown_returns_400(client):
    assert client.post("/api/v1/flows/nope/run", json={}).status_code == 400


def test_flows_run_all_stage_overall_metrics_and_saved_scorecard(client):
    rep = client.post("/api/v1/flows/run-all").get_json()
    assert rep["n_flows"] == 6 and rep["n_examples"] == 12
    for f in rep["flows"]:
        assert len(f["examples"]) >= 2
        for e in f["examples"]:
            assert len(e["stages"]) >= 4, (f["flow"], e["name"])
            assert all(s["metrics"] for s in e["stages"])
            assert e["overall"] and e["checks"] and e["n_checks"] == len(e["checks"])
    assert rep["checks_passed"] / rep["checks_total"] >= 0.9
    assert (settings.METRICS_DIR / "e2e_flows_metrics.json").exists()
    feeds = [e for f in rep["flows"] if f["flow"] in ("feed_known", "feed_anonymous") for e in f["examples"]]
    assert all(e["overall"]["purchase_lift_vs_popularity"] > 1 for e in feeds)
    guards = [e for f in rep["flows"] if f["flow"] == "guardrails_diversity" for e in f["examples"]]
    assert all(e["overall"]["stock_violations"] == 0 and e["overall"]["margin_violations"] == 0 for e in guards)


def test_flows_are_reproducible_after_simulated_traffic(client):
    """Simulated traffic drains stock and inflates impressions; flows must still run on the start-up baseline."""
    first = client.post("/api/v1/flows/guardrails_diversity/run", json={}).get_json()
    r = client.post("/api/v1/simulate-traffic", json={"policy": "content_ucb", "steps": 2000, "reset": True})
    assert r.status_code == 200
    again = client.post("/api/v1/flows/guardrails_diversity/run", json={}).get_json()
    for a, b in zip(first["examples"], again["examples"]):
        assert a["overall"] == b["overall"], (a["name"], a["overall"], b["overall"])
        assert b["passed"] == b["n_checks"]
