"""Flask test-client integration tests for every endpoint."""
import json

import pytest

from src.api.app import create_app


@pytest.fixture(scope="module")
def client(tiny_env):
    cfg, pm, eng = tiny_env
    app = create_app(cfg, pm, eng)
    app.testing = True
    return app.test_client(), pm


def test_health(client):
    c, _ = client
    j = c.get("/health").get_json()
    assert j["status"] == "ok" and j["faiss_index"]["size"] > 0
    assert "available" in j["gpu"] and "two_tower" in j["models"] and "uptime_s" in j


def test_presets(client):
    c, _ = client
    ps = c.get("/api/v1/users/presets").get_json()["presets"]
    assert [p["preset_id"] for p in ps] == ["loyalist", "shifter", "bopis", "cold"]
    assert ps[3]["initial_session"] == []


@pytest.mark.parametrize("preset", ["loyalist", "shifter", "bopis", "cold"])
def test_recommend_all_personas(client, preset):
    c, _ = client
    r = c.post("/api/v1/homepage/recommend", json={"preset_id": preset})
    assert r.status_code == 200
    j = r.get_json()
    assert [x["id"] for x in j["carousels"]] == ["continue", "top_picks", "bopis", "discovery"]
    item = j["carousels"][1]["items"][0]
    assert set(item["probs"]) == {"pCTR", "pATC", "pCVR", "pReturn", "pRetention"} and item["badge"]
    assert j["funnel"]["retrieved"] >= j["funnel"]["displayed"] > 0
    assert j["latency_ms"]["total"] > 0


def test_session_events_update_recommendations(client):
    c, _ = client
    r0 = c.post("/api/v1/homepage/recommend", json={"preset_id": "cold", "session_id": "t1"}).get_json()
    assert r0["session_items"] == []
    for i in (3, 4, 5):
        e = c.post("/api/v1/session/event", json={"session_id": "t1", "preset_id": "cold", "item_id": i,
                                                   "event_type": "click"})
        assert e.status_code == 200
    assert e.get_json()["session_items"] == [3, 4, 5]
    r1 = c.post("/api/v1/homepage/recommend", json={"preset_id": "cold", "session_id": "t1"}).get_json()
    assert r1["session_items"] == [3, 4, 5]
    assert [i["item_id"] for i in r1["carousels"][1]["items"]] != [i["item_id"] for i in r0["carousels"][1]["items"]]
    assert c.delete("/api/v1/session/t1").get_json()["reset"]


def test_objective_and_bopis_overrides(client):
    c, _ = client
    j = c.post("/api/v1/homepage/recommend", json={"preset_id": "loyalist", "bopis_only": True, "mmr": False,
                                                    "objective": {"mmr_lambda": 0.2, "carousel_size": 6}}).get_json()
    assert all(len(x["items"]) <= 6 for x in j["carousels"])
    assert j["objective"]["mmr_lambda"] == 0.2
    assert all(i["store_pickup"] for x in j["carousels"] for i in x["items"])


@pytest.mark.parametrize("path,body", [
    ("/api/v1/homepage/recommend", {}),
    ("/api/v1/homepage/recommend", {"preset_id": "nope"}),
    ("/api/v1/homepage/recommend", {"user_id": 10 ** 9}),
    ("/api/v1/homepage/recommend", {"user_id": 1, "store_id": 999}),
    ("/api/v1/session/event", {"session_id": "x"}),
    ("/api/v1/session/event", {"session_id": "x", "item_id": 1, "event_type": "teleport"}),
    ("/api/v1/session/event", {"session_id": "x", "item_id": 10 ** 9, "event_type": "click"}),
])
def test_validation_errors(client, path, body):
    c, _ = client
    r = c.post(path, json=body)
    assert r.status_code == 400 and "error" in r.get_json()


def test_metrics_endpoint_and_swagger(client, tiny_env):
    c, pm = client
    from src.evaluation.metrics import run_offline_eval
    cfg, _, eng = tiny_env
    if not pm.metric("offline_eval_summary.json").exists():
        run_offline_eval(eng, pm, cfg)
    j = c.get("/api/v1/metrics").get_json()
    assert "offline_eval_summary" in j and "latency_benchmarks" in j
    assert c.get("/apidocs/").status_code == 200
    spec = c.get("/apispec_1.json").get_json()
    assert "/api/v1/homepage/recommend" in spec["paths"] and "/health" in spec["paths"]


def test_telemetry_is_logged(client):
    c, pm = client
    c.get("/health")
    lines = [json.loads(x) for x in pm.log("flask_api_telemetry.jsonl").read_text().splitlines()]
    assert any(l["path"] == "/health" and l["status"] == 200 and "latency_ms" in l for l in lines)
    assert any(l.get("pipeline_ms") for l in lines)
