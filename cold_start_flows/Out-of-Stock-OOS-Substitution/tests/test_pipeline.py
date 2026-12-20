"""Pytest suite: artifacts, alpha routing, guardrails, GPU/CPU paths, cold-start, VLM fallback and Flask endpoints.

Run after `python scripts/run_pipeline.py` (run_e2e.sh does this). The VLM is forced off so CI never needs the server."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from config.settings import NODES, settings
from src.data.feature_store import facets_compatible
from src.llm.qwen_vl_client import QwenVLClient, rule_extract
from src.models.covisitation_graph import CovisGraph, build_graph, mine_pairs
from src.models.hybrid_retriever import alpha_of
from src.models.multimodal_encoder import HashedEncoder, VectorIndex
from src.models.runtime import load_retriever
from src.utils.artifacts import EXPECTED, verify


@pytest.fixture(scope="session")
def rt():
    return load_retriever()


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    from src.api.app import create_app
    from src.api.service import Service
    svc = Service(with_vlm=False, feedback_path=tmp_path_factory.mktemp("fb") / "feedback.jsonl")
    app = create_app(svc)
    app.testing = True
    return app.test_client()


def _oos_pairs(rt, n=25, cold=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(rt.store)):
        sku = rt.store.sku_ids[i]
        if cold is not None and (rt.n_events(sku) == 0) != cold:
            continue
        zero = np.where(rt.store.stock[i] == 0)[0]
        if len(zero):
            out.append((sku, rt.store.nodes[int(zero[0])]))
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------ artifacts
def test_expected_artifacts_present_and_valid():
    problems = verify(["data", "models", "viz", "plots", "metrics"])
    assert problems == []


@pytest.mark.skipif(os.environ.get("CHECK_SCREENSHOTS") != "1", reason="screenshots exist only after verify_e2e_ui.py")
def test_screenshots_present():
    assert verify(["screenshots"]) == []


def test_catalog_inventory_and_events_shape():
    cat = pd.read_parquet(settings.p("data", "catalog.parquet"))
    inv = pd.read_parquet(settings.p("data", "inventory.parquet"))
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    assert len(cat) == 1500 and cat["vertical"].nunique() == 4
    assert set(inv["node"]) == set(NODES) and (inv["qty"] >= 0).all() and inv["qty"].max() <= 50
    assert set(inv["status"]) == {"oos", "low", "healthy"}
    assert len(ev) == 50000
    cold = set(cat.loc[cat["is_cold"], "sku_id"])
    assert abs(len(cold) / 1500 - 0.20) < 0.01
    assert not (set(ev.loc[ev["split"] == "graph", "oos_sku"]) & cold)  # cold SKUs have zero graph history


# ------------------------------------------------------------------ alpha
def test_alpha_formula():
    assert alpha_of(0, 15) == 0.0
    assert alpha_of(15, 15) == pytest.approx(0.5)
    vals = [alpha_of(n, 15) for n in range(0, 500, 5)]
    assert all(a < b for a, b in zip(vals, vals[1:])) and vals[-1] < 1.0
    assert alpha_of(100, 5) > alpha_of(100, 50)  # larger tau -> slower trust in behaviour


def test_graph_matches_event_counts(rt):
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    n = ev[ev["split"] == "graph"].groupby("oos_sku").size()
    for sku in n.index[:20]:
        assert rt.n_events(sku) == n[sku]
    assert (rt.graph._trans_np.sum(1) <= 1.0001).all()
    assert (rt.graph._ppmi_np >= 0).all()


# ------------------------------------------------------------------ guardrails
def test_hard_facet_rules():
    base = {"leaf": "milk", "dietary_tags": "vegan", "unit_size_oz": 64.0, "pack_count": 1}
    assert facets_compatible(base, {**base, "dietary_tags": "vegan|organic"})[0]
    assert facets_compatible(base, {**base, "dietary_tags": ""}) == (False, "dietary_tags_missing:vegan")
    assert facets_compatible(base, {**base, "unit_size_oz": 32.0})[1] == "unit_size_mismatch"
    shoe = {"leaf": "trail_running_shoes", "size": "9", "gender": "men", "waterproof_rating": 1}
    assert facets_compatible(shoe, {**shoe, "size": "10"})[1] == "size_mismatch"
    assert facets_compatible(shoe, {**shoe, "gender": "women"})[1] == "gender_mismatch"
    assert facets_compatible(shoe, {**shoe, "gender": "unisex", "waterproof_rating": 2})[0]
    assert facets_compatible(shoe, {**shoe, "waterproof_rating": 0})[1] == "waterproof_rating_lower"
    chg = {"leaf": "usb_c_gan_charger", "wattage_min": 65, "connector_type": "USB-C", "compatible_device": "laptop"}
    assert facets_compatible(chg, {**chg, "wattage_min": 45})[1] == "wattage_lower"
    assert facets_compatible(chg, {**chg, "connector_type": "2x USB-C"})[1] == "connector_mismatch"
    assert facets_compatible(chg, {**chg, "leaf": "laptop_sleeve"})[1] == "different_leaf_category"


def test_retrieval_respects_all_guardrails(rt):
    for sku, node in _oos_pairs(rt, 25):
        res = rt.retrieve(sku, node, k=10, safety_stock_min=2, max_price_increase_pct=30)
        src = rt.store.row(sku)
        for c in res["candidates"]:
            rec = rt.store.row(c["sku_id"])
            assert c["stock_qty"] >= 2 and rt.store.available_qty(c["sku_id"], node) >= 2
            assert facets_compatible(src, rec)[0] and rec["leaf"] == src["leaf"]
            assert rec["price"] / src["price"] - 1 <= 0.30 + 1e-9
            assert c["sku_id"] != sku
        assert res["latency_ms"]["total_ms"] > 0


def test_safety_stock_and_price_cap_produce_rejection_reasons(rt):
    sku, node = _oos_pairs(rt, 1)[0]
    strict = rt.retrieve(sku, node, k=5, safety_stock_min=51, max_price_increase_pct=0)
    assert strict["candidates"] == []
    reasons = {r["reason"].split(":")[0] for r in strict["rejected"]}
    assert "insufficient_stock" in reasons
    loose = rt.retrieve(sku, node, k=5, safety_stock_min=0, max_price_increase_pct=1000)
    assert len(loose["candidates"]) >= len(rt.retrieve(sku, node, k=5)["candidates"])


def test_alpha_override_and_tau_change_scores(rt):
    sku, node = next(p for p in _oos_pairs(rt, 60, cold=False))
    a0 = rt.retrieve(sku, node, k=5, alpha_override=0.0, use_ranker=False)
    a1 = rt.retrieve(sku, node, k=5, alpha_override=1.0, use_ranker=False)
    assert a0["alpha"] == 0.0 and a1["alpha"] == 1.0
    assert [c["sku_id"] for c in a0["candidates"]] != [c["sku_id"] for c in a1["candidates"]]
    t_small = rt.retrieve(sku, node, k=3, tau=1)["alpha"]
    t_big = rt.retrieve(sku, node, k=3, tau=500)["alpha"]
    assert t_small > t_big


# ------------------------------------------------------------------ cold-start routing
def test_cold_start_routes_to_content_only(rt):
    sku, node = _oos_pairs(rt, 1, cold=True)[0]
    res = rt.retrieve(sku, node, k=5, use_ranker=False)
    assert res["cold_start"] and res["N_i"] == 0 and res["alpha"] == 0.0
    assert res["candidates"], "cold-start SKU must still get substitutes"
    assert all(c["scores"]["s_graph"] == 0.0 for c in res["candidates"])
    hy = [c["scores"]["s_hybrid"] for c in res["candidates"]]
    ct = [c["scores"]["s_content"] for c in res["candidates"]]
    assert hy == ct  # alpha = 0 -> hybrid score == content score


# ------------------------------------------------------------------ ranker
def test_ranker_outputs_probabilities_and_metadata(rt):
    sku, node = _oos_pairs(rt, 1)[0]
    c = rt.candidates(sku, node)
    p = rt.ranker.predict(c["X"])
    assert p.shape == (len(c["surv"]),) and ((p >= 0) & (p <= 1)).all()
    meta = rt.ranker.metadata()
    assert "feature_cols" in meta and meta["device"] in ("cuda", "cpu")
    hist = json.loads(settings.p("metrics", "training_history.json").read_text())
    assert hist["xgboost"]["summary"]["tree_method"] == "hist"
    assert hist["xgboost"]["summary"]["test"]["auc"] > 0.7


def test_ranker_predict_is_safe_across_threads_and_instances(rt):
    """Regression: XGBoost's CUDA predictor killed the process when predict() ran on a second thread (Flask workers)."""
    from concurrent.futures import ThreadPoolExecutor
    from src.models.substitution_ranker import MODEL_PATH_NAME, SubstitutionRanker
    other = SubstitutionRanker.load(settings.p("models", MODEL_PATH_NAME))
    sku, node = _oos_pairs(rt, 1)[0]
    X = rt.candidates(sku, node)["X"]
    ref = rt.ranker.predict(X)
    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda i: (rt.ranker if i % 2 else other).predict(X), range(12)))
    assert all(np.allclose(o, ref, atol=1e-6) for o in outs)
    big = np.vstack([X] * (2000 // len(X) + 1))  # >= GPU_BATCH_MIN rows on the main thread -> CUDA path, same probabilities as the CPU copy
    p_gpu = rt.ranker.predict(big)
    if torch.cuda.is_available():
        assert rt.ranker.last_backend == "cuda"
    assert np.allclose(p_gpu[: len(X)], ref, atol=1e-4)


def test_eval_summary_sanity():
    s = json.loads(settings.p("metrics", "offline_eval_summary.json").read_text())
    o = s["overall"]
    assert o["Hybrid"]["aep@5"] == pytest.approx(1.0) and o["Hybrid+XGBoost"]["aep@5"] == pytest.approx(1.0)
    assert o["Hybrid+XGBoost"]["recall@5"] >= o["Content-only"]["recall@5"]
    assert o["Hybrid+XGBoost"]["recall@10"] >= o["Hybrid+XGBoost"]["recall@3"] >= o["Hybrid+XGBoost"]["recall@1"]
    cold = s["cold_vs_warm"]["cold"]
    assert cold["Hybrid"]["recall@5"] > cold["Graph-only"]["recall@5"]  # graph has no signal for cold SKUs
    slices = pd.read_csv(settings.p("metrics", "offline_eval_slices.csv"))
    assert {"category", "fulfillment_node", "cold_start_tier"} <= set(slices["slice_type"])


# ------------------------------------------------------------------ GPU / CPU paths
def test_cpu_paths_work_without_cuda():
    idx = VectorIndex(512, device="cpu")
    v = np.random.default_rng(0).normal(size=(50, 512)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    idx.add(v)
    s, i = idx.search(v[:3], 5)
    assert list(i[:, 0]) == [0, 1, 2] and np.allclose(s[:, 0], 1.0, atol=1e-4)
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    skus = pd.read_parquet(settings.p("data", "catalog.parquet"), columns=["sku_id"])["sku_id"].tolist()
    g = build_graph(ev, skus, device="cpu", save=False)
    assert g.device == "cpu" and g.N.sum() == (ev["split"] == "graph").sum()
    rt_cpu = load_retriever(device="cpu")
    sku, node = _oos_pairs(rt_cpu, 1)[0]
    assert rt_cpu.retrieve(sku, node, k=3)["candidates"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_paths_use_cuda(rt):
    assert rt.graph.device == "cuda" and rt.graph.score.is_cuda
    assert rt.ranker.device == "cuda" and rt.ranker.metadata()["device"] == "cuda"
    rt.ranker.predict(np.zeros((3000, 11), dtype=np.float32))
    assert rt.ranker.last_backend == "cuda"


def test_mine_pairs_respects_session_leaf_and_time():
    ev = pd.DataFrame({"session_id": ["a", "a", "b"], "leaf": ["milk", "milk", "milk"], "oos_sku": ["x", "y", "x"],
                       "switched_sku": ["p", "q", "r"], "ts_oos": [0.0, 5000.0, 0.0], "ts_switch": [10.0, 5010.0, 20.0]})
    m = mine_pairs(ev, 0.01)
    assert set(zip(m["oos_sku"], m["switched_sku"])) == {("x", "p"), ("y", "q"), ("x", "r")}  # a.x never pairs with a.q (too late)
    assert m.loc[m["switched_sku"] == "p", "w"].iloc[0] == pytest.approx(np.exp(-0.1))


def test_hashed_encoder_fallback_is_deterministic():
    e = HashedEncoder()
    a, b = e.encode_texts(["vegan milk 64 oz"]), e.encode_texts(["vegan milk 64 oz"])
    assert a.shape == (1, 512) and np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-4


# ------------------------------------------------------------------ VLM fallback
def test_vlm_disabled_uses_rules(rt):
    cli = QwenVLClient(enabled=False)
    assert cli.health()["status"] == "disabled"
    out = cli.extract_facets(settings.p("images", "sku_0001.png"), "Meadow Farm Organic Oat Milk 64 oz 2-pack vegan")
    assert out["source"] == "fallback" and out["leaf"] == "milk"
    assert out["facets"]["unit_size_oz"] == 64.0 and out["facets"]["pack_count"] == 2 and "vegan" in out["facets"]["dietary_tags"]


def test_vlm_unreachable_server_falls_back_and_opens_circuit(rt):
    cli = QwenVLClient(base_url="http://127.0.0.1:9/v1", timeout=1.0, enabled=True)
    assert cli.health()["status"] == "offline"
    sku, node = _oos_pairs(rt, 1)[0]
    res = rt.retrieve(sku, node, k=2)
    items = [{"rec": rt.store.row(c["sku_id"]), "diff": c["diff"], "badges": c["badges"]} for c in res["candidates"]]
    out = cli.rationales(rt.store.row(sku), items)
    assert all(o["source"] == "fallback" and o["text"] for o in out)
    assert not cli._available()  # circuit open: next calls skip the network entirely


def test_rule_extract_charger_and_tumbler():
    f = rule_extract("VoltEdge Black USB-C GaN Charger 65W")
    assert f["leaf"] == "usb_c_gan_charger" and f["facets"]["wattage_min"] == 65 and f["facets"]["connector_type"] == "USB-C"
    t = rule_extract("Frostline Grey Insulated Tumbler 32 oz stainless")
    assert t["leaf"] == "insulated_tumbler" and t["facets"]["capacity_oz"] == 32.0


# ------------------------------------------------------------------ Flask API
def test_health_endpoint(client):
    r = client.get("/health")
    j = r.get_json()
    assert r.status_code == 200 and j["status"] == "ok"
    assert "available" in j["cuda"] and j["catalog_skus"] >= 1500
    assert all(v["loaded"] for v in j["artifacts"].values()) and j["ranker"]["loaded"]
    assert j["vlm"]["status"] == "disabled"


def test_substitute_endpoint(client, rt):
    sku, node = _oos_pairs(rt, 1, cold=False)[0]
    r = client.post("/api/v1/substitute", json={"sku_id": sku, "node": node, "k": 4, "rationale": True})
    j = r.get_json()
    assert r.status_code == 200 and 1 <= len(j["candidates"]) <= 4
    c = j["candidates"][0]
    assert {"s_graph", "s_visual", "s_text", "s_hybrid", "p_accept"} <= set(c["scores"])
    assert c["badges"] and c["rationale"]["source"] == "fallback" and c["rationale"]["text"]
    assert {"faiss_ms", "graph_ms", "filter_ms", "xgb_ms", "total_ms"} <= set(j["latency_ms"])


@pytest.mark.parametrize("payload", [{}, {"sku_id": "nope"}, {"sku_id": "sku_0001", "node": "MARS"}, {"sku_id": "sku_0001", "k": 0},
                                      {"sku_id": "sku_0001", "alpha_override": 3}])
def test_substitute_validation_errors(client, payload):
    r = client.post("/api/v1/substitute", json=payload)
    assert r.status_code == 400 and "error" in r.get_json()


def test_non_json_body_rejected(client):
    assert client.post("/api/v1/substitute", data="not json").status_code == 400


def test_cold_start_enrich_endpoint(client):
    before = client.get("/health").get_json()["index"]["n_vectors"]
    body = {"title": "Aero Cook Teal Insulated Tumbler 30 oz stainless steel", "specs": "capacity 30 oz; stainless steel",
            "image_path": "outputs/data/images/sku_1200.png", "price": 31.5, "node": "STORE_FL_01", "k": 4}
    r = client.post("/api/v1/cold-start/enrich", json=body)
    j = r.get_json()
    assert r.status_code == 200, j
    assert j["substitutes"]["alpha"] == 0.0 and j["substitutes"]["cold_start"] and j["substitutes"]["N_i"] == 0
    assert j["substitutes"]["candidates"] and j["extraction"]["leaf"] == "insulated_tumbler"
    assert j["extraction"]["source"] == "fallback" and j["index_size"] == before + 1
    s = client.post("/api/v1/substitute", json={"sku_id": j["sku_id"], "node": "STORE_FL_01"})
    assert s.status_code == 200  # the new SKU is now a first-class catalog member


def test_enrich_rejects_bad_input(client):
    assert client.post("/api/v1/cold-start/enrich", json={"title": "x"}).status_code == 400
    r = client.post("/api/v1/cold-start/enrich", json={"title": "Some thing", "image_path": "C:/Windows/win.ini"})
    assert r.status_code == 400 and "inside the project" in r.get_json()["error"]
    assert client.post("/api/v1/cold-start/enrich", json={"title": "Some thing", "image_path": "outputs/nope.png"}).status_code == 400


def test_feedback_updates_kpis(client):
    k0 = client.get("/api/v1/kpis").get_json()
    for a, sub in (("impression", None), ("click", "sku_0002"), ("cart_recovery", "sku_0002")):
        r = client.post("/api/v1/feedback", json={"action": a, "sku_id": "sku_0001", "substitute_id": sub, "simulated": True})
        assert r.status_code == 200
    k1 = client.get("/api/v1/kpis").get_json()
    assert (k1["impressions"], k1["clicks"], k1["cart_recoveries"]) == (k0["impressions"] + 1, k0["clicks"] + 1, k0["cart_recoveries"] + 1)
    assert 0 <= k1["substitution_ctr"] <= 1 and 0 <= k1["cart_recovery_rate"] <= 1
    assert client.post("/api/v1/feedback", json={"action": "click", "sku_id": "sku_0001"}).status_code == 400
    assert client.post("/api/v1/feedback", json={"action": "dance", "sku_id": "sku_0001"}).status_code == 400


def test_swagger_ui_and_spec(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec.json").get_json()
    assert {"/health", "/api/v1/substitute", "/api/v1/cold-start/enrich", "/api/v1/feedback"} <= set(spec["paths"])


def test_flow_report_has_five_flows_two_examples_and_stage_metrics():
    r = json.loads(settings.p("metrics", "flow_report.json").read_text(encoding="utf-8"))
    assert list(r["flows"]) == ["warm_high", "warm_blend", "cold_start", "stock_pressure", "facet_conflict"]
    for k, f in r["flows"].items():
        o = f["overall"]
        assert o["n_events"] > 100 and o["n_positive"] > 50, k
        assert [s["stage"] for s in o["stages"]] == ["pool", "facets", "stock", "price"]
        sizes = [s["median_size"] for s in o["stages"]]
        assert sizes == sorted(sizes, reverse=True), "each guardrail can only shrink the candidate set: " + k
        assert all(0.9 <= s["target_retention"] <= 1.0 for s in o["stages"]), k
        for p in ("Graph-only", "Content-only", "Hybrid", "Hybrid+XGBoost"):
            assert 0.0 <= o["policies"][p]["recall@5"] <= 1.0
        assert o["policies"]["Hybrid"]["aep@5"] == 1.0 and o["policies"]["Hybrid+XGBoost"]["aep@5"] == 1.0
        assert len(f["examples"]) >= 2 and len({e["source"] for e in f["examples"]}) >= 2, k
        for e in f["examples"]:
            t = e["trace"]
            assert 1 <= len(t["final_top"]) <= 5 and t["n_eligible"] >= len(t["final_top"])
            assert all(c["stock_qty"] >= settings.safety_stock_min for c in t["final_top"])
            assert e["metrics"]["stages"][0]["median_size"] >= e["metrics"]["stages"][-1]["median_size"]
    for e in r["flows"]["cold_start"]["examples"]:
        assert e["trace"]["N_i"] == 0 and e["trace"]["alpha"] == 0.0
    for e in r["flows"]["warm_high"]["examples"]:
        assert e["trace"]["alpha"] >= 0.6
    assert r["flows"]["cold_start"]["overall"]["policies"]["Graph-only"]["recall@5"] < \
        r["flows"]["cold_start"]["overall"]["policies"]["Hybrid+XGBoost"]["recall@5"]


def test_zz_logs_populated_after_api_and_vlm_activity():
    """Runs last: request/VLM logs only exist once the API tests above have made calls."""
    assert verify(["logs"]) == []
    assert '"path": "/health"' in settings.p("logs", "flask_api.log").read_text(encoding="utf-8")
