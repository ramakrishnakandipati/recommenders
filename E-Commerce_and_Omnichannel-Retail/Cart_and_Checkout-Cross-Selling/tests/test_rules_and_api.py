"""Tests for the checkout rules engine and the Flask API."""
import numpy as np
import pandas as pd
import pytest

from src.data.dataset import CatalogIndex
from src.engine.pipeline import artifacts_ready
from src.engine.rules_engine import RuleParams, RulesEngine


def _engine():
    rows = [  # id: l3, l2, price, multi
        ("Blazer", "Outerwear", 60.0, False), ("Blazer", "Outerwear", 70.0, False), ("Chinos", "Bottoms", 20.0, False),
        ("Leather Belt", "Belts", 12.0, False), ("Loafers", "Dress Shoes", 25.0, False), ("Graphic Tee", "Tops", 10.0, True),
        ("Graphic Tee", "Tops", 11.0, True), ("Oxford Shirt", "Tops", 15.0, False), ("Dress Socks", "Scarves & Socks", 9.0, True),
        ("Silk Scarf", "Scarves & Socks", 14.0, False), ("Laptop", "Computing", 500.0, False)]
    df = pd.DataFrame([{"sku_id": f"SKU_{i:04d}", "title": f"item{i}", "category_l1": "Apparel", "category_l2": l2, "category_l3": l3,
                        "style_tag": "Minimalist", "price": p, "margin_pct": 0.5, "is_multi_buy": m, "popularity": 1.0}
                       for i, (l3, l2, p, m) in enumerate(rows)])
    cat = CatalogIndex.from_df(df)
    stock = np.full((len(df), 2), 5, np.int32)
    stock[2, 0] = 0  # Chinos out of stock at STORE_A
    return cat, RulesEngine(cat, stock, ["STORE_A", "WAREHOUSE"])


def _reasons(res):
    return {a["sku_id"]: a["reason_code"] for a in res.audit}


def test_bopis_filters_out_of_stock_only_in_bopis_mode():
    cat, eng = _engine()
    p = RuleParams(max_price_ratio=5.0)
    r = eng.apply([2, 3, 4], [3, 2, 1], [0], "BOPIS", "STORE_A", 50.0, 6, p)
    assert 2 not in r.final and _reasons(r)["SKU_0002"] == "BOPIS_STORE_OUT_OF_STOCK"
    r2 = eng.apply([2, 3, 4], [3, 2, 1], [0], "SHIP_TO_HOME", None, 50.0, 6, p)
    assert 2 in r2.final


def test_substitute_suppression_and_multi_buy_exception():
    cat, eng = _engine()
    p = RuleParams(max_price_ratio=5.0)
    r = eng.apply([1, 6, 3], [3, 2, 1], [0, 5], "SHIP_TO_HOME", None, 50.0, 6, p)  # cart: blazer + graphic tee
    assert 1 not in r.final and _reasons(r)["SKU_0001"] == "SUBSTITUTE_SAME_CATEGORY"
    assert 6 in r.final  # graphic tee is multi-buy -> allowed


def test_price_cap_with_free_shipping_bridge_exception():
    cat, eng = _engine()
    p = RuleParams(max_price_ratio=0.45)
    # cart total 20 -> cap 9; belt(12) exceeds cap; threshold 30 -> gap 10 -> belt bridges and is kept; scarf(14) with threshold 20 is not
    r = eng.apply([3], [1.0], [2], "SHIP_TO_HOME", None, 30.0, 6, p)
    assert r.final == [3]
    r = eng.apply([3], [1.0], [2], "SHIP_TO_HOME", None, 20.0, 6, p)
    assert r.final == [] and _reasons(r)["SKU_0003"] == "PRICE_ANCHOR_CAP"


def test_cart_dedupe_and_l2_diversity_cap():
    cat, eng = _engine()
    p = RuleParams(max_price_ratio=50.0, max_per_l2=2)
    r = eng.apply([0, 5, 6, 7, 3], [5, 4, 3, 2, 1], [0], "SHIP_TO_HOME", None, 500.0, 6, p)
    assert 0 not in r.final
    assert sum(cat.l2[i] == cat.l2[5] for i in r.final) <= 2
    assert "DIVERSITY_CAP_L2" in _reasons(r).values()


# ----------------------------------------------------------------------------------------------- API
pytestmark_api = pytest.mark.skipif(not artifacts_ready(), reason="run run_pipeline.py first")


@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    return create_app().test_client()


@pytestmark_api
def test_health_and_docs(client):
    h = client.get("/health").get_json()
    assert h["status"] == "ok" and "cuda_available" in h and h["faiss_index_count"] >= 2 and "vlm" in h
    assert client.get("/apidocs/").status_code == 200


@pytestmark_api
def test_recommend_ship_to_home(client):
    r = client.post("/api/v1/recommend/cart", json={"cart_skus": ["SKU_0012", "SKU_0045"], "top_k": 6, "free_shipping_threshold": 75.0})
    assert r.status_code == 200
    j = r.get_json()
    assert 0 < len(j["recommendations"]) <= 6 and set(j["latency_ms"]) >= {"retrieval_ms", "ranking_ms", "rules_ms", "vlm_ms"}
    assert not {x["sku_id"] for x in j["recommendations"]} & {"SKU_0012", "SKU_0045"}


@pytestmark_api
def test_recommend_bopis_never_returns_out_of_stock(client):
    for store in ("STORE_101", "STORE_102", "STORE_105"):
        j = client.post("/api/v1/recommend/cart", json={"cart_skus": ["SKU_0300"], "fulfillment_mode": "BOPIS", "store_id": store,
                                                        "use_vlm_stylist": True}).get_json()
        assert all(it["store_stock"] > 0 for it in j["recommendations"])
        assert all(it["vlm_styling_rationale"] for it in j["recommendations"])  # fallback template works offline
        assert j["styling"]["source"].endswith("fallback")


@pytestmark_api
def test_validation_errors_and_vlm_endpoint(client):
    assert client.post("/api/v1/recommend/cart", json={"cart_skus": ["NOPE"]}).status_code == 400
    assert client.post("/api/v1/recommend/cart", json={"cart_skus": ["SKU_0001"], "fulfillment_mode": "BOPIS"}).status_code == 400
    j = client.post("/api/v1/recommend/explain-vlm", json={"cart_skus": ["SKU_0001"], "candidate_sku": "SKU_0002"}).get_json()
    assert j["source"].endswith("fallback") and 1 <= j["visual_harmony_score"] <= 10


@pytestmark_api
def test_catalog_and_metrics(client):
    c = client.get("/api/v1/catalog?category_l3=Blazer&limit=5&include_inventory=true").get_json()
    assert c["count"] == 5 and "WAREHOUSE_ONLINE" in c["items"][0]["inventory"]
    m = client.get("/api/v1/metrics").get_json()
    assert "HitRate@10" in m["headline_full_hybrid"]
