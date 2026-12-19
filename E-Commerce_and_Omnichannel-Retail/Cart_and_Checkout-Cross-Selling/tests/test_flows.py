"""Checks the generated end-to-end flow results (4 flows x 2 examples, stage metrics, BOPIS invariants)."""
import json

import pytest

from src.utils.paths import METRIC_DIR

PATH = METRIC_DIR / "flow_results.json"


@pytest.mark.skipif(not PATH.exists(), reason="run run_pipeline.py --flows-only first")
def test_flow_results_structure_and_invariants():
    fr = json.loads(PATH.read_text(encoding="utf-8"))
    assert len(fr["flows"]) == 4
    for f in fr["flows"]:
        assert len(f["examples"]) >= 2 and f["population"]["n_carts"] > 0
        for e in f["examples"]:
            assert set(e["stages"]) == {"retrieval", "ranking", "rules", "carousel"}
            fun = e["stages"]["rules"]["funnel"]
            assert fun["retrieved"] >= fun["ranked"] >= fun["after_dedupe"] >= fun["after_bopis"] >= fun["after_price_cap"] >= fun["final"]
            if e["fulfillment_mode"] == "BOPIS":
                assert all(r["store_stock"] > 0 for r in e["recommendations"])
    assert fr["overall"]["population"]["retrieval"]["target_recall@150"] > 0.5
