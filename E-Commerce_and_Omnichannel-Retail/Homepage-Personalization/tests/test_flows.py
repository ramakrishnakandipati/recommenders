"""Flow scenarios: >= 2 examples per flow, stage metrics present, flow-specific behaviour."""
import json

import pytest

from src.flows import FLOW_ORDER, run_flows


@pytest.fixture(scope="module")
def result(tiny_env):
    _, pm, eng = tiny_env
    return run_flows(eng, pm), pm


def test_four_flows_with_at_least_two_examples_each(result):
    res, _ = result
    assert [f["id"] for f in res["flows"]] == FLOW_ORDER
    for f in res["flows"]:
        assert len(f["examples"]) >= 2, f["id"]
        assert len({e["user_id"] for e in f["examples"]}) == len(f["examples"])


def test_every_step_reports_metrics_for_all_stages(result):
    res, _ = result
    for f in res["flows"]:
        for ex in f["examples"]:
            for s in ex["steps"]:
                t = s["trace"]
                assert {"ann_candidates", "top10_mean_cosine", "top_categories"} <= set(t["retrieval"])
                assert {"pass_rate", "dropped_inventory", "dropped_geo_fence"} <= set(t["rules"])
                assert set(t["mmoe"]["mean_probs"]) == {"pCTR", "pATC", "pCVR", "pReturn", "pRetention"}
                assert t["assembly"]["duplicates"] == 0 and t["assembly"]["displayed"] > 0
                assert s["latency_ms"]["total"] > 0


def test_bopis_step_shrinks_candidates_and_items_are_store_pickup(result):
    res, _ = result
    f = next(x for x in res["flows"] if x["id"] == "bopis")
    for ex in f["examples"]:
        online, only = ex["steps"]
        assert only["trace"]["rules"]["after_purchase_suppression"] < online["trace"]["rules"]["after_purchase_suppression"]
        assert all("Pick up" in i["badge"] or "Ship or Pick up" in i["badge"] for c in only["carousels"] for i in c["items"])


def test_session_shift_flow_moves_continue_carousel_toward_new_category(result):
    res, _ = result
    f = next(x for x in res["flows"] if x["id"] == "session_shift")
    for ex in f["examples"]:
        before, after = ex["steps"]
        assert after["target_category_share_continue"] >= before["target_category_share_continue"]
        assert after["target_category_share_page"] >= before["target_category_share_page"]


def test_cold_start_flow_starts_with_empty_session(result):
    res, _ = result
    f = next(x for x in res["flows"] if x["id"] == "cold_start")
    for ex in f["examples"]:
        assert ex["steps"][0]["session_items"] == [] and len(ex["steps"][1]["session_items"]) == 4


def test_flow_results_json_and_plot(result, tiny_env):
    _, pm = result
    cfg, _, eng = tiny_env
    from src.evaluation.visualizer import plot_flows
    assert json.loads(pm.metric("flow_results.json").read_text())["flows"]
    plot_flows(pm)
    assert pm.plot("end_to_end_flow_metrics.png").stat().st_size > 5000
