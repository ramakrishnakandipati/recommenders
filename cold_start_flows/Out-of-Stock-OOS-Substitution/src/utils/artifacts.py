"""Manifest of every artifact the spec requires, with a non-empty / loadable verifier."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from config.settings import settings

EXPECTED: Dict[str, List[str]] = {
    "data": ["catalog.parquet", "inventory.parquet", "session_switches.parquet"],
    "models": ["covisitation_graph.pt", "multimodal_embeddings.npy", "faiss_multimodal.index", "substitution_ranker_xgb.json"],
    "viz": ["category_stockout_heatmap.png", "embedding_umap_clusters.png", "alpha_decay_routing_curve.png",
            "covisitation_network_sample.png", "pairwise_feature_distributions.png"],
    "plots": ["xgb_training_learning_curve.png", "shap_feature_importance.png", "recall_ndcg_at_k_comparison.png",
              "cold_vs_warm_slice_lift.png", "calibration_reliability_curve.png", "end_to_end_flow_metrics.png"],
    "metrics": ["training_history.json", "offline_eval_summary.json", "offline_eval_slices.csv", "latency_benchmark.json",
                "feedback_events.jsonl", "flow_report.json"],
    "screenshots": ["swagger_api_docs.png", "tab1_shopper_pdp_recovery.png", "tab2_hybrid_alpha_tuner.png",
                    "tab3_cold_start_vlm_inspector.png", "tab4_offline_eval_diagnostics.png", "tab5_system_telemetry_api.png",
                    "tab6_end_to_end_flows.png"],
    "logs": ["pipeline_execution.log", "training_audit.log", "flask_api.log", "vlm_inference.log"],
}


def verify(groups: List[str] = None) -> List[str]:
    """Return a list of problems (empty list == everything present, non-empty and parseable)."""
    problems: List[str] = []
    for grp in groups or list(EXPECTED):
        for name in EXPECTED[grp]:
            p: Path = settings.p(grp, name)
            if not p.exists() or p.stat().st_size == 0:
                problems.append("missing/empty: %s/%s" % (grp, name))
                continue
            try:
                if name.endswith(".parquet"):
                    import pandas as pd
                    assert len(pd.read_parquet(p)) > 0
                elif name.endswith(".json") and grp == "metrics":
                    json.loads(p.read_text(encoding="utf-8"))
                elif name.endswith(".png"):
                    from PIL import Image
                    with Image.open(p) as im:
                        im.verify()
                elif name.endswith(".npy"):
                    import numpy as np
                    assert np.load(p).ndim == 2
            except Exception as e:
                problems.append("invalid %s/%s: %s" % (grp, name, str(e)[:60]))
    imgs = list(settings.dirs["images"].glob("sku_*.png"))
    if "data" in (groups or EXPECTED) and len(imgs) < 1500:
        problems.append("expected 1500 product images, found %d" % len(imgs))
    return problems
