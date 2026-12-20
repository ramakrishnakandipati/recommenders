"""Pipeline orchestrator: env check -> data -> embeddings -> graph -> visualizations -> ranker -> evaluation -> feedback seed."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402
from src.utils.artifacts import verify  # noqa: E402
from src.utils.io_utils import write_json  # noqa: E402
from src.utils.logging_utils import get_logger, jlog  # noqa: E402

log = get_logger("pipeline")


def stage_env() -> dict:
    import torch
    info = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(), "device": settings.device, "torch_cuda_build": torch.version.cuda}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_total_mb=round(p.total_memory / 2 ** 20), compute_capability="%d.%d" % (p.major, p.minor))
    try:
        import faiss
        info["faiss"] = {"version": faiss.__version__, "gpu_api": hasattr(faiss, "StandardGpuResources"),
                         "gpus": faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0}
    except Exception as e:
        info["faiss"] = {"error": str(e)[:80]}
    import xgboost
    info["xgboost"] = xgboost.__version__
    from src.llm.qwen_vl_client import QwenVLClient
    info["vlm"] = QwenVLClient().health()
    write_json(settings.p("metrics", "environment.json"), info)
    jlog(log, "environment", **{k: v for k, v in info.items() if k != "platform"})
    return info


def stage_data() -> None:
    from src.data.synthetic_catalog import generate_all
    generate_all()


def stage_embeddings() -> None:
    from src.models.multimodal_encoder import build_embeddings
    build_embeddings()


def stage_graph() -> None:
    from src.models.covisitation_graph import build_graph
    build_graph()


def stage_viz() -> None:
    from src.data.feature_visualizer import generate_all
    generate_all()


def stage_ranker() -> None:
    from src.models.runtime import load_retriever
    from src.models.substitution_ranker import train_ranker
    train_ranker(load_retriever(with_ranker=False))


def stage_eval() -> None:
    from src.evaluation.offline_metrics import latency_benchmark, run_offline_eval
    from src.models.runtime import load_retriever
    rt = load_retriever()
    run_offline_eval(rt)
    latency_benchmark(rt)


def stage_flows() -> None:
    from src.evaluation.flow_report import build_flow_report
    from src.models.runtime import load_retriever
    build_flow_report(load_retriever())


def stage_feedback() -> None:
    """Seed feedback_events.jsonl with replay-simulated shopper events (flagged simulated=true)."""
    from src.models.runtime import load_retriever
    rt = load_retriever()
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    ev = ev[ev["split"] == "test"].sample(400, random_state=settings.seed)
    rng = np.random.default_rng(settings.seed)
    t = time.time() - 3600
    out = settings.p("metrics", "feedback_events.jsonl")
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for r in ev.itertuples(index=False):
            res = rt.retrieve(r.oos_sku, r.node, k=3)
            shown = [c["sku_id"] for c in res["candidates"]]
            if not shown:
                continue
            base = {"sku_id": r.oos_sku, "node": r.node, "session_id": r.session_id, "simulated": True}
            t += float(rng.uniform(1, 9)); n += 1
            fh.write(json.dumps({"ts": t, "event_id": "sim%06d" % n, "action": "impression", "substitute_id": shown[0], "rank": None, **base}) + "\n")
            if r.switched_sku in shown and r.clicked:
                rank = shown.index(r.switched_sku) + 1
                n += 1; fh.write(json.dumps({"ts": t + 2, "event_id": "sim%06d" % n, "action": "click", "substitute_id": r.switched_sku, "rank": rank, **base}) + "\n")
                if r.cart_recovered:
                    n += 1; fh.write(json.dumps({"ts": t + 9, "event_id": "sim%06d" % n, "action": "cart_recovery", "substitute_id": r.switched_sku, "rank": rank, **base}) + "\n")
    jlog(log, "feedback_seeded", events=n)


STAGES = [("env", stage_env), ("data", stage_data), ("embeddings", stage_embeddings), ("graph", stage_graph),
          ("viz", stage_viz), ("ranker", stage_ranker), ("eval", stage_eval), ("flows", stage_flows), ("feedback", stage_feedback)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these stages: " + ",".join(n for n, _ in STAGES))
    a = ap.parse_args()
    t_all = time.time()
    for name, fn in STAGES:
        if a.only and name not in a.only:
            continue
        t = time.time()
        jlog(log, "stage_start", stage=name)
        fn()
        jlog(log, "stage_done", stage=name, seconds=round(time.time() - t, 1))
    problems = verify(["data", "models", "viz", "plots", "metrics"]) if not a.only else []
    if problems:
        jlog(log, "artifact_problems", problems=problems)
        print("\n".join(problems)); return 1
    jlog(log, "pipeline_done", seconds=round(time.time() - t_all, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
