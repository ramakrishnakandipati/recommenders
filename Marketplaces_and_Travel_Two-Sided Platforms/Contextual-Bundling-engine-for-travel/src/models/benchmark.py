"""Engine benchmark: latency breakdown + margin / discount guardrail audit over random live recommendations."""
from __future__ import annotations

import json
import time

import numpy as np

from config.settings import DISC_MAX, DISC_MIN, HUB_LIST, MARGIN_FLOOR, get_settings
from src.models import charts


def run_benchmark(n: int = 60, engine=None) -> dict:
    from src.services.bundling_engine import BundlingEngine
    s = get_settings()
    eng = engine or BundlingEngine()
    rng = np.random.default_rng(11)
    ids = eng.accounts.account_id.values
    for _ in range(3):                                     # warm-up (CUDA kernels / cuDNN / xgboost)
        eng.recommend(_random_req(rng, ids), record=False)
    lat = {k: [] for k in ("stage1_gpu_ms", "stage2_dcn_ms", "stage3_bandit_ms", "pricing_ms", "total_ms")}
    viol, disc_bad, pol_ok, n_b, arms = 0, 0, 0, 0, np.zeros(4, int)
    for _ in range(n):
        res = eng.recommend(_random_req(rng, ids), record=False)
        for k in lat:
            lat[k].append(res["latency_ms"][k])
        arms[res["bandit"]["arm_index"]] += 1
        for b in res["bundles"]:
            n_b += 1
            p = b["pricing"]
            viol += p["net_margin_pct"] < MARGIN_FLOOR - 1e-6
            d = p["discount_applied_pct"] / 100.0
            disc_bad += not (d < 1e-9 or (DISC_MIN - 1e-6 <= d <= DISC_MAX + 1e-6))
            pol_ok += b["badges"]["policy_compliant"]
    stats = {k: {"mean": float(np.mean(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))} for k, v in lat.items()}
    audit = {"n_recommendations": n, "n_bundles": n_b, "margin_floor_violations": int(viol), "discount_range_violations": int(disc_bad),
             "policy_compliant_share": pol_ok / max(n_b, 1), "arm_counts": arms.tolist()}
    path = s.out_dir / "metrics.json"
    m = json.loads(path.read_text())
    m["telemetry"] = {"latency": stats, "engine_margin_audit": audit, "gpu": eng.gpu_status(), "llm": eng.qwen.health(),
                      "benchmarked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.write_text(json.dumps(m, indent=1))
    charts.latency(s.chart_dir / "latency_breakdown.png",
                   {"Stage 1 candidates (GPU)": stats["stage1_gpu_ms"]["mean"], "Stage 2 DCNv2 (GPU)": stats["stage2_dcn_ms"]["mean"],
                    "Stage 3 uplift + bandit": stats["stage3_bandit_ms"]["mean"], "Opaque pricing + re-score": stats["pricing_ms"]["mean"]},
                   stats["total_ms"]["p95"])
    print(f"[benchmark] total mean={stats['total_ms']['mean']:.0f}ms p95={stats['total_ms']['p95']:.0f}ms | "
          f"margin violations={viol} discount violations={disc_bad} over {n_b} bundles", flush=True)
    return m["telemetry"]


def _random_req(rng, ids) -> dict:
    o, d = rng.choice(len(HUB_LIST), 2, replace=False)
    import datetime as dt
    return {"account_id": str(rng.choice(ids)), "origin": HUB_LIST[o], "destination": HUB_LIST[d],
            "trip_duration_days": int(rng.integers(1, 10)), "party_size": int(rng.integers(1, 7)),
            "departure_date": (dt.date.today() + dt.timedelta(days=int(rng.integers(5, 80)))).isoformat(), "use_llm_pitch": False}


if __name__ == "__main__":
    run_benchmark()
