"""Collect every number/figure the deck shows from the project's real outputs -> deck_data.json + assets/*.png crops."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
A = HERE / "assets"
A.mkdir(exist_ok=True)
J = lambda p: json.loads((OUT / p).read_text(encoding="utf-8"))

summ = J("metrics/offline_eval_summary.json")
flows = J("metrics/flow_report.json")
for f in flows["flows"].values():          # keep the deck data small: drop heavy per-event detail
    for e in f["examples"]:
        e["trace"].pop("rejected_sample", None)
        e["trace"]["observed_switches"] = e["trace"]["observed_switches"][:5]
hist = J("metrics/training_history.json")
xs = hist["xgboost"]["summary"]
curve = hist["xgboost"]["history"]
sl = pd.read_csv(OUT / "metrics/offline_eval_slices.csv")
slices = {}
for st, g in sl.groupby("slice_type"):
    slices[st] = {s: {r.policy: {k: (None if pd.isna(getattr(r, k.replace("@", "_at_"), None)) else float(getattr(r, k.replace("@", "_at_")))) for k in ()} for r in gg.itertuples()} for s, gg in g.groupby("slice")}
slices = {}
for st, g in sl.groupby("slice_type"):
    d = {}
    for r in g.to_dict("records"):
        d.setdefault(r["slice"], {})[r["policy"]] = {k: (None if pd.isna(r[k]) else float(r[k])) for k in
                                                       ("n_events", "n_positive", "recall@1", "recall@5", "ndcg@5", "mrr", "aep@5", "ctr_replay@3", "cart_recovery_replay@3")}
    slices[st] = d
stage_s = {}
for line in (OUT / "logs/pipeline_execution.log").read_text(encoding="utf-8", errors="replace").splitlines():
    m = re.search(r'"event": "stage_done", "stage": "(\w+)", "seconds": ([\d.]+)', line)
    if m:
        stage_s[m.group(1)] = float(m.group(2))
n_tests = 33
data = {
    "summary": summ, "slices": slices, "flows": flows, "latency": J("metrics/latency_benchmark.json"), "env": J("metrics/environment.json"),
    "data": J("data/data_summary.json"), "graph": hist["covisitation_graph"],
    "xgb": {k: xs[k] for k in ("best_round", "rounds_trained", "rows", "positives", "val_best", "test", "seconds", "params", "shap_mean_abs", "cuda_device")},
    "xgb_curve": {"train_logloss": curve["train"].get("logloss", [])[::5], "val_logloss": curve["val"].get("logloss", [])[::5]} if isinstance(curve.get("train"), dict) else {},
    "stage_seconds": stage_s, "encoder": {k: v for k, v in J("models/encoder_meta.json").items() if k != "sku_ids"},
    "n_tests": n_tests,
}
def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o
(HERE / "deck_data.json").write_text(json.dumps(clean(data), default=float), encoding="utf-8")

# ---- screenshot crops (story assets)
SH = OUT / "screenshots"
def crop(src: Path, box, name):
    im = Image.open(src).convert("RGB"); im.crop(box).save(A / name)
crop(SH / "tab1_shopper_pdp_recovery.png", (340, 130, 1490, 1560), "s_tab1.png")
crop(SH / "tab2_hybrid_alpha_tuner.png", (340, 130, 1490, 1500), "s_tab2.png")
crop(SH / "tab3_cold_start_vlm_inspector.png", (340, 130, 1490, 1500), "s_tab3a.png")
im3 = Image.open(SH / "tab3_cold_start_vlm_inspector.png"); crop(SH / "tab3_cold_start_vlm_inspector.png", (340, 1480, 1490, min(im3.height, 2181)), "s_tab3b.png")
crop(SH / "tab4_offline_eval_diagnostics.png", (340, 130, 1490, 1100), "s_tab4.png")
crop(SH / "tab5_system_telemetry_api.png", (340, 130, 1490, 1500), "s_tab5.png")
crop(SH / "swagger_api_docs.png", (0, 0, 1500, 1100), "s_swagger.png")
crop(SH / "tab6_end_to_end_flows.png", (340, 130, 1490, 1150), "s_tab6a.png")
# per-flow crops: stage table + source (a), replacement cards + Qwen rationales (b)
for i in range(1, 6):
    e1 = Image.open(A / ("flow%d_ex1.png" % i)).convert("RGB")
    e1.crop((0, 0, 1150, 790)).save(A / ("f%d_e1a.png" % i))
    e1.crop((0, 810, 1150, 1560)).save(A / ("f%d_e1b.png" % i))
    e2 = Image.open(A / ("flow%d_ex2.png" % i)).convert("RGB")
    e2.crop((0, 0, 1150, 790)).save(A / ("f%d_e2a.png" % i))
    e2.crop((0, 810, 1150, 1560)).save(A / ("f%d_e2b.png" % i))
print("deck_data.json", (HERE / "deck_data.json").stat().st_size, "bytes; assets:", len(list(A.glob("*.png"))))
