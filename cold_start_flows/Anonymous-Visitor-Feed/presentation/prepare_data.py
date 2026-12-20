"""Bundle every metric file the deck needs into deck_data.json (the deck contains no hand-typed numbers)."""
import json, io
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent; M = ROOT / "outputs" / "metrics"
J = lambda n: json.loads((M / n).read_text(encoding="utf-8"))
d = dict(data=J("data_summary.json") if (ROOT / "outputs/data/data_summary.json").exists() is False else json.loads((ROOT / "outputs/data/data_summary.json").read_text()),
         training=J("training_summary.json"), evaluation=J("evaluation.json"), ope=J("ope.json"), flows=J("flows.json"), mc=J("model_comparison.json"))
st = pd.read_csv(M / "model_comparison_stage_metrics.csv")
series = {}
for (flow, ex), g in st.groupby(["flow", "example"]):
    series["%s|%s" % (flow, ex)] = {p: gg.sort_values("stage").cat_match.tolist() for p, gg in g.groupby("policy")}
d["stage_series"] = series
cfg = {}
import yaml; d["config"] = yaml.safe_load((ROOT / "config.yaml").read_text())
(Path(__file__).parent / "deck_data.json").write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
print("ok", len(series), "journeys x policies;", "keys:", list(d))
