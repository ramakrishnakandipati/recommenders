"""Policy comparison, Pareto sweep, fairness / dual-convergence and latency reports (JSON + PNG into outputs/)."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import out_dir
from src.ranking.pipeline import POLICIES, FeedPipeline, RankRequest, gini

log = logging.getLogger("reports")
sns.set_theme(style="whitegrid", context="talk", palette="deep")

PRESETS: Dict[str, Dict[str, Any]] = {
    "pure_relevance": {"policy": "pure_relevance"},
    "margin_only": {"policy": "margin_only"},
    "balanced": {"policy": "balanced", "weights": {}},
    "balanced_no_fairness": {"policy": "balanced", "weights": {"fairness_strength": 0.0}},
    "fairness_max": {"policy": "balanced", "weights": {"fairness_strength": 1.0}},
    "liquidity_push": {"policy": "balanced", "weights": {"liquidity_boost": 1.0}},
    "gmv_focus": {"policy": "balanced", "weights": {"w_gmv": 0.8, "w_margin": 0.1}},
    "margin_focus": {"policy": "balanced", "weights": {"w_margin": 0.9, "w_gmv": 0.1}},
    "diverse": {"policy": "balanced", "weights": {"diversity_lambda": 0.9}},
    "relevance_heavy": {"policy": "balanced", "weights": {"w_ctr": 1.0, "w_margin": 0.1, "w_gmv": 0.1, "fairness_strength": 0.2, "liquidity_boost": 0.1}},
    "fair_and_liquid": {"policy": "balanced", "weights": {"fairness_strength": 0.9, "liquidity_boost": 0.9}},
    "cautious_cancel": {"policy": "balanced", "weights": {"lambda_eta": 0.8, "w_margin": 0.6}},
}
METRIC_KEYS = ["gmv", "net_margin", "ad_revenue", "cancel_rate", "fill_rate", "distressed_fill_rate", "exposure_gini", "cold_start_exposure_share", "catalog_coverage", "ctr", "bookings", "latency_ms_p50", "latency_ms_p95"]


def _clean(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (float(r[k]) if k in r else None) for k in METRIC_KEYS} | {"policy": r["policy"], "n_sessions": r["n_sessions"]}


def policy_comparison(pipe: FeedPipeline, n: int = 500) -> Dict[str, Any]:
    res, expo, hist = {}, {}, {}
    for pol in POLICIES:
        r = pipe.simulate(pol, n_sessions=n)
        expo[pol] = r.pop("_exposure"); hist[pol] = r.pop("dual_history", [])
        res[pol] = _clean(r)
    out = {"n_sessions": n, "policies": res}
    (out_dir("reports") / "policy_sim.json").write_text(json.dumps(out, indent=2))
    fairness_report(pipe, expo, hist)
    return out


def fairness_report(pipe: FeedPipeline, expo: Dict[str, np.ndarray], hist: Dict[str, list]) -> None:
    L = pipe.fs.L
    cold = L["is_cold"].to_numpy()
    top = L["hist_impressions"].rank(pct=True).to_numpy() > 0.8
    groups = {"top 20% sellers": top & ~cold, "mid sellers": ~top & ~cold, "cold-start": cold}
    share = {pol: {g: float(e[m].sum() / max(1e-9, e.sum())) for g, m in groups.items()} for pol, e in expo.items()}
    counts = {g: float(m.mean()) for g, m in groups.items()}
    top_sellers = np.argsort(-L["hist_impressions"].to_numpy())[:20]
    heat = {pol: (e[top_sellers] / max(1e-9, e.sum())).tolist() for pol, e in expo.items()}
    lorenz = {}
    for pol, e in expo.items():
        x = np.sort(e); c = np.concatenate([[0], np.cumsum(x) / max(1e-9, x.sum())]); lorenz[pol] = {"x": np.linspace(0, 1, len(c)).tolist(), "y": c.tolist()}
    data = {"group_share": share, "group_population_share": counts, "mu_history": hist.get("balanced", []), "top20_heat": heat, "top_seller_ids": top_sellers.tolist(), "lorenz": lorenz,
            "gini": {pol: gini(e) for pol, e in expo.items()}}
    (out_dir("reports") / "fairness.json").write_text(json.dumps(data, indent=2))
    fig, ax = plt.subplots(1, 3, figsize=(23, 6.5))
    names = list(groups); w = 0.25
    for i, pol in enumerate(POLICIES):
        ax[0].bar(np.arange(3) + i * w, [share[pol][g] for g in names], w, label=pol)
    ax[0].plot(np.arange(3) + w, [counts[g] for g in names], "k_", ms=40, mew=3, label="share of sellers")
    ax[0].set_xticks(np.arange(3) + w); ax[0].set_xticklabels(names, fontsize=12); ax[0].set(title="Impression share by seller group", ylabel="share of exposure"); ax[0].legend(fontsize=11)
    for pol, d in lorenz.items(): ax[1].plot(d["x"], d["y"], lw=2.5, label=f"{pol} (Gini {data['gini'][pol]:.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", alpha=0.4); ax[1].set(title="Exposure Lorenz curves", xlabel="cumulative share of sellers", ylabel="cumulative share of exposure"); ax[1].legend(fontsize=11)
    h = hist.get("balanced", [])
    if h:
        st = [d["step"] for d in h]
        ax[2].plot(st, [d["mu_cold"] for d in h], lw=2.5, label="mean mu (cold-start)"); ax[2].plot(st, [d["mu_established"] for d in h], lw=2.5, label="mean mu (established)")
        a2 = ax[2].twinx(); a2.plot(st, [d["mean_abs_gap"] for d in h], "k--", label="mean |target-share| / target"); a2.set_ylabel("relative exposure gap"); a2.grid(False)
        ax[2].set(title="Lagrangian dual (mu) convergence", xlabel="sessions served", ylabel="mean multiplier"); ax[2].legend(loc="upper left", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir("plots") / "seller_fairness.png", dpi=170); plt.close(fig)


def pareto_sweep(pipe: FeedPipeline, n: int = 200) -> Dict[str, Any]:
    rows = []
    for name, p in PRESETS.items():
        r = pipe.simulate(p["policy"], n_sessions=n, weights=p.get("weights"), record_history=False); r.pop("_exposure")
        rows.append({"preset": name, **_clean(r)}); log.info("preset %s gmv=%.0f gini=%.3f", name, rows[-1]["gmv"], rows[-1]["exposure_gini"])
    # Pareto front: maximise GMV, net margin, fill, minimise gini
    def dominated(a, b):  # b dominates a
        ge = b["gmv"] >= a["gmv"] and b["net_margin"] >= a["net_margin"] and b["fill_rate"] >= a["fill_rate"] and b["exposure_gini"] <= a["exposure_gini"]
        gt = b["gmv"] > a["gmv"] or b["net_margin"] > a["net_margin"] or b["fill_rate"] > a["fill_rate"] or b["exposure_gini"] < a["exposure_gini"]
        return ge and gt
    for a in rows: a["pareto_optimal"] = not any(dominated(a, b) for b in rows if b is not a)
    out = {"n_sessions": n, "presets": rows}
    (out_dir("reports") / "pareto.json").write_text(json.dumps(out, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(21, 8))
    for a, (xk, yk, xl, yl) in zip(ax, [("exposure_gini", "gmv", "Seller exposure Gini (lower = fairer)", "Total GMV ($)"), ("fill_rate", "net_margin", "Inventory fill rate", "Net margin ($)")]):
        for r in rows:
            c = "#1b9e77" if r["pareto_optimal"] else "#8d8d8d"
            a.scatter(r[xk], r[yk], s=260 if r["pareto_optimal"] else 120, c=c, edgecolor="k", zorder=3)
            a.annotate(r["preset"], (r[xk], r[yk]), textcoords="offset points", xytext=(7, 7), fontsize=10)
        a.set(xlabel=xl, ylabel=yl)
    ax[0].set_title("Pareto: GMV vs seller fairness (green = non-dominated)"); ax[1].set_title("Pareto: Net margin vs fill rate")
    fig.tight_layout(); fig.savefig(out_dir("plots") / "pareto_gmv_vs_gini.png", dpi=170); plt.close(fig)
    return out


def latency_report(pipe: FeedPipeline, n: int = 300) -> Dict[str, Any]:
    rng = np.random.default_rng(3)
    for _ in range(20): pipe.rank(RankRequest(user_id=int(rng.integers(0, len(pipe.fs.U)))))
    ms: Dict[str, List[float]] = {}
    for _ in range(n):
        r = pipe.rank(RankRequest(user_id=int(rng.integers(0, len(pipe.fs.U))), hour=float(rng.uniform(8, 23)), lead_days=float(rng.exponential(5))))
        for k, v in r["latency_ms"].items(): ms.setdefault(k, []).append(v)
    out = {"n": n, "backend": pipe.index.backend, **{k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "mean": float(np.mean(v))} for k, v in ms.items()}}
    (out_dir("reports") / "latency.json").write_text(json.dumps(out, indent=2))
    stages = [k for k in ms if k.startswith("stage") or k == "assemble"]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    left = 0.0
    for s, col in zip(stages, sns.color_palette("deep", len(stages))):
        v = out[s]["p50"]; ax.barh(["p50 request"], [v], left=left, color=col, label=f"{s} ({v:.1f} ms)"); left += v
    ax.set(title=f"Per-stage latency breakdown (p50 total {out['total']['p50']:.1f} ms, p95 {out['total']['p95']:.1f} ms; {pipe.index.backend})", xlabel="ms"); ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(); fig.savefig(out_dir("plots") / "latency_breakdown.png", dpi=170); plt.close(fig)
    return out


def generate_all(pipe: FeedPipeline | None = None, n_policy: int = 500, n_sweep: int = 200) -> Dict[str, Any]:
    pipe = pipe or FeedPipeline.load()
    res = {"policy": policy_comparison(pipe, n_policy), "pareto": pareto_sweep(pipe, n_sweep), "latency": latency_report(pipe)}
    log.info("reports done")
    return res


if __name__ == "__main__":
    from src.utils.device import setup_logging
    setup_logging("reports")
    generate_all()
