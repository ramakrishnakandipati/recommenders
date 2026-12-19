"""Train every stage, evaluate on a held-out split, export models / metrics.json / charts.

Run:  python -m src.models.train_all
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from config.settings import ARMS, MARGIN_FLOOR, get_settings, resolve_device
from src.data.catalog import Catalog
from src.data.feature_store import FeatureStore, query_from_frame
from src.models import charts
from src.models.candidate_gen import CandidateGenerator
from src.models.contextual_bandit import NBABandit, simulate_regret
from src.models.ope_evaluator import (evaluate_policies, fit_reward_model, predict_q_all, qini_curve, qini_scores)
from src.models.synergy_dcn import SynergyScorer, bundle_features
from src.models.uplift_cate import UpliftModel

warnings.filterwarnings("ignore")


def _np(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _down(a: np.ndarray, n: int = 101) -> list:
    idx = np.linspace(0, len(a) - 1, n).astype(int)
    return [float(a[i]) for i in idx]


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def gpu_info() -> dict:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"cuda": True, "name": p.name, "total_gb": round(p.total_memory / 2**30, 1), "torch": torch.__version__,
                "cuda_version": torch.version.cuda}
    return {"cuda": False, "torch": torch.__version__}


def main(skip_benchmark: bool = False) -> dict:
    s = get_settings()
    dev = resolve_device()
    t_all = time.time()
    log(f"device={dev} {gpu_info()}")
    D = s.data_dir
    acc = pd.read_parquet(D / "accounts.parquet")
    logs = pd.read_parquet(D / "bandit_logs.parquet")
    sess = pd.read_parquet(D / "bundle_sessions.parquet")
    metrics: Dict[str, object] = {"device": dev, "gpu": gpu_info(),
                                  "data": {"accounts": len(acc), "bandit_logs": len(logs), "bundle_sessions": len(sess)}}

    # ---------------------------------------------------------------- features
    store = FeatureStore().fit(acc)
    lm = logs.merge(acc, on="account_id", how="left")
    Xraw = store.context_frame(lm).to_numpy(np.float32)
    rng = np.random.default_rng(s.seed)
    tr = rng.random(len(logs)) < 0.7
    store.fit_scaler(Xraw[tr])
    Xs = store.context(lm)
    store.save(s.model_dir / "feature_store.json")
    log(f"context dim={store.dim}; train={tr.sum()} holdout={(~tr).sum()}")

    # ---------------------------------------------------------------- stage 1 + 2
    cat = Catalog(dev)
    sm = sess.merge(acc, on="account_id", how="left")
    S_ctx = store.context(sm)
    S_q = query_from_frame(sm).astype(np.float32)
    t0 = time.time()
    cg = CandidateGenerator(cat, store, dev)
    m1 = cg.train(sess, acc, S_ctx, S_q)
    cg.save(s.model_dir)
    m1["train_seconds"] = time.time() - t0
    metrics["stage1_xgb"] = m1
    log(f"stage1 XGB-GPU AUCs: { {k: round(v, 3) for k, v in m1.items() if k.startswith('auc')} } ({m1['train_seconds']:.1f}s)")

    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    h = T(sess.hotel_id.map(cat.id2idx["hotel"]).values, torch.long)
    f = T(sess.flight_id.map(cat.id2idx["flight"]).values, torch.long)
    a = T(sess.activity_id.map(cat.id2idx["activity"]).values, torch.long)
    feats = []
    ctx_t, q_t = T(S_ctx), T(S_q)
    for i in range(0, len(sess), 20000):
        sl = slice(i, i + 20000)
        feats.append(bundle_features(cat, ctx_t[sl], q_t[sl], h[sl], f[sl], a[sl], T(sess.month.values[sl]),
                                     T(sess.duration.values[sl]), T(sess.party.values[sl]),
                                     T(sm.remaining_budget_usd.values[sl]), T(sess.discount_pct.values[sl])))
    Xb = torch.cat(feats)
    t0 = time.time()
    scorer = SynergyScorer(Xb.shape[1], dev)
    m2 = scorer.fit(Xb, T(sess.booked.values), T(sess.realized_margin_pct.values), epochs=14)
    m2["train_seconds"] = time.time() - t0
    m2["in_dim"] = int(Xb.shape[1])
    scorer.save(s.model_dir / "dcn.pt")
    metrics["stage2_dcn"] = m2
    log(f"stage2 DCNv2 val AUC={m2['val_auc']:.3f} margin MAE={m2['val_margin_mae']:.4f} amp={m2['amp']} ({m2['train_seconds']:.1f}s)")

    # ---------------------------------------------------------------- stage 3a uplift
    t0 = time.time()
    trt = (logs.arm.values > 0).astype(int)
    up = UpliftModel(store.columns, dev)
    fit_info = up.fit(Xraw[tr], trt[tr], logs.ndr_lift.values[tr], logs.feature_adopted.values[tr].astype(float))
    up.save(s.model_dir / "uplift.joblib")
    ho = ~tr
    pred = up.predict(Xraw[ho])
    L = logs[ho].reset_index(drop=True)
    e = np.clip(1 - L.prop_0.values, 0.02, 0.98)
    Tt = (L.arm.values > 0).astype(int)
    rho_n = float(spearmanr(pred["tau_ndr"], L.oracle_cate_ndr)[0])
    rho_a = float(spearmanr(pred["tau_adopt"], L.oracle_cate_adopt)[0])
    q_ndr = qini_scores(pred["tau_ndr"], Tt, L.ndr_lift.values, e, L.oracle_cate_ndr.values)
    q_ad = qini_scores(pred["tau_adopt"], Tt, L.feature_adopted.values.astype(float), e, L.oracle_cate_adopt.values)
    cn = {"model": qini_curve(pred["tau_ndr"], Tt, L.ndr_lift.values, e), "oracle": qini_curve(L.oracle_cate_ndr.values, Tt, L.ndr_lift.values, e)}
    ca = {"model": qini_curve(pred["tau_adopt"], Tt, L.feature_adopted.values.astype(float), e),
          "oracle": qini_curve(L.oracle_cate_adopt.values, Tt, L.feature_adopted.values.astype(float), e)}
    charts.qini(s.chart_dir / "qini_ndr_uplift.png", "Qini uplift curve: 90-day NDR lift", cn, q_ndr)
    charts.qini(s.chart_dir / "qini_adoption_uplift.png", "Qini uplift curve: new-feature adoption", ca, q_ad)
    val = pred["value"]
    true_val = s.w_ndr * L.oracle_cate_ndr.values + s.w_adopt * L.oracle_cate_adopt.values
    seg_vals = {sz: val[(L.merge(acc, on="account_id").company_size == sz).values] for sz in ["SMB", "Mid-Market", "Enterprise"]}
    charts.cate_by_segment(s.chart_dir / "cate_by_segment.png", seg_vals)
    seg_stats = {}
    for sz, v in seg_vals.items():
        hist, edges = np.histogram(v, bins=30, range=(np.quantile(val, .01), np.quantile(val, .99)))
        seg_stats[sz] = {"n": int(len(v)), "mean": float(v.mean()), "share_sure_thing": float((v <= 0).mean()),
                         "hist": hist.tolist(), "edges": edges.tolist()}
    ths = np.linspace(np.quantile(val, 0.02), np.quantile(val, 0.98), 25)
    pos = true_val > 0
    rows = []
    for th in ths:
        sup = val <= th
        rows.append({"threshold": float(th), "suppressed_share_pct": float(sup.mean() * 100),
                     "positive_uplift_captured_pct": float(true_val[(~sup) & pos].sum() / max(true_val[pos].sum(), 1e-9) * 100),
                     "harmful_avoided_pct": float((sup & ~pos).sum() / max((~pos).sum(), 1) * 100)})
    charts.threshold_curve(s.chart_dir / "persuadables_vs_sure_things.png", rows)
    segs = up.segment(val)
    seg_summary = {k: {"share": float((segs == k).mean()), "mean_pred_value": float(val[segs == k].mean()) if (segs == k).any() else 0.0,
                       "mean_true_value": float(true_val[segs == k].mean()) if (segs == k).any() else 0.0}
                   for k in ["Persuadable", "Lukewarm", "Sure Thing"]}
    metrics["uplift"] = {
        **fit_info, "train_seconds": time.time() - t0, "spearman_ndr_vs_oracle": rho_n, "spearman_adopt_vs_oracle": rho_a,
        "qini_ndr": q_ndr, "qini_adopt": q_ad,
        "curves_ndr": {"x": _down(cn["model"]["x"]), "model": _down(cn["model"]["gain"]), "oracle": _down(cn["oracle"]["gain"]),
                       "random": [float(x * cn["model"]["gain"][-1]) for x in _down(cn["model"]["x"])]},
        "curves_adopt": {"x": _down(ca["model"]["x"]), "model": _down(ca["model"]["gain"]), "oracle": _down(ca["oracle"]["gain"]),
                         "random": [float(x * ca["model"]["gain"][-1]) for x in _down(ca["model"]["x"])]},
        "segments": seg_stats, "thresholds": rows, "persuadable_summary": seg_summary,
        "sure_thing_precision": float((true_val[val <= 0] <= 0).mean()) if (val <= 0).any() else None,
    }
    log(f"stage3a uplift [{up.backend}] spearman ndr={rho_n:.3f} adopt={rho_a:.3f} qini/oracle ndr={q_ndr.get('qini_vs_oracle', 0):.2f} ({metrics['uplift']['train_seconds']:.1f}s)")

    # ---------------------------------------------------------------- stage 3b bandit
    t0 = time.time()
    bandit = NBABandit(store.dim, len(ARMS), dev)
    binfo = bandit.fit_offline(Xs[tr], logs.arm.values[tr], logs.reward.values[tr])
    bandit.save(s.model_dir / "bandit.pt")
    Xh = Xs[ho]
    mu_h = L[[f"oracle_mu_{k}" for k in range(4)]].values
    acc_h = L.merge(acc, on="account_id", how="left")
    out = {}
    for pol in ("linucb", "neural_ts"):
        m, sd = bandit.score(Xh, pol)
        out[pol] = {"greedy_oracle_agreement": float((m.argmax(1) == mu_h.argmax(1)).mean()),
                    "rmse_vs_oracle_mu": float(np.sqrt(((m - mu_h) ** 2).mean())),
                    "mean_true_value_greedy": float(mu_h[np.arange(len(m)), m.argmax(1)].mean())}
    reg = {}
    sparse_cut = np.quantile(acc_h.telemetry_sparsity_score.values, [0.25, 0.75])
    sparse_mask = acc_h.telemetry_sparsity_score.values >= sparse_cut[1]
    dense_mask = acc_h.telemetry_sparsity_score.values <= sparse_cut[0]
    cum = {}
    for kind in ("random", "epsilon_greedy", "linucb", "neural_ts"):
        r = simulate_regret(bandit, Xh, mu_h, kind, T=12000, batch=20, noise_sd=bandit.neu.sigma, seed=1)
        cum[kind] = np.cumsum(r["regret"])
        idx = r["idx"]
        tail = slice(-3000, None)
        reg[kind] = {"final_cum_regret": float(cum[kind][-1]), "curve": _down(cum[kind], 121),
                     "tail_regret_sparse": float(r["regret"][tail][sparse_mask[idx][tail]].mean()),
                     "tail_regret_dense": float(r["regret"][tail][dense_mask[idx][tail]].mean())}
    charts.regret(s.chart_dir / "bandit_cumulative_regret.png", cum)
    # TS probabilities by segment
    sel = np.random.default_rng(3).choice(len(Xh), min(4000, len(Xh)), replace=False)
    pr = bandit.probs_ts(Xh[sel])
    sizes = acc_h.company_size.values[sel]
    groups = {sz: pr[sizes == sz].mean(0) for sz in ["SMB", "Mid-Market", "Enterprise"]}
    charts.arm_probabilities(s.chart_dir / "arm_selection_probabilities.png", groups)
    # UCB widths sparse vs dense (LinUCB posterior on raw context)
    m, sd = bandit.score(Xh, "linucb")
    ucb_stats = {"Sparse telemetry": {"mean": m[sparse_mask].mean(0), "std": sd[sparse_mask].mean(0)},
                 "Dense telemetry": {"mean": m[dense_mask].mean(0), "std": sd[dense_mask].mean(0)}}
    charts.ucb_sparse_dense(s.chart_dir / "ucb_sparse_vs_dense.png", ucb_stats, bandit.alpha)
    metrics["bandit"] = {**binfo, "train_seconds": time.time() - t0, "alpha": bandit.alpha, "ts_scale": bandit.ts_scale,
                         "policies": out, "regret": reg, "arm_probs_by_segment": {k: v.tolist() for k, v in groups.items()},
                         "ucb_sparse_vs_dense": {k: {"mean": v["mean"].tolist(), "std": v["std"].tolist(),
                                                     "alpha": bandit.alpha} for k, v in ucb_stats.items()},
                         "sparse_cut": float(sparse_cut[1]), "dense_cut": float(sparse_cut[0])}
    log(f"stage3b bandit regret@12k random={reg['random']['final_cum_regret']:.0f} linucb={reg['linucb']['final_cum_regret']:.0f} "
        f"neural_ts={reg['neural_ts']['final_cum_regret']:.0f} ({metrics['bandit']['train_seconds']:.1f}s)")

    # ---------------------------------------------------------------- OPE
    t0 = time.time()
    rm = fit_reward_model(Xs[tr], logs.arm.values[tr], logs.reward.values[tr], 4, dev)
    q_all = predict_q_all(rm, Xh)
    onehot = lambda arms: np.eye(4)[arms]
    pols = {"Logging policy": L[[f"prop_{k}" for k in range(4)]].values, "Uniform random": np.full((len(L), 4), 0.25),
            "Always control": onehot(np.zeros(len(L), int)), "Always all-inclusive": onehot(np.ones(len(L), int)),
            "Always budget-saver": onehot(np.full(len(L), 2)), "Always adoption-nudge": onehot(np.full(len(L), 3)),
            "LinUCB (greedy)": bandit.greedy_probs(Xh, "linucb"), "Neural-TS": bandit.probs_ts(Xh, 64),
            "Oracle best arm": onehot(L.oracle_best_arm.values)}
    ope = evaluate_policies(L, pols, q_all, n_boot=300)
    charts.ope_estimators(s.chart_dir / "ope_policy_values.png", ope.to_dict("records"))
    per_arm = {}
    for k in range(4):
        r = logs.reward.values[logs.arm.values == k]
        hist, edges = np.histogram(logs.reward.values, bins=24, range=tuple(np.quantile(logs.reward.values, [.01, .99])))
        h2, _ = np.histogram(r, bins=edges)
        per_arm[ARMS[k]] = {"n": int(len(r)), "mean": float(r.mean()), "std": float(r.std()),
                            "quantiles": {q: float(np.quantile(r, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                            "hist": h2.tolist(), "edges": edges.tolist(),
                            "conversion_rate": float(logs.converted.values[logs.arm.values == k].mean()),
                            "adoption_rate": float(logs.feature_adopted.values[logs.arm.values == k].mean())}
    margins = {ARMS[k]: logs.margin_pct_realized.values[(logs.arm.values == k) & (logs.converted.values > 0)] for k in range(4)}
    charts.margin_audit(s.chart_dir / "margin_floor_audit.png", margins, MARGIN_FLOOR)
    metrics["ope"] = {"table": ope.to_dict("records"), "per_arm_reward": per_arm, "n_holdout": int(len(L)),
                      "reward_weights": {"w_margin": s.w_margin, "w_adopt": s.w_adopt, "w_ndr": s.w_ndr},
                      "train_seconds": time.time() - t0}
    metrics["margin_audit"] = {"floor": MARGIN_FLOOR,
                               "logged": {k: {"n": int(len(v)), "min": float(v.min()), "mean": float(v.mean()),
                                              "violations": int((v < MARGIN_FLOOR - 1e-9).sum())} for k, v in margins.items()}}
    best = ope.set_index("policy")
    log("OPE (DR | true): " + ", ".join(f"{p}={best.loc[p, 'dr']:.2f}|{best.loc[p, 'true_value']:.2f}" for p in
                                           ["Logging policy", "LinUCB (greedy)", "Neural-TS", "Oracle best arm"]))

    metrics["train_total_seconds"] = time.time() - t_all
    metrics["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (s.out_dir / "metrics.json").write_text(json.dumps(metrics, default=_np, indent=1))

    if not skip_benchmark:
        from src.models.benchmark import run_benchmark
        run_benchmark()
    log(f"done in {time.time() - t_all:.1f}s -> {s.out_dir / 'metrics.json'}")
    return metrics


if __name__ == "__main__":
    main(skip_benchmark="--skip-benchmark" in sys.argv)
