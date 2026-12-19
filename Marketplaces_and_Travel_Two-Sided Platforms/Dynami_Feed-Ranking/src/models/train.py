"""End-to-end GPU training: two-tower -> FAISS index -> PLE ranker -> calibration -> evaluation plots."""
from __future__ import annotations

import copy
import json
import logging
import time
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_settings, out_dir
from src.data.feature_store import FeatureStore, compute_pair_raw
from src.data.generate_marketplace_data import exam_prob, generate, true_funnel
from src.models.calibration import PlattCalibrator
from src.models.ple_ranker import TASKS, PLERanker, multitask_loss
from src.models.two_tower import GeoFilter, VectorIndex, benchmark_latency, embed_listings, embed_users, train_two_tower
from src.utils.device import amp_ctx, get_device, gpu_mem_snapshot, make_scaler, maybe_compile, seed_all, setup_logging

log = logging.getLogger("train")
sns.set_theme(style="whitegrid", context="talk", palette="deep")
PLOT_DPI = 170


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def build_ranker_tensors(fs: FeatureStore, imps: pd.DataFrame) -> Dict[str, np.ndarray]:
    u, l = imps["user_id"].to_numpy(), imps["listing_id"].to_numpy()
    raw = compute_pair_raw(fs.U, fs.L, u, l, imps["hour"].to_numpy(), imps["lead_days"].to_numpy(), imps["weekend"].to_numpy())
    num, cat = fs.ranker_inputs(u, l, raw)
    gmv = imps["gmv"].to_numpy()
    return {"num": num, "cat": cat, "slot": imps["slot"].to_numpy().astype(np.int64),
            "click": imps["click"].to_numpy().astype(np.float32), "book": imps["book"].to_numpy().astype(np.float32),
            "cancel": imps["cancel"].to_numpy().astype(np.float32), "completed": imps["completed"].to_numpy().astype(np.float32),
            "repeat": imps["repeat"].to_numpy().astype(np.float32), "log_gmv": np.log(np.maximum(gmv, 1e-3)).astype(np.float32), "raw_u": u, "raw_l": l,
            "raw": raw}


def _batch(d: Dict[str, np.ndarray], idx: np.ndarray, device) -> Dict[str, torch.Tensor]:
    keys = ["num", "cat", "slot", "click", "book", "cancel", "completed", "repeat", "log_gmv"]
    return {k: torch.from_numpy(d[k][idx]).to(device) for k in keys}


def train_ple(fs: FeatureStore, data: Dict[str, np.ndarray], tr: np.ndarray, va: np.ndarray, cfg, device, use_pal: bool = True, tag: str = "PAL") -> Tuple[PLERanker, Dict[str, list]]:
    rc = cfg.ranker
    model = PLERanker(data["num"].shape[1], [3, 6, 6, 4, 6, 4, 3], rc.expert_dim, rc.n_shared, rc.n_task, rc.n_layers).to(device)
    fwd = maybe_compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=rc.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rc.epochs)
    scaler = make_scaler(device)
    w = dict(rc.task_weights)
    hist: Dict[str, list] = {"train": [], "val": [], **{f"val_{t}": [] for t in TASKS}}
    best, best_state, bad = 1e9, None, 0
    g = torch.Generator().manual_seed(cfg.seed)
    for ep in range(rc.epochs):
        model.train(); tl = 0.0
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        nb = 0
        for s in range(0, len(perm) - rc.batch_size + 1, rc.batch_size):
            b = _batch(data, perm[s:s + rc.batch_size], device)
            with amp_ctx(device):
                out = fwd(b["num"], b["cat"], b["slot"] if use_pal else None)
            out = {k: v.float() for k, v in out.items()}
            if not use_pal:  # naive baseline: position-blind CTR on observed clicks
                out["ctr_obs"], out["exam_logit"] = out["ctr"], torch.zeros_like(out["ctr"])
            L = multitask_loss(out, b, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); tl += L["total"].item(); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            b = _batch(data, va, device)
            out = {k: v.float() for k, v in model(b["num"], b["cat"], b["slot"] if use_pal else None).items()}
            if not use_pal:
                out["ctr_obs"], out["exam_logit"] = out["ctr"], torch.zeros_like(out["ctr"])
            V = multitask_loss(out, b, w)
        hist["train"].append(tl / max(1, nb)); hist["val"].append(V["total"].item())
        for t in TASKS: hist[f"val_{t}"].append(V[t].item())
        log.info("[%s] epoch %d train %.4f val %.4f", tag, ep + 1, hist["train"][-1], hist["val"][-1])
        if hist["val"][-1] < best - 1e-4:
            best, best_state, bad = hist["val"][-1], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 5:
                log.info("early stop at epoch %d", ep + 1); break
    model.load_state_dict(best_state)
    return model.eval(), hist


@torch.no_grad()
def predict_all(model: PLERanker, data: Dict[str, np.ndarray], idx: np.ndarray, device, with_slot: bool = False) -> Dict[str, np.ndarray]:
    b = _batch(data, idx, device)
    o = model(b["num"], b["cat"], b["slot"] if with_slot else None)
    r = {"ctr_rel": torch.sigmoid(o["ctr"]), "cvr": torch.sigmoid(o["cvr"]), "cancel": torch.sigmoid(o["cancel"]),
         "repeat": torch.sigmoid(o["repeat"]), "log_gmv": o["gmv"]}
    if with_slot:
        r["ctr_obs"] = torch.sigmoid(o["ctr_obs"]); r["exam"] = torch.sigmoid(o["exam_logit"])
    return {k: v.float().cpu().numpy() for k, v in r.items()}


def _safe_auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def evaluate(model, naive, fs, data, te, va, device, cfg) -> Tuple[dict, dict]:
    P, Pv = predict_all(model, data, te, device, with_slot=True), predict_all(model, data, va, device)
    Pn = predict_all(naive, data, te, device)
    y = {k: data[k][te] for k in ("click", "book", "cancel", "completed", "repeat", "log_gmv")}
    # calibrators fit on validation split, evaluated on test
    cal, m = {}, {}
    yv = {k: data[k][va] for k in ("click", "book", "cancel", "completed", "repeat")}
    masks_v = {"cvr": yv["click"] > 0, "cancel": yv["book"] > 0, "repeat": yv["completed"] > 0}
    masks_t = {"cvr": y["click"] > 0, "cancel": y["book"] > 0, "repeat": y["completed"] > 0}
    lab_v = {"cvr": yv["book"], "cancel": yv["cancel"], "repeat": yv["repeat"]}
    lab_t = {"cvr": y["book"], "cancel": y["cancel"], "repeat": y["repeat"]}
    curves = {}
    m["ctr"] = {"auc_observed": _safe_auc(y["click"], P["ctr_obs"]), "auc_relevance_only": _safe_auc(y["click"], P["ctr_rel"]),
                "logloss_observed": float(log_loss(y["click"], np.clip(P["ctr_obs"], 1e-6, 1 - 1e-6))), "ece_observed": ece(y["click"], P["ctr_obs"])}
    curves["ctr"] = (y["click"], P["ctr_obs"])
    for t in ("cvr", "cancel", "repeat"):
        mv, mt = masks_v[t], masks_t[t]
        iso = PlattCalibrator().fit(Pv[t][mv], lab_v[t][mv])
        cal[t] = iso
        raw_p, cal_p = P[t][mt], iso.predict(P[t][mt])
        m[t] = {"n_eval": int(mt.sum()), "auc": _safe_auc(lab_t[t][mt], raw_p), "logloss_raw": float(log_loss(lab_t[t][mt], np.clip(raw_p, 1e-6, 1 - 1e-6), labels=[0, 1])),
                "logloss_calibrated": float(log_loss(lab_t[t][mt], np.clip(cal_p, 1e-6, 1 - 1e-6), labels=[0, 1])), "ece_raw": ece(lab_t[t][mt], raw_p), "ece_calibrated": ece(lab_t[t][mt], cal_p)}
        curves[t] = (lab_t[t][mt], raw_p)
    mb = masks_t["cancel"]
    err = P["log_gmv"][mb] - y["log_gmv"][mb]
    m["gmv"] = {"n_eval": int(mb.sum()), "mae_log": float(np.abs(err).mean()), "rmse_log": float(np.sqrt((err ** 2).mean())),
                "r2_log": float(1 - (err ** 2).sum() / ((y["log_gmv"][mb] - y["log_gmv"][mb].mean()) ** 2).sum())}
    # ---- position-bias debiasing check against the data-generating truth ---------
    raw = data["raw"]; sub = {k: v[te] for k, v in raw.items()}
    T = true_funnel(sub, fs.L, data["raw_l"][te], fs.U["repeat_prop"].to_numpy()[data["raw_u"][te]])
    from scipy.stats import spearmanr
    deb = {"spearman_true_pclick_PAL": float(spearmanr(P["ctr_rel"], T["p_click"])[0]), "spearman_true_pclick_naive": float(spearmanr(Pn["ctr_rel"], T["p_click"])[0]),
           "auc_vs_observed_PAL_rel": m["ctr"]["auc_relevance_only"], "auc_vs_observed_naive": _safe_auc(y["click"], Pn["ctr_rel"])}
    slot = data["slot"][te]
    by_slot = pd.DataFrame({"slot": slot, "obs": y["click"], "naive": Pn["ctr_rel"], "pal_rel": P["ctr_rel"], "pal_obs": P["ctr_obs"], "exam": P["exam"],
                            "true_exam": exam_prob(slot, cfg.data.exam_alpha), "true_p": T["p_click"]}).groupby("slot").mean().reset_index()
    deb["slot_corr_naive_pred_vs_slot"] = float(np.corrcoef(by_slot["slot"], by_slot["naive"])[0, 1])
    deb["slot_corr_pal_pred_vs_slot"] = float(np.corrcoef(by_slot["slot"], by_slot["pal_rel"])[0, 1])
    m["debiasing"] = deb
    return m, {"curves": curves, "by_slot": by_slot, "cal": cal}


def make_plots(hist_tt, hist_ple, curves, by_slot, metrics) -> None:
    pd_ = out_dir("plots")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    ax[0].plot(np.arange(1, len(hist_tt["loss"]) + 1), hist_tt["loss"], marker="o"); ax[0].set(title="Two-Tower InfoNCE loss", xlabel="epoch", ylabel="loss")
    ax[1].plot(hist_ple["train"], label="train (total)", lw=2.5); ax[1].plot(hist_ple["val"], label="val (total)", lw=2.5)
    for t in TASKS: ax[1].plot(hist_ple[f"val_{t}"], ls="--", alpha=0.7, label=f"val {t}")
    ax[1].set(title="PLE multi-task training curves", xlabel="epoch", ylabel="loss"); ax[1].legend(ncol=2, fontsize=10)
    fig.tight_layout(); fig.savefig(pd_ / "training_loss.png", dpi=PLOT_DPI); plt.close(fig)
    names = {"ctr": "pCTR (observed)", "cvr": "pCVR | click", "cancel": "pCancel | booking", "repeat": "pRepeat | completed"}
    fig, axs = plt.subplots(1, 4, figsize=(24, 5.8))
    for a, (t, (y, p)) in zip(axs, curves.items()):
        if y.sum() > 0 and y.sum() < len(y):
            f, tp, _ = roc_curve(y, p); a.plot(f, tp, lw=2.5, label=f"AUC {roc_auc_score(y, p):.3f}")
        a.plot([0, 1], [0, 1], "k--", alpha=0.4); a.set(title=names[t], xlabel="FPR", ylabel="TPR"); a.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(pd_ / "roc_curves.png", dpi=PLOT_DPI); plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(24, 5.8))
    for a, (t, (y, p)) in zip(axs, curves.items()):
        bins = np.quantile(p, np.linspace(0, 1, 9)) if t != "ctr" else np.linspace(0, p.max(), 9)
        bins = np.unique(bins); idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
        xs = [p[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).any()]; ys = [y[idx == b].mean() for b in range(len(bins) - 1) if (idx == b).any()]
        mx = max(max(xs), max(ys)) * 1.1
        a.plot([0, mx], [0, mx], "k--", alpha=0.4); a.plot(xs, ys, marker="o", lw=2.5); a.set(title=f"Calibration: {names[t]}", xlabel="mean predicted", ylabel="observed rate")
    fig.tight_layout(); fig.savefig(pd_ / "calibration_curves.png", dpi=PLOT_DPI); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.6))
    ax[0].plot(by_slot["slot"], by_slot["obs"], "o-", label="observed CTR (position-biased)", lw=2.5)
    ax[0].plot(by_slot["slot"], by_slot["pal_obs"], "s--", label="PAL prediction (with exam tower)", lw=2)
    ax[0].set(title="Observed CTR by slot", xlabel="slot", ylabel="CTR"); ax[0].legend(fontsize=11)
    ax[1].plot(by_slot["slot"], by_slot["true_exam"], "k-", lw=3, label="true examination propensity")
    ax[1].plot(by_slot["slot"], by_slot["exam"], "o--", lw=2.5, label="learned exam tower")
    ax[1].set(title="Position examination tower", xlabel="slot", ylabel="P(examined)"); ax[1].legend(fontsize=11)
    ax[2].plot(by_slot["slot"], by_slot["true_p"] / by_slot["true_p"].mean(), "k-", lw=3, label="true P(click|exam)")
    ax[2].plot(by_slot["slot"], by_slot["pal_rel"] / by_slot["pal_rel"].mean(), "o--", lw=2.5, label="PAL relevance (inference)")
    ax[2].plot(by_slot["slot"], by_slot["naive"] / by_slot["naive"].mean(), "s:", lw=2.5, label="naive (position-blind)")
    ax[2].set(title="Debiased relevance by slot (normalised)", xlabel="slot", ylabel="relative level"); ax[2].legend(fontsize=11)
    fig.tight_layout(); fig.savefig(pd_ / "position_bias_debiasing.png", dpi=PLOT_DPI); plt.close(fig)


def main(force_data: bool = False) -> dict:
    setup_logging("train")
    cfg = load_settings(); seed_all(cfg.seed); device = get_device()
    log.info("device=%s cuda=%s", device, torch.cuda.is_available())
    tables = generate(force=force_data)
    fs = FeatureStore.load(); imps = tables["impressions"]
    tr_m, va_m, te_m = (imps["day"] < 48).to_numpy(), ((imps["day"] >= 48) & (imps["day"] < 54)).to_numpy(), (imps["day"] >= 54).to_numpy()
    tr, va, te = np.nonzero(tr_m)[0], np.nonzero(va_m)[0], np.nonzero(te_m)[0]
    metrics: dict = {"device": str(device), "gpu": gpu_mem_snapshot(), "splits": {"train": len(tr), "val": len(va), "test": len(te)}}
    mdir = out_dir("models")
    # ---- Stage 1 -----------------------------------------------------------------
    t0 = time.time()
    tt, hist_tt = train_two_tower(fs, imps, cfg, device, train_mask=tr_m)
    emb = embed_listings(tt, fs, device)
    index = VectorIndex().build(emb); index.save(mdir / "faiss.index")
    torch.save({"state": tt.state_dict(), "n_users": len(fs.U), "n_listings": len(fs.L), "n_user_num": 7, "n_list_num": 13, "dim": cfg.retrieval.emb_dim}, mdir / "two_tower.pt")
    # recall@200 on test clicks (hard geo/availability pre-filter) vs popularity baseline
    geo = GeoFilter(fs, device); test_clicks = imps[te_m & (imps["click"] == 1).to_numpy()].head(2000)
    uq = embed_users(tt, fs, device, test_clicks["user_id"].to_numpy(), test_clicks["hour"].to_numpy(), test_clicks["lead_days"].to_numpy(), test_clicks["weekend"].to_numpy())
    ks = (20, 50, cfg.retrieval.top_k); hits = {k: 0 for k in ks}; hits_pop = {k: 0 for k in ks}
    pop_rank = np.argsort(-fs.L["hist_impressions"].to_numpy())
    for i, (u_id, l_id) in enumerate(zip(test_clicks["user_id"], test_clicks["listing_id"])):
        mask, _ = geo.mask(int(fs.U["metro_idx"].iloc[u_id]), fs.U["h3"].iloc[u_id], cfg.retrieval.geo_k_ring, fs.supply0.inventory)
        if not mask[l_id]: continue
        _, ids = index.search(uq[i:i + 1], cfg.retrieval.top_k, mask)
        allowed = mask.cpu().numpy(); pr = pop_rank[allowed[pop_rank]]
        for k in ks:
            hits[k] += int(l_id in ids[0][:k]); hits_pop[k] += int(l_id in pr[:k])
    n = max(1, len(test_clicks))
    lat = benchmark_latency(index, uq, cfg.retrieval.top_k, geo.mask(0, fs.U["h3"].iloc[0], cfg.retrieval.geo_k_ring, fs.supply0.inventory)[0])
    metrics["retrieval"] = {**{f"recall_at_{k}": hits[k] / n for k in ks}, **{f"popularity_recall_at_{k}": hits_pop[k] / n for k in ks}, "n_queries": n, "latency": lat, "final_loss": hist_tt["loss"][-1], "train_s": time.time() - t0}
    log.info("retrieval %s", metrics["retrieval"])
    # ---- Stage 2 -----------------------------------------------------------------
    data = build_ranker_tensors(fs, imps)
    t0 = time.time()
    ple, hist_ple = train_ple(fs, data, tr, va, cfg, device, True, "PAL")
    naive, _ = train_ple(fs, data, tr, va, cfg, device, False, "naive")
    metrics["ranker_train_s"] = time.time() - t0
    torch.save({"state": ple.state_dict(), "n_num": data["num"].shape[1], "cat_card": [3, 6, 6, 4, 6, 4, 3], "cfg": json.loads(json.dumps(cfg.ranker))}, mdir / "ple.pt")
    torch.save({"state": naive.state_dict()}, mdir / "ple_naive.pt")
    m, extras = evaluate(ple, naive, fs, data, te, va, device, cfg)
    metrics.update(m); joblib.dump(extras["cal"], mdir / "calibrators.pkl")
    make_plots(hist_tt, hist_ple, extras["curves"], extras["by_slot"], metrics)
    (out_dir("reports") / "ple_history.json").write_text(json.dumps(hist_ple))
    (out_dir("reports") / "two_tower_history.json").write_text(json.dumps(hist_tt))
    metrics["gpu_after_training"] = gpu_mem_snapshot()
    (mdir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    try:
        from src.ranking.reports import generate_all
        rep = generate_all()
        from src.ranking.flows import generate_flows
        generate_flows()
        metrics["policy_comparison"] = rep["policy"]["policies"]; metrics["latency_pipeline"] = rep["latency"]
        (mdir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    except Exception:
        log.exception("report generation failed")
        raise
    log.info("metrics: %s", json.dumps({k: v for k, v in metrics.items() if k in ("retrieval", "ctr", "cvr", "cancel", "repeat", "gmv", "debiasing")}, default=float))
    return metrics


if __name__ == "__main__":
    import sys
    main(force_data="--force-data" in sys.argv)
