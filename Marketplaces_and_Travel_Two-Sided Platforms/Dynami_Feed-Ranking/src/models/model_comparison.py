"""Model-by-stage comparison matrix (outputs/reports/model_comparison.json).

Stage 1: random vs popularity vs two-tower (Recall@k, geo-filtered).
Stage 2: popularity vs logistic/ridge baseline vs position-blind PLE vs PAL-PLE (AUC / logloss / R2, per task).
Stage 2b: Qwen3-VL (live) vs heuristic mock for listing-quality tagging (Spearman vs the latent true quality).
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score

from src.config import load_settings, out_dir
from src.data.feature_store import FeatureStore
from src.data.generate_marketplace_data import true_funnel
from src.models.ple_ranker import PLERanker
from src.models.train import build_ranker_tensors, predict_all
from src.utils.device import get_device, seed_all, setup_logging
from src.utils.llm_client import LLMClient, mock_listing_analysis

log = logging.getLogger("model_comparison")


def _auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def _ll(y, p):
    return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))


def _design(d, idx):
    cards = [3, 6, 6, 4, 6, 4, 3]
    oh = [np.eye(c)[d["cat"][idx][:, i]] for i, c in enumerate(cards)]
    return np.concatenate([d["num"][idx]] + oh, 1)


def ranking_matrix(fs, data, tr, te, device, cfg):
    y = {k: data[k][te] for k in ("click", "book", "cancel", "completed", "repeat", "log_gmv")}
    tasks = {"ctr": (np.ones(len(te), bool), y["click"]), "cvr": (y["click"] > 0, y["book"]), "cancel": (y["book"] > 0, y["cancel"]), "repeat": (y["completed"] > 0, y["repeat"])}
    out = {}
    # popularity (non-personalised): listing history as the score for every task
    pop = np.log1p(fs.L["hist_impressions"].to_numpy()[data["raw_l"][te]])
    out["Popularity"] = {t: {"auc": _auc(lab[m], pop[m])} for t, (m, lab) in tasks.items()}
    out["Popularity"]["gmv"] = {"r2": float("nan")}
    # logistic / ridge on the same features (+ one-hot of categoricals)
    Xtr, Xte = _design(data, tr), _design(data, te)
    lr = {}
    for t, (lab_key, mask_fn) in {"ctr": ("click", lambda d, i: np.ones(len(i), bool)), "cvr": ("book", lambda d, i: d["click"][i] > 0), "cancel": ("cancel", lambda d, i: d["book"][i] > 0), "repeat": ("repeat", lambda d, i: d["completed"][i] > 0)}.items():
        m = mask_fn(data, tr)
        clf = LogisticRegression(max_iter=400, C=0.5).fit(Xtr[m], data[lab_key][tr][m])
        mt = tasks[t][0]
        p = clf.predict_proba(Xte[mt])[:, 1]
        lr[t] = {"auc": _auc(tasks[t][1][mt], p), "logloss": _ll(tasks[t][1][mt], p)}
        if t == "ctr": lr_ctr_full = clf.predict_proba(Xte)[:, 1]
    mb = data["book"][tr] > 0
    rg = Ridge(alpha=5.0).fit(Xtr[mb], data["log_gmv"][tr][mb])
    mte = y["book"] > 0
    err = rg.predict(Xte[mte]) - y["log_gmv"][mte]
    lr["gmv"] = {"r2": float(1 - (err ** 2).sum() / ((y["log_gmv"][mte] - y["log_gmv"][mte].mean()) ** 2).sum())}
    out["Logistic / Ridge"] = lr
    # PLE variants
    raw = {k: v[te] for k, v in data["raw"].items()}
    T = true_funnel(raw, fs.L, data["raw_l"][te], fs.U["repeat_prop"].to_numpy()[data["raw_u"][te]])
    for name, ck, pal in (("PLE (position-blind)", "ple_naive.pt", False), ("PLE + PAL (ours)", "ple.pt", True)):
        ck_ = torch.load(out_dir("models") / ck, map_location=device, weights_only=False)
        rk = torch.load(out_dir("models") / "ple.pt", map_location=device, weights_only=False)
        m = PLERanker(rk["n_num"], rk["cat_card"], rk["cfg"]["expert_dim"], rk["cfg"]["n_shared"], rk["cfg"]["n_task"], rk["cfg"]["n_layers"]).to(device)
        m.load_state_dict(ck_["state"]); m.eval()
        P = predict_all(m, data, te, device)
        res = {}
        for t, key in (("ctr", "ctr_rel"), ("cvr", "cvr"), ("cancel", "cancel"), ("repeat", "repeat")):
            msk, lab = tasks[t]
            res[t] = {"auc": _auc(lab[msk], P[key][msk]), "logloss": _ll(lab[msk], P[key][msk])}
        res["ctr"]["spearman_true_pclick"] = float(spearmanr(P["ctr_rel"], T["p_click"])[0])
        err = P["log_gmv"][mte] - y["log_gmv"][mte]
        res["gmv"] = {"r2": float(1 - (err ** 2).sum() / ((y["log_gmv"][mte] - y["log_gmv"][mte].mean()) ** 2).sum())}
        out[name] = res
    out["Logistic / Ridge"]["ctr"]["spearman_true_pclick"] = float(spearmanr(lr_ctr_full, T["p_click"])[0])
    out["Popularity"]["ctr"]["spearman_true_pclick"] = float(spearmanr(pop, T["p_click"])[0])
    return out


def retrieval_matrix(fs, imps, te_m, device, cfg):
    from src.models.two_tower import GeoFilter
    gf, rng = GeoFilter(fs, device), np.random.default_rng(0)
    clicks = imps[te_m & (imps["click"] == 1).to_numpy()].head(2000)
    ks = (20, 50, cfg.retrieval.top_k)
    rec = {k: [] for k in ks}
    covered = 0
    for u, l in zip(clicks["user_id"], clicks["listing_id"]):
        mask, _ = gf.mask(int(fs.U["metro_idx"].iat[u]), fs.U["h3"].iat[u], cfg.retrieval.geo_k_ring, fs.supply0.inventory)
        if not mask[l]:  # clicked listing is outside the hard geo filter -> unreachable for every retriever (counts as a miss)
            for k in ks: rec[k].append(0.0)
            continue
        covered += 1
        n = int(mask.sum())
        for k in ks: rec[k].append(min(k, n) / n)  # expected recall of a uniformly random ranking
    m = json.loads((out_dir("models") / "metrics.json").read_text())["retrieval"]
    return {"Random (geo-filtered)": {f"recall_at_{k}": float(np.mean(v)) for k, v in rec.items()},
            "Popularity": {f"recall_at_{k}": m[f"popularity_recall_at_{k}"] for k in ks}, "Two-Tower (ours)": {f"recall_at_{k}": m[f"recall_at_{k}"] for k in ks},
            "n_queries": len(rec[ks[0]]), "geo_filter_click_coverage": covered / len(rec[ks[0]])}


def vlm_matrix(fs, n: int = 24, seed: int = 11):
    """Listing-quality tagging: heuristic mock vs live Qwen3-VL, scored against the latent true quality."""
    rng = np.random.default_rng(seed)
    L = fs.L
    ids = rng.choice(len(L), n, replace=False)
    truth = L["quality"].to_numpy()[ids]
    client = LLMClient()
    live = client.is_live()
    mock = [mock_listing_analysis(L.iloc[i].to_dict(), L["image_path"].iat[i])["quality_score"] for i in ids]
    out = {"n": n, "live_available": live, "Heuristic mock": {"spearman": float(spearmanr(mock, truth)[0]), "latency_s": 0.0, "valid_json_rate": 1.0},
           "Image-quality proxy feature (img_quality)": {"spearman": float(spearmanr(L["img_quality"].to_numpy()[ids], truth)[0])}}
    if live:
        qs, lat, ok = [], [], 0
        for i in ids:
            t = time.perf_counter()
            r = client.analyze_listing(L.iloc[i].to_dict(), L["image_path"].iat[i])
            lat.append(time.perf_counter() - t)
            if r.get("mode") == "live" and "quality_score" in r:
                ok += 1; qs.append(float(r["quality_score"]))
            else:
                qs.append(np.nan)
            log.info("vlm %d/%d %s", len(qs), n, r.get("mode"))
        v = np.array(qs); good = ~np.isnan(v)
        out["Qwen3-VL (live)"] = {"spearman": float(spearmanr(v[good], truth[good])[0]) if good.sum() > 3 else None, "latency_s": float(np.mean(lat)), "valid_json_rate": ok / n, "model": client.model}
    return out


def main(with_vlm: bool = True) -> dict:
    setup_logging("model_comparison")
    cfg = load_settings(); seed_all(cfg.seed); device = get_device()
    fs = FeatureStore.load()
    import pandas as pd
    imps = pd.read_parquet(out_dir("data") / "impressions.parquet")
    tr, te = np.nonzero((imps["day"] < 48).to_numpy())[0], np.nonzero((imps["day"] >= 54).to_numpy())[0]
    data = build_ranker_tensors(fs, imps)
    res = {"stage1_retrieval": retrieval_matrix(fs, imps, (imps["day"] >= 54).to_numpy(), device, cfg), "stage2_ranking": ranking_matrix(fs, data, tr, te, device, cfg)}
    (out_dir("reports") / "model_comparison.json").write_text(json.dumps(res, indent=2, default=float))
    if with_vlm:
        res["stage2b_vlm"] = vlm_matrix(fs)
        (out_dir("reports") / "model_comparison.json").write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    import sys
    main(with_vlm="--no-vlm" not in sys.argv)
