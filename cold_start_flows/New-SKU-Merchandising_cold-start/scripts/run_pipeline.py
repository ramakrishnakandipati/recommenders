"""End-to-end pipeline: data -> VLM enrichment -> GPU encoding -> training -> indices -> eval -> plots.

Usage: python scripts/run_pipeline.py [--force-data] [--skip-train] [--epochs 20] [--ablation-epochs 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-data", action="store_true", help="regenerate synthetic data and images")
    ap.add_argument("--skip-train", action="store_true", help="reuse saved checkpoints in outputs/models")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ablation-epochs", type=int, default=8)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--sim-days", type=int, default=14)
    ap.add_argument("--sessions-per-day", type=int, default=2000)
    args = ap.parse_args()

    from config import settings
    settings.seed_everything()
    from src.data.synthetic_catalog import generate_catalog
    from src.features.multimodal_encoder import MultimodalEncoder, load_features
    from src.features.vlm_enricher import VLMEnricher
    from src.models import trainer as T
    from src.models.evaluation import linear_cka, per_style_recall, score_matrix_metrics
    from src.retrieval.dual_faiss_index import DualFaissIndex
    from src.retrieval.reranker import RerankConfig
    from src.retrieval.simulator import build_sim_assets, run_experiment
    from src.utils import visualizer as V
    from src.utils.logger import get_logger

    log = get_logger("pipeline")
    t_all = time.time()
    dev = settings.get_device()
    log.info("Device: %s%s", dev, f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else "")
    if dev != "cuda":
        log.warning("CUDA unavailable - running on CPU fallback")

    # 1) data
    data = generate_catalog(force=args.force_data)
    cat = data.catalog
    log.info("Catalog: %d warm / %d cold SKUs, %d users, %d interactions", (~cat.is_cold_start).sum(),
             cat.is_cold_start.sum(), len(data.users), len(data.interactions))

    # 2) VLM enrichment (all SKUs, so warm and cold text share one distribution) + 3) GPU encoding
    need_features = args.force_data or not settings.F_FEATURES.exists()
    if need_features:
        enricher = VLMEnricher()
        log.info("VLM endpoint %s reachable: %s", enricher.base_url, enricher.available(force=True))
        items = [dict(r, image_path=str(settings.DATA_DIR / r["image_path"])) for r in cat.to_dict("records")]
        enrichment = enricher.enrich_many(items, workers=4)
        (settings.DATA_DIR / "enrichment.json").write_text(json.dumps({str(k): v for k, v in enrichment.items()}),
                                                          encoding="utf-8")
        enc = MultimodalEncoder()
        enc.encode_catalog(cat, enrichment)
        del enc
        torch.cuda.empty_cache()
    else:
        log.info("Reusing %s", settings.F_FEATURES)
    V.plot_feature_distributions(cat)

    # 4) training
    ctx = T.load_context()
    if args.skip_train and settings.F_TWO_TOWER.exists() and settings.F_RANKER.exists():
        tower = T.load_two_tower(None)
        ck = torch.load(settings.F_TWO_TOWER, map_location=dev, weights_only=False)
        tower_hist, best_epoch = [], ck["best_epoch"]
        val_m, test_m = T.eval_cold(tower, ctx, ctx.val_users), T.eval_cold(tower, ctx, ctx.test_users)
        ranker_model = T.load_ranker()
        rk = {"model": ranker_model, "history": [], "val_auc_ctr": ck.get("val_auc_ctr"), "val_auc_cvr": None}
        rk_ck = torch.load(settings.F_RANKER, map_location=dev, weights_only=False)
        rk["val_auc_ctr"], rk["val_auc_cvr"] = rk_ck["val_auc_ctr"], rk_ck["val_auc_cvr"]
    else:
        res = T.train_two_tower(ctx, epochs=args.epochs, num_workers=args.num_workers)
        tower, tower_hist, best_epoch, val_m, test_m = res.model, res.history, res.best_epoch, res.val_metrics, res.test_metrics
        rk = T.train_ranker(ctx, tower)
    ablation = {}
    if not args.no_ablation and not args.skip_train:
        ablation = T.run_ablation(ctx, epochs=args.ablation_epochs, num_workers=args.num_workers)
    elif args.skip_train and settings.F_OFFLINE_METRICS.exists():     # keep ablation from the training run
        prev = json.loads(settings.F_OFFLINE_METRICS.read_text(encoding="utf-8")).get("modality_ablation", {})
        ablation = {k: v for k, v in prev.items() if k != "full"}
    ablation["full"] = test_m

    # 5) embeddings, dual indices (persisted)
    E, U = T.embed_all(tower, ctx)
    index = DualFaissIndex()
    index.build(E[:ctx.n_warm], cat.sku_id.to_numpy()[:ctx.n_warm], E[ctx.n_warm:], cat.sku_id.to_numpy()[ctx.n_warm:])
    index.save()
    stale = settings.DATA_DIR / "ingested_skus.json"      # live-ingested SKUs belong to the previous index
    if stale.exists():
        stale.unlink()
        log.info("Removed stale %s (indices were rebuilt)", stale.name)
    for img in settings.IMAGES_DIR.glob("sku_*.png"):         # images of SKUs ingested live in earlier sessions
        if int(img.stem.split("_")[1]) >= len(cat):
            img.unlink()
    reloaded = DualFaissIndex.load()
    assert reloaded.sizes() == index.sizes(), "index round-trip failed"
    log.info("Indices persisted: %s (backend %s)", index.sizes(), index.backend)

    # 6) offline evaluation on held-out users x 300 cold SKUs
    test_u = torch.from_numpy(ctx.test_users).to(dev)
    scores = U[test_u] @ E[ctx.cold_idx].T
    aff = ctx.cold_aff[test_u]
    baselines = T.compute_baselines(ctx, ctx.test_users)
    ks = list(range(1, 51))
    full_curve = score_matrix_metrics(scores, aff, ks)
    from src.models.evaluation import random_baseline
    # baseline curves (same definition, K=1..50)
    g = torch.Generator().manual_seed(settings.SEED)
    rand_curve = score_matrix_metrics(torch.rand(aff.shape, generator=g), aff, ks)
    cidx = ctx.item_cat.cpu().numpy()
    clicks = ctx.inter[ctx.inter.click == 1]
    share = np.zeros((len(ctx.users), len(settings.CATEGORIES)))
    np.add.at(share, (clicks.user_id.to_numpy(), cidx[clicks.sku_id.to_numpy()]), 1)
    share /= np.maximum(share.sum(1, keepdims=True), 1)
    cat_pop = np.bincount(cidx[clicks.sku_id.to_numpy()], minlength=len(settings.CATEGORIES)) / np.maximum(
        np.bincount(cidx[:ctx.n_warm], minlength=len(settings.CATEGORIES)), 1)
    cp = share[ctx.test_users][:, cidx[ctx.n_warm:]] * cat_pop[cidx[ctx.n_warm:]][None, :]
    cp = cp + 1e-9 * np.random.default_rng(settings.SEED).random(cp.shape)
    pop_curve = score_matrix_metrics(torch.from_numpy(cp), aff, ks)
    curves = {n: {"recall": [c[f"recall@{k}"] for k in ks], "ndcg": [c[f"ndcg@{k}"] for k in ks]}
              for n, c in (("Two-Tower (content)", full_curve), ("Category popularity", pop_curve), ("Random", rand_curve))}

    # CKA alignment
    f = load_features()
    vis, txt, fused = f["visual"].numpy(), f["text"].numpy(), E.cpu().numpy()
    gt = data.ground_truth
    lat = np.vstack([cat[~cat.is_cold_start][[f"latent_{k}" for k in range(len(settings.STYLES))]].to_numpy(),
                     gt[[f"latent_{k}" for k in range(len(settings.STYLES))]].to_numpy()])
    cka = {"visual_text": linear_cka(vis, txt), "visual_fused": linear_cka(vis, fused),
           "text_fused": linear_cka(txt, fused), "fused_vs_latent_style(all)": linear_cka(fused, lat),
           "fused_vs_latent_style(cold)": linear_cka(fused[ctx.n_warm:], lat[ctx.n_warm:])}
    cka_main = cka["fused_vs_latent_style(cold)"]

    # per-style recall of the full model
    u_style = ctx.users.dominant_style.to_numpy()[ctx.test_users]
    per_style = per_style_recall(scores, aff, u_style, settings.STYLES)

    rows = []
    for name, m in list(ablation.items()) + [("baseline_category_popularity", baselines["category_popularity"]),
                                              ("baseline_random", baselines["random"])]:
        rows.append({"method": name, "segment_type": "overall", "segment": "all_test_users",
                     "recall@10": m["recall@10"], "recall@20": m["recall@20"], "ndcg@10": m["ndcg@10"]})
    for s, r in per_style.items():
        rows.append({"method": "full", "segment_type": "user_style", "segment": s, "recall@10": r,
                     "recall@20": np.nan, "ndcg@10": np.nan})
    pd.DataFrame(rows).to_csv(settings.F_RECALL_BREAKDOWN, index=False)

    # 7) online simulation: 14-day drop
    assets = build_sim_assets(ctx, tower, rk["model"], index)
    sim_df = run_experiment(assets, days=args.sim_days, sessions_per_day=args.sessions_per_day, cfg=RerankConfig())
    sim_df.to_csv(settings.F_BANDIT_METRICS, index=False)
    last = sim_df[sim_df.day == args.sim_days].set_index("policy")

    # 8) metrics json + plots
    lift = {k: test_m[k] / max(baselines["random"][k], 1e-9) for k in ("recall@10", "recall@20", "ndcg@10")}
    offline = {
        "protocol": ("Relevant = top-10 cold SKUs by hidden latent affinity per user; candidates = all 300 zero-click SKUs; "
                     "model selected on validation users, reported on disjoint test users."),
        "n_test_users": int(len(ctx.test_users)), "n_cold_skus": int(ctx.cold_idx.numel()),
        "two_tower": {"best_epoch": best_epoch, "validation": val_m, "test": test_m},
        "baselines": baselines, "lift_over_random": lift,
        "lift_over_category_popularity": {k: test_m[k] / max(baselines["category_popularity"][k], 1e-9)
                                          for k in ("recall@10", "recall@20", "ndcg@10")},
        "cka": cka, "cka_alignment_score": cka_main, "modality_ablation": ablation, "per_user_style_recall@10": per_style,
        "ranker": {"val_auc_ctr": rk["val_auc_ctr"], "val_auc_cvr": rk["val_auc_cvr"]},
        "index_sizes": index.sizes(), "index_backend": index.backend,
        "online_simulation_day%d" % args.sim_days: last.drop(columns=["day"]).to_dict("index"),
    }
    settings.F_OFFLINE_METRICS.write_text(json.dumps(offline, indent=2, default=float), encoding="utf-8")
    T.write_model_config({"two_tower": tower.config, "ranker": rk["model"].config, "best_epoch": best_epoch,
                          "epochs": args.epochs, "metrics": {"val": val_m, "test": test_m}, "index_backend": index.backend})

    if tower_hist:
        V.plot_training_curves(tower_hist, rk["history"])
    V.plot_recall_at_k(curves, ks)
    V.plot_ablation({k: v for k, v in ablation.items()})
    V.plot_bandit(sim_df)
    V.plot_embedding_projection(np.hstack([vis, txt]), fused, cat)
    V.plot_modality_alignment(vis, txt, fused, f["category_idx"].numpy(), cka)
    V.plot_cka(cka)

    log.info("=== RESULTS (test users, 300 cold SKUs) ===")
    log.info("Two-Tower   R@10 %.3f R@20 %.3f NDCG@10 %.3f", *(test_m[k] for k in ("recall@10", "recall@20", "ndcg@10")))
    for n in ("category_popularity", "random"):
        log.info("%-20s R@10 %.3f R@20 %.3f NDCG@10 %.3f", n, *(baselines[n][k] for k in ("recall@10", "recall@20", "ndcg@10")))
    for p, r in last.iterrows():
        log.info("day %d %-19s discovery %.3f graduation %.3f sold %.3f ttfs %s share_cold %.3f revenue %.0f",
                 args.sim_days, p, r.discovery_rate, r.graduation_rate, r.sold_rate, r.median_ttfs_days,
                 r.cold_impression_share, r.margin_revenue)
    log.info("Pipeline finished in %.1f min", (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
