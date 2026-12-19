"""One-command pipeline: data -> PMI/Swing -> visual compat (GPU) + FAISS -> SASRec (GPU) -> XGBoost ranker (GPU) -> eval."""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np

from src.data.dataset import category_pair_stats, load_corpus
from src.data.generate_synthetic import generate
from src.models.co_visitation import CoVisitationGraph
from src.models.ranker import AttachRanker, build_ranker_dataset
from src.models.retrieval import HybridRetriever
from src.models.sasrec import load_sasrec, train_sasrec
from src.models.visual_compat import VisualCompat, cross_category_pairs, extract_features, make_faiss_index, save_faiss
from src.engine.evaluation import MODELS, evaluate
from src.engine.rules_engine import RulesEngine
from src.data.dataset import build_stock
from src.utils.device import get_device, get_logger, gpu_info, seed_everything
from src.utils.paths import DATA_DIR, FAISS_DIR, LOG_DIR, METRIC_DIR, MODEL_DIR, PLOT_DIR, ensure_dirs, load_config

log = get_logger("pipeline")


def _plots(hist: dict[str, Any], rk: dict[str, Any], ranker: AttachRanker, metrics: dict[str, Any]) -> None:
    """Save loss curves, feature importance, calibration and benchmark plots to outputs/plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist["sasrec"]["loss"]); ax[0].set(title="SASRec sampled-softmax loss", xlabel="epoch")
    ax[1].plot(hist["sasrec"]["val_hr10"], color="tab:green"); ax[1].set(title="SASRec val HitRate@10", xlabel="epoch")
    ax[2].plot(hist["visual"]["loss"], color="tab:purple"); ax[2].set(title="Visual compat InfoNCE", xlabel="epoch")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "training_curves.png", dpi=120); plt.close(fig)
    fi = ranker.feature_importance()
    items = sorted(fi.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([k for k, _ in items], [v for _, v in items], color="tab:blue"); ax.set_title("XGBoost feature importance")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "feature_importance.png", dpi=120); plt.close(fig)
    raw, y = np.array(rk["val_raw"]), np.array(rk["val_y"])
    bins = np.quantile(raw, np.linspace(0, 1, 11))
    b = np.clip(np.digitize(raw, np.unique(bins)[1:-1]), 0, None)
    xs = [raw[b == k].mean() for k in np.unique(b)]; ys = [y[b == k].mean() for k in np.unique(b)]
    cal = ranker.iso.predict(raw)
    xc = [cal[b == k].mean() for k in np.unique(b)]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, max(ys + xs)], [0, max(ys + xs)], "k--", lw=1); ax.plot(xs, ys, "o-", label="raw XGB")
    ax.plot(xc, ys, "s-", label="isotonic-calibrated"); ax.set(xlabel="predicted P(attach)", ylabel="observed attach rate", title="Calibration"); ax.legend()
    fig.tight_layout(); fig.savefig(PLOT_DIR / "calibration.png", dpi=120); plt.close(fig)
    ms = metrics["models"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.38
    for j, (k, c) in enumerate((("HitRate@10", "tab:blue"), ("NDCG@10", "tab:orange"))):
        ax[0].bar(np.arange(len(MODELS)) + (j - 0.5) * w, [ms[m][k] for m in MODELS], w, label=k, color=c)
    ax[0].set_xticks(range(len(MODELS))); ax[0].set_xticklabels([m.replace(" + ", "+\n") for m in MODELS], fontsize=6, rotation=20); ax[0].legend(); ax[0].set_title("Ranking quality")
    ax[1].bar(range(len(MODELS)), [ms[m]["Simulated_AOV_Lift_%"] for m in MODELS], color="tab:green")
    ax[1].set_xticks(range(len(MODELS))); ax[1].set_xticklabels([m.replace(" + ", "+\n") for m in MODELS], fontsize=6, rotation=20); ax[1].set_title("Simulated AOV lift %")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "benchmark.png", dpi=120); plt.close(fig)


def run_flow_stage() -> None:
    """Stage 7: four end-to-end flows (2 examples each) with per-stage metrics -> outputs/metrics/flow_results.json."""
    from src.engine.pipeline import CartCrossSellPipeline
    from src.flows import flow_plot, run_flows
    log.info("=== 7/7 end-to-end flows ===")
    res = run_flows(CartCrossSellPipeline())
    flow_plot(res, PLOT_DIR / "flow_metrics.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-data", action="store_true", help="reuse existing parquet/images")
    ap.add_argument("--reuse-models", action="store_true", help="reuse trained graph/visual/SASRec; retrain ranker + evaluate only")
    ap.add_argument("--flows-only", action="store_true", help="only (re)run the end-to-end flows on the trained artifacts")
    ap.add_argument("--quick", action="store_true", help="fewer epochs / carts (smoke run)")
    ap.add_argument("--max-test-carts", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.flows_only:
        run_flow_stage()
        return
    if args.quick:
        cfg["sasrec"]["epochs"], cfg["visual"]["epochs"] = 5, 5
        args.max_test_carts = args.max_test_carts or 800
    ensure_dirs()
    seed_everything(cfg["seed"])
    device = get_device()
    timings: dict[str, float] = {}

    def stage(name: str) -> float:
        log.info("=== %s ===", name)
        return time.time()

    t = stage("1/6 synthetic data + product images")
    if not (args.skip_data and (DATA_DIR / "sessions.parquet").exists()):
        generate(cfg)
    corpus = load_corpus(cfg)
    cat = corpus.cat
    timings["data"] = time.time() - t
    log.info("splits: %s", {k: len(v) for k, v in corpus.splits.items()})

    a_idx = corpus.splits["retrieval"]
    a_baskets = [corpus.baskets[i] for i in a_idx]
    if args.reuse_models:
        log.info("reusing trained retrieval models from %s", MODEL_DIR)
        graph = CoVisitationGraph.load(MODEL_DIR / "co_visitation.npz", cfg["co_visitation"])
        z = np.load(MODEL_DIR / "category_prior.npz"); prior, lift = z["prior"], z["lift"]
        visual = VisualCompat.load(MODEL_DIR / "visual_compat.pt", device); backbone = visual.backbone
        sasrec = load_sasrec(MODEL_DIR / "sasrec.pt", device)
        try:  # keep the training timings of the run that produced these models
            timings.update({k: v for k, v in json.loads((LOG_DIR / "pipeline_summary.json").read_text())["timings_s"].items()
                            if k in ("graph", "visual", "sasrec")})
        except (OSError, ValueError, KeyError):
            pass
    else:
        t = stage("2/6 PMI + Swing co-visitation graph")
        graph = CoVisitationGraph(cat.n, cfg["co_visitation"]).fit(a_baskets, corpus.days[a_idx])
        graph.save(MODEL_DIR / "co_visitation.npz")
        prior, lift = category_pair_stats(a_baskets, cat.l3, len(cat.l3_names))
        np.savez_compressed(MODEL_DIR / "category_prior.npz", prior=prior, lift=lift)
        timings["graph"] = time.time() - t

        t = stage("3/6 visual compatibility (ResNet50 features, InfoNCE head, FAISS)")
        feats, backbone = extract_features(list(cat.df["image_path"]), device)
        pairs = cross_category_pairs(a_baskets, cat.l3)
        log.info("backbone=%s | %d cross-category training pairs", backbone, len(pairs))
        visual = VisualCompat.train(feats, backbone, pairs, cfg, device, MODEL_DIR / "visual_history.json")
        visual.save(MODEL_DIR / "visual_compat.pt")
        save_faiss(make_faiss_index(visual.emb_b), FAISS_DIR / "visual_compat.index")
        timings["visual"] = time.time() - t

        t = stage("4/6 SASRec (AMP)")
        sasrec = train_sasrec(corpus.split_baskets("retrieval_fit"), corpus.split_baskets("retrieval_val"), cat.n, cfg,
                              device, MODEL_DIR / "sasrec.pt", MODEL_DIR / "sasrec_history.json")
        timings["sasrec"] = time.time() - t

    retriever = HybridRetriever(cat, graph, sasrec, visual, cfg, device)
    save_faiss(retriever.sas_index, FAISS_DIR / "sasrec_items.index")
    t = stage("5/6 XGBoost attach-rate ranker (CUDA)")
    X, y, g = build_ranker_dataset(corpus, retriever, "ranker", prior, label_mode=cfg["ranker"]["label_mode"])
    log.info("ranker data: %d rows, %.2f%% positive, %d features", len(y), 100 * y.mean(), X.shape[1])
    ranker = AttachRanker(cfg)
    rk = ranker.fit(X, y, g)
    ranker.save(MODEL_DIR / "ranker")
    log.info("ranker device=%s val AUC=%.4f logloss raw %.4f -> calibrated %.4f", rk["device"], rk["val_auc"],
             rk["val_logloss_raw"], rk["val_logloss_calibrated"])
    timings["ranker"] = time.time() - t

    t = stage("6/6 offline evaluation + plots")
    stock, locs = build_stock(corpus, cfg)
    rules = RulesEngine(cat, stock, locs)
    metrics = evaluate(corpus, retriever, ranker, prior, lift, rules, cfg, args.max_test_carts)
    timings["eval"] = time.time() - t
    hist = {"sasrec": json.loads((MODEL_DIR / "sasrec_history.json").read_text()),
            "visual": json.loads((MODEL_DIR / "visual_history.json").read_text())}
    _plots(hist, rk, ranker, metrics)
    payload = {"metrics": metrics, "ranker": {k: v for k, v in rk.items() if k not in ("val_raw", "val_y")},
               "feature_importance": ranker.feature_importance(), "timings_s": timings, "gpu": gpu_info(),
               "visual_backbone": backbone, "sasrec_best_val_hr10": hist["sasrec"]["best_val_hr10"][0]}
    (METRIC_DIR / "eval_metrics.json").write_text(json.dumps(payload, indent=2))
    (LOG_DIR / "pipeline_summary.json").write_text(json.dumps({"timings_s": timings, "gpu": gpu_info()}, indent=2))
    log.info("candidate recall@150 = %.3f over %d test carts", metrics["candidate_recall@150"], metrics["n_test_carts"])
    print(f"\n{'model':44s} HR@5   HR@10  NDCG@10 CatHR@10 Compl  AOV%")
    for m in MODELS:
        r = metrics["models"][m]
        print(f"{m:44s} {r['HitRate@5']:.3f}  {r['HitRate@10']:.3f}  {r['NDCG@10']:.3f}   {r['CategoryHitRate@10']:.3f}    {r['Complementarity_Score']:.3f}  {r['Simulated_AOV_Lift_%']:.2f}")
    log.info("timings: %s", {k: round(v, 1) for k, v in timings.items()})
    run_flow_stage()


if __name__ == "__main__":
    main()
