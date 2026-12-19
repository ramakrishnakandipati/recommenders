"""All static plots: outputs/plots/ and outputs/feature_visualizations/."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import settings
from src.utils.logger import get_logger

log = get_logger("viz")

STYLE_COLORS = {"Minimalist": "#7f8c8d", "Streetwear": "#e4572e", "Outdoor/Techwear": "#2e7d32",
                "Classic Formal": "#1f4e9c", "Athleisure": "#a23bb5"}
POLICY_COLORS = {"exploit_popularity": "#8c8c8c", "content_exploit": "#1f77b4", "content_ucb": "#d62728"}
POLICY_LABELS = {"exploit_popularity": "Pure exploitation (popularity)", "content_exploit": "Two-Tower, no exploration",
                 "content_ucb": "Two-Tower + UCB bandit"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def _save(fig: plt.Figure, path) -> str:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)
    return str(path)


def _project_2d(x: np.ndarray, method: str) -> (np.ndarray, str):
    """PCA / UMAP (falls back to t-SNE when umap is unusable in this environment)."""
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(2, random_state=settings.SEED).fit_transform(x), "PCA"
    try:
        import umap
        return umap.UMAP(n_neighbors=20, min_dist=0.2, random_state=settings.SEED).fit_transform(x), "UMAP"
    except Exception as e:  # numba/numpy incompatibilities etc.
        log.warning("UMAP unavailable (%s); using t-SNE", type(e).__name__)
        from sklearn.manifold import TSNE
        return TSNE(2, perplexity=30, random_state=settings.SEED, init="pca").fit_transform(x), "t-SNE"


def plot_embedding_projection(raw: np.ndarray, fused: np.ndarray, catalog: pd.DataFrame) -> str:
    """Warm clusters (dots) vs zero-click cold SKUs (stars), coloured by style label."""
    cold = catalog["is_cold_start"].to_numpy()
    style = catalog["eval_style_label"].to_numpy()
    p_raw, n1 = _project_2d(raw, "pca")
    p_fused, n2 = _project_2d(fused, "umap")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, pts, title in ((axes[0], p_raw, f"{n1} of raw CLIP+BGE embeddings"),
                           (axes[1], p_fused, f"{n2} of fused Two-Tower item vectors")):
        for s, c in STYLE_COLORS.items():
            m = (style == s) & ~cold
            ax.scatter(pts[m, 0], pts[m, 1], s=10, c=c, alpha=0.45, label=f"{s} (warm)")
        for s, c in STYLE_COLORS.items():
            m = (style == s) & cold
            ax.scatter(pts[m, 0], pts[m, 1], s=70, c=c, marker="*", edgecolors="black", linewidths=0.6,
                       label=f"{s} (cold, 0 clicks)")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Warm SKU clusters vs zero-click cold-start SKUs (colour = style label)", y=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = settings.FEATURE_VIZ_DIR / "multimodal_embedding_pca_umap.png"
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    log.info("Saved %s", path)
    return str(path)


def _centroid_sim(x: np.ndarray, cats: np.ndarray, n_cat: int) -> np.ndarray:
    c = np.stack([x[cats == i].mean(0) for i in range(n_cat)])
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    return c @ c.T


def plot_modality_alignment(visual: np.ndarray, text: np.ndarray, fused: np.ndarray, cat_idx: np.ndarray,
                            cka: Dict[str, float]) -> str:
    """Category-centroid cosine similarity per space + pairwise CKA between spaces."""
    import seaborn as sns
    cats = settings.CATEGORIES
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    for ax, (name, x) in zip(axes[:3], (("Visual (CLIP)", visual), ("Text (BGE)", text), ("Fused Two-Tower", fused))):
        sns.heatmap(_centroid_sim(x, cat_idx, len(cats)), ax=ax, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1,
                    xticklabels=cats, yticklabels=cats, cbar=False, annot_kws={"size": 7})
        ax.set_title(f"{name}: category-centroid cosine"); ax.tick_params(axis="x", rotation=45)
    names = ["Visual", "Text", "Fused"]
    m = np.array([[1, cka["visual_text"], cka["visual_fused"]],
                  [cka["visual_text"], 1, cka["text_fused"]],
                  [cka["visual_fused"], cka["text_fused"], 1]])
    sns.heatmap(m, ax=axes[3], annot=True, fmt=".2f", cmap="magma", vmin=0, vmax=1, xticklabels=names,
                yticklabels=names, cbar=False)
    axes[3].set_title("Linear CKA between spaces")
    path = settings.FEATURE_VIZ_DIR / "modality_alignment_heatmap.png"
    return _save(fig, path)


def plot_cka(cka: Dict[str, float]) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = list(cka.keys())
    bars = ax.barh(keys, [cka[k] for k in keys], color="#1f77b4")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Linear CKA"); ax.set_title("Representation alignment (CKA)")
    return _save(fig, settings.FEATURE_VIZ_DIR / "cka_alignment.png")


def plot_feature_distributions(catalog: pd.DataFrame) -> str:
    warm, cold = catalog[~catalog.is_cold_start], catalog[catalog.is_cold_start]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes[0, 0].hist([np.log10(warm.price), np.log10(cold.price)], bins=25, density=True, label=["warm", "cold"],
                    color=["#1f77b4", "#d62728"], alpha=0.8)
    axes[0, 0].set_title("log10(price): warm vs cold"); axes[0, 0].legend()
    tiers = pd.qcut(catalog.price, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    ct = pd.crosstab(tiers, catalog.is_cold_start.map({False: "warm", True: "cold"}))
    ct.plot.bar(ax=axes[0, 1], color=["#d62728", "#1f77b4"], rot=0); axes[0, 1].set_title("Price tier counts")
    axes[0, 2].hist([warm.margin_pct, cold.margin_pct], bins=20, density=True, color=["#1f77b4", "#d62728"], alpha=0.8)
    axes[0, 2].set_title("Margin %")
    axes[1, 0].hist([warm.inventory, cold.inventory], bins=20, density=True, color=["#1f77b4", "#d62728"], alpha=0.8)
    axes[1, 0].set_title("Inventory depth")
    cats = catalog.groupby(["category", "is_cold_start"]).size().unstack(fill_value=0)
    cats.columns = ["warm", "cold"]
    cats.plot.bar(ax=axes[1, 1], color=["#1f77b4", "#d62728"], rot=30); axes[1, 1].set_title("SKUs per category")
    stat = pd.DataFrame({"mean views": [warm.views.mean(), cold.views.mean()],
                         "mean clicks": [warm.clicks.mean(), cold.clicks.mean()],
                         "mean purchases": [warm.purchases.mean(), cold.purchases.mean()]}, index=["warm", "cold"])
    stat.T.plot.bar(ax=axes[1, 2], color=["#1f77b4", "#d62728"], rot=0)
    axes[1, 2].set_title("Interaction history: cold SKUs have exactly zero")
    fig.suptitle("Catalog feature distributions - cold vs warm diagnostics")
    return _save(fig, settings.FEATURE_VIZ_DIR / "catalog_feature_distributions.png")


def plot_training_curves(history: List[Dict[str, Any]], ranker_hist: List[Dict[str, Any]]) -> str:
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes[0, 0].plot(h.epoch, h.train_loss, "o-"); axes[0, 0].set_title("Two-Tower InfoNCE loss")
    axes[0, 1].plot(h.epoch, h.lr, "o-", color="#2ca02c"); axes[0, 1].set_title("Learning rate (warmup + cosine)")
    axes[0, 2].plot(h.epoch, h.temperature, "o-", color="#9467bd"); axes[0, 2].set_title("Learned temperature")
    axes[1, 0].plot(h.epoch, h["val_recall@10"], "o-", label="Recall@10")
    axes[1, 0].plot(h.epoch, h["val_recall@20"], "s-", label="Recall@20")
    axes[1, 0].plot(h.epoch, h["val_ndcg@10"], "^-", label="NDCG@10")
    axes[1, 0].set_title("Held-out cold-start metrics (validation users)"); axes[1, 0].legend()
    r = pd.DataFrame(ranker_hist)
    axes[1, 1].plot(r.epoch, r.train_loss, "o-", color="#d62728"); axes[1, 1].set_title("MMoE ESMM loss")
    axes[1, 2].plot(r.epoch, r.val_auc_ctr, "o-", label="pCTR AUC")
    axes[1, 2].plot(r.epoch, r.val_auc_cvr, "s-", label="pCVR AUC"); axes[1, 2].legend()
    axes[1, 2].set_title("MMoE validation AUC (time split)")
    for ax in axes.ravel():
        ax.set_xlabel("epoch")
    return _save(fig, settings.PLOTS_DIR / "training_curves.png")


def plot_recall_at_k(curves: Dict[str, Dict[str, List[float]]], ks: Sequence[int]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Two-Tower (content)": "#d62728", "Category popularity": "#1f77b4", "Random": "#8c8c8c"}
    for name, c in curves.items():
        axes[0].plot(ks, c["recall"], label=name, color=colors.get(name), lw=2)
        axes[1].plot(ks, c["ndcg"], label=name, color=colors.get(name), lw=2)
    axes[0].set_title("Cold-start Recall@K (300 zero-click SKUs, held-out users)")
    axes[1].set_title("Cold-start NDCG@K")
    for ax, yl in zip(axes, ("Recall@K", "NDCG@K")):
        ax.set_xlabel("K"); ax.set_ylabel(yl); ax.legend()
    return _save(fig, settings.PLOTS_DIR / "cold_start_recall_at_k.png")


def plot_ablation(abl: Dict[str, Dict[str, float]]) -> str:
    names = list(abl.keys())
    metrics = ["recall@10", "recall@20", "ndcg@10"]
    x = np.arange(len(names)); w = 0.26
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - 1) * w, [abl[n][m] for n in names], w, label=m)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x); ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=15)
    ax.set_title("Modality ablation (held-out cold SKUs, test users)"); ax.legend(); ax.set_ylim(0, 1.05)
    return _save(fig, settings.PLOTS_DIR / "modality_ablation_comparison.png")


def plot_bandit(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    panels = [("discovery_rate", "Discovery rate (cold SKUs with >= 1 click)"),
              ("graduation_rate", "Graduation rate (>= 25 clicks)"),
              ("median_ttfs_days", "Median time-to-first-sale (days, SKUs sold so far)"),
              ("sold_rate", "Cold SKUs with >= 1 sale"),
              ("cold_impression_share", "Share of impressions on cold SKUs"),
              ("margin_revenue", "Cumulative margin revenue")]
    for ax, (col, title) in zip(axes.ravel(), panels):
        for p, g in df.groupby("policy"):
            ax.plot(g.day, g[col], "o-", ms=3, lw=2, color=POLICY_COLORS[p], label=POLICY_LABELS[p])
        ax.set_title(title); ax.set_xlabel("day of catalog drop")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("14-day simulated catalog drop: exploitation vs Two-Tower + UCB bandit")
    return _save(fig, settings.PLOTS_DIR / "bandit_discovery_and_ttfs.png")
