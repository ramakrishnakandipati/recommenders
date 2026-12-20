"""Five 300-DPI feature diagnostics written to outputs/feature_visualizations/ (run before ranker training)."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config.settings import NODES, settings
from src.models.hybrid_retriever import HybridRetriever, alpha_of
from src.models.runtime import load_retriever
from src.utils import plot_style as ps
from src.utils.logging_utils import get_logger

log = get_logger("pipeline")
import matplotlib.pyplot as plt  # noqa: E402

VERT_COLOR = {"grocery": ps.BLUE, "apparel": ps.ORANGE, "electronics": ps.AQUA, "home": ps.VIOLET}


def _out(name: str):
    return settings.p("viz", name)


def stockout_heatmap(cat: pd.DataFrame, inv: pd.DataFrame) -> None:
    m = inv.merge(cat[["sku_id", "leaf"]], on="sku_id")
    so = m.assign(oos=(m["qty"] == 0)).pivot_table(index="leaf", columns="node", values="oos", aggfunc="mean")[NODES] * 100
    depth = m[m["qty"] > 0].pivot_table(index="leaf", columns="node", values="qty", aggfunc="mean")[NODES]
    order = so.mean(1).sort_values(ascending=False).index
    so, depth = so.loc[order], depth.loc[order]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, df, title, fmt in ((axs[0], so, "Stockout rate by fulfillment node (% of SKUs at qty 0)", "%.0f%%"),
                               (axs[1], depth, "Inventory depth (mean units where in stock)", "%.0f")):
        im = ax.imshow(df.values, cmap=ps.SEQ, aspect="auto")
        ax.set_xticks(range(len(NODES))); ax.set_xticklabels(NODES, rotation=25, ha="right")
        ax.set_yticks(range(len(df))); ax.set_yticklabels(df.index)
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.values[i, j]
                dark = v > (df.values.max() + df.values.min()) / 2
                ax.text(j, i, fmt % v, ha="center", va="center", color="white" if dark else ps.INK, fontsize=9)
        ax.set_title(title, fontsize=11); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ps.save_fig(fig, _out("category_stockout_heatmap.png"))


def embedding_projection(cat: pd.DataFrame, emb: np.ndarray) -> str:
    method = "UMAP"
    try:
        import umap  # type: ignore
        xy = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.15, metric="cosine", random_state=settings.seed).fit_transform(emb)
    except BaseException as e:  # umap can fail to import on numpy 2 stacks -> t-SNE fallback
        log.warning("UMAP unavailable (%s) -> t-SNE", str(e)[:80])
        from sklearn.manifold import TSNE
        method = "t-SNE"
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=settings.seed).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    for v, c in VERT_COLOR.items():
        m = (cat["vertical"] == v).values
        ax.scatter(xy[m, 0], xy[m, 1], s=11, color=c, alpha=0.75, linewidths=0, label=v)
    for leaf in cat["leaf"].unique():
        m = (cat["leaf"] == leaf).values
        cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
        ax.text(cx, cy, leaf.replace("_", " "), ha="center", va="center", fontsize=8.5, color=ps.INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ps.AXIS, alpha=0.9))
    ax.set_title("%s of joint CLIP image+text embeddings (1,500 SKUs, ViT-B-32 fp16)" % method)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(title="vertical", loc="best", markerscale=2)
    ps.save_fig(fig, _out("embedding_umap_clusters.png"))
    return method


def alpha_curve(rt: HybridRetriever) -> None:
    N = rt.graph.N
    n = np.logspace(0, 3.2, 200)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axs[0]
    for tau, c in zip((5, 15, 30, 60), (ps.BLUE, ps.ORANGE, ps.AQUA, ps.VIOLET)):
        ax.plot(n, [alpha_of(v, tau) for v in n], color=c, lw=3 if tau == 15 else 1.8, label="tau = %d%s" % (tau, " (default)" if tau == 15 else ""))
    ax.scatter([0.8], [0], color=ps.INK, zorder=5, s=30)
    ax.annotate("cold-start: N=0 -> alpha=0\n(100% multimodal content)", (0.8, 0), (1.5, 0.12), color=ps.INK2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=ps.AXIS))
    ax.set_xscale("log"); ax.set_xlabel("historical OOS switches N_i (log scale)"); ax.set_ylabel("alpha = N / (N + tau)")
    ax.set_title("Behavioural-confidence weight alpha(N_i)"); ps.style_ax(ax, "both"); ax.legend(loc="lower right")
    ax = axs[1]
    a = np.array([alpha_of(v, settings.tau) for v in N])
    bins = np.linspace(0, 1, 21)
    cold = (N == 0)
    ax.hist(a[~cold], bins=bins, color=ps.BLUE, label="warm SKUs (N_i > 0)")
    ax.bar([0.0], [cold.sum()], width=0.04, color=ps.ORANGE, align="edge", label="cold-start (N_i = 0): %d SKUs" % cold.sum())
    ax.set_xlabel("alpha routing weight (tau = %g)" % settings.tau); ax.set_ylabel("SKUs")
    ax.set_title("Where the catalogue routes: content-first -> behaviour-first"); ps.style_ax(ax); ax.legend(loc="upper center")
    ax.text(0.99, 0.62, "median alpha (warm) %.2f\nalpha < 0.5 for %.0f%% of SKUs" % (np.median(a[~cold]), 100 * (a < 0.5).mean()),
            transform=ax.transAxes, ha="right", color=ps.INK2, fontsize=9)
    ps.save_fig(fig, _out("alpha_decay_routing_curve.png"))


def covis_network(rt: HybridRetriever) -> None:
    import networkx as nx
    g, st = rt.graph, rt.store
    top = np.argsort(-g.N)[:8]
    G = nx.DiGraph()
    for i in top:
        row = g._trans_np[i]
        for j in np.argsort(-row)[:3]:
            if row[j] > 0:
                G.add_edge(int(i), int(j), w=float(row[j]))
    pos = nx.spring_layout(G, seed=settings.seed, k=1.1)
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    for u, v, d in G.edges(data=True):
        ax.annotate("", xy=pos[v], xytext=pos[u], arrowprops=dict(arrowstyle="-|>", color="#9aa4b2", lw=0.8 + 5 * d["w"],
                                                                 shrinkA=12, shrinkB=12, alpha=0.8))
    for n in G.nodes:
        r = st.records[n]
        src = n in set(map(int, top))
        ax.scatter(*pos[n], s=380 + 40 * np.sqrt(g.N[n]) if src else 150, color=VERT_COLOR[r["vertical"]], zorder=3,
                   edgecolor="white", linewidth=2)
        ax.text(pos[n][0], pos[n][1] + (0.075 if src else 0.055), "%s%s" % (r["sku_id"], "\nN=%d" % g.N[n] if src else ""),
                ha="center", fontsize=8, color=ps.INK)
    for v, c in VERT_COLOR.items():
        ax.scatter([], [], color=c, label=v)
    ax.legend(loc="lower left", title="vertical")
    ax.set_title("Directed substitution graph: top-8 most-substituted OOS SKUs -> their top-3 targets (edge width = transition prob.)")
    ax.axis("off")
    ps.save_fig(fig, _out("covisitation_network_sample.png"))


def pairwise_distributions(rt: HybridRetriever, events: pd.DataFrame) -> None:
    from src.models.substitution_ranker import build_frame
    fr = build_frame(rt, events, "rank_train")
    from config.settings import FEATURE_COLS
    ix = {c: i for i, c in enumerate(FEATURE_COLS)}
    y = fr["y"] > 0
    panels = [("price_ratio", "Price ratio (candidate / source)", (0.4, 2.0)),
              ("unit_price_ratio", "Unit-price delta (ratio - 1)", (-0.8, 1.5)),
              ("s_visual", "Visual similarity (image cosine)", None), ("s_text", "Text-spec similarity (cosine)", None)]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (col, title, rng) in zip(axs, panels):
        v = fr["X"][:, ix[col]].astype(float)
        if col == "unit_price_ratio":
            v = v - 1.0
        if rng is None:
            lo, hi = np.percentile(v, [0.5, 99.5]); rng = (lo, hi)
        bins = np.linspace(rng[0], rng[1], 36)
        ax.hist(v[~y], bins=bins, density=True, color=ps.ORANGE, alpha=0.55, label="rejected / not chosen (n=%d)" % (~y).sum())
        ax.hist(v[y], bins=bins, density=True, color=ps.BLUE, alpha=0.65, label="accepted (n=%d)" % y.sum())
        ax.axvline(np.median(v[y]), color=ps.BLUE, lw=1.4, ls="--"); ax.axvline(np.median(v[~y]), color=ps.ORANGE, lw=1.4, ls="--")
        ax.set_title(title, fontsize=10.5); ax.set_ylabel("density"); ps.style_ax(ax)
    axs[0].legend(loc="upper right", fontsize=8)
    ps.save_fig(fig, _out("pairwise_feature_distributions.png"))


def generate_all() -> Dict[str, Any]:
    cat = pd.read_parquet(settings.p("data", "catalog.parquet"))
    inv = pd.read_parquet(settings.p("data", "inventory.parquet"))
    ev = pd.read_parquet(settings.p("data", "session_switches.parquet"))
    rt = load_retriever(with_ranker=False)
    stockout_heatmap(cat, inv)
    method = embedding_projection(cat, rt.joint[: len(cat)])
    alpha_curve(rt)
    covis_network(rt)
    pairwise_distributions(rt, ev)
    log.info("feature visualizations written (projection=%s)", method)
    return {"projection": method}


if __name__ == "__main__":
    generate_all()
