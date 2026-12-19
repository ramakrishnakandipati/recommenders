"""Publication-quality plots (outputs/plots) and feature visualizations (outputs/feature_visualizations)."""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.evaluation.metrics import ranking_metrics  # noqa: E402
from src.models.mmoe import TASKS  # noqa: E402

log = logging.getLogger("omni.viz")
DPI = 300
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
TASK_COLORS = dict(zip(TASKS, ["#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed"]))


def _save(fig: plt.Figure, path: Any) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("saved %s", path)


# ---------------------------------------------------------------------- plots/
def plot_two_tower(pm: Any) -> None:
    h = pd.read_csv(pm.metric("two_tower_history.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(h.epoch, h.train_loss, label="Train", color="#2563eb", lw=2)
    ax[0].plot(h.epoch, h.val_loss, label="Validation", color="#dc2626", lw=2)
    ax[0].set(xlabel="Epoch", ylabel="LogQ-corrected InfoNCE loss", title="Two-Tower InfoNCE loss")
    ax[0].legend()
    ax[1].plot(h.epoch, h.val_recall50, color="#16a34a", lw=2, marker="o", ms=4)
    best = h.val_recall50.idxmax()
    ax[1].scatter([h.epoch[best]], [h.val_recall50[best]], color="#d97706", s=80, zorder=5,
                  label=f"Best {h.val_recall50[best]:.3f} (epoch {int(h.epoch[best])})")
    ax[1].set(xlabel="Epoch", ylabel="Validation Recall@50", title="Retrieval Recall@50 progression")
    ax[1].legend()
    _save(fig, pm.plot("two_tower_training_curves.png"))


def plot_mmoe_history(pm: Any) -> None:
    h = pd.read_csv(pm.metric("mmoe_history.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for t in TASKS:
        ax[0].plot(h.epoch, h[f"train_bce_{t}"], ls="--", color=TASK_COLORS[t], alpha=0.6)
        ax[0].plot(h.epoch, h[f"val_bce_{t}"], color=TASK_COLORS[t], lw=2, label=t)
        ax[1].plot(h.epoch, h[f"val_auc_{t}"], color=TASK_COLORS[t], lw=2, marker="o", ms=3, label=t)
    ax[0].set(xlabel="Epoch", ylabel="BCE loss", title="Per-task BCE loss (dashed = train, solid = val)")
    ax[1].set(xlabel="Epoch", ylabel="Validation AUC", title="Per-task validation AUC")
    ax[0].legend(ncol=2, fontsize=8)
    ax[1].legend(ncol=2, fontsize=8)
    _save(fig, pm.plot("mmoe_multitask_loss_and_auc.png"))


def plot_roc_pr(pm: Any, rk: Dict[str, Any]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for t, name in enumerate(TASKS):
        m = rk["M"][:, t]
        y, s = rk["Y"][m, t], rk["P"][m, t]
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, color=TASK_COLORS[name], lw=2, label=f"{name} (AUC {rk['auc'][name]:.3f})")
        ax[1].plot(rc, pr, color=TASK_COLORS[name], lw=2, label=f"{name} (base {y.mean():.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC - test split")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall - test split")
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="upper right")
    _save(fig, pm.plot("mmoe_roc_pr_curves.png"))


def plot_mmr_tradeoff(pm: Any) -> None:
    d = pd.read_csv(pm.metric("mmr_sweep.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(d.gini_diversity, d["net_margin@10"], "-", color="#94a3b8", lw=1.5, zorder=1)
    sc = ax.scatter(d.gini_diversity, d["net_margin@10"], c=d.mmr_lambda, cmap="viridis", s=120, zorder=2,
                    edgecolor="white")
    for _, r in d.iterrows():
        ax.annotate(f"λ={r.mmr_lambda:.1f}", (r.gini_diversity, r["net_margin@10"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8)
    fig.colorbar(sc, label="MMR λ (1 = pure relevance)")
    ax.set(xlabel="Gini-Simpson category diversity @10", ylabel="Expected net margin @10 ($/slate)",
           title="Diversity vs. margin Pareto frontier across MMR λ")
    _save(fig, pm.plot("mmr_diversity_vs_margin_tradeoff.png"))


def plot_flows(pm: Any) -> None:
    """Stage-by-stage metrics for every flow example (needs ``flow_results.json``)."""
    import json
    f = pm.metric("flow_results.json")
    if not f.exists():
        log.warning("flow_results.json missing; skipping end_to_end_flow_metrics.png")
        return
    res = json.loads(f.read_text())
    rows = []
    for fi, fl in enumerate(res["flows"], 1):
        for ex in fl["examples"]:
            for k, s in enumerate(ex["steps"]):
                a, r, t = s["trace"]["assembly"], s["trace"]["rules"], s["trace"]["retrieval"]
                rows.append(dict(flow=fl["title"].split(" - ")[1], example=ex["title"].split(":")[0], step=k + 1,
                                 label=f"F{fi}-E{ex['title'].split(':')[0][-1]}-S{k + 1}",
                                 retrieved=r["retrieved"], inventory=r["after_inventory"], geo=r["after_geo_fence"],
                                 final=r["after_purchase_suppression"], displayed=a["displayed"], pass_rate=r["pass_rate"],
                                 gini=a["page_gini_simpson"], new=a["new_arrivals"], lat=s["latency_ms"]["total"],
                                 pctr=np.mean([v["mean_pCTR"] for v in a["per_carousel"].values()]),
                                 margin=sum(v["expected_net_margin"] for v in a["per_carousel"].values()),
                                 **{f"lat_{k2}": v for k2, v in s["latency_ms"].items() if k2 != "total"}))
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    x = np.arange(len(d))
    w = 0.2
    for j, (c, lab, col) in enumerate((("retrieved", "Retrieved", "#93c5fd"), ("inventory", "After inventory", "#60a5fa"),
                                       ("final", "After all rules", "#2563eb"), ("displayed", "Displayed", "#16a34a"))):
        ax[0, 0].bar(x + (j - 1.5) * w, d[c], w, label=lab, color=col)
    ax[0, 0].set(title="Candidate funnel per flow step", ylabel="items")
    ax[0, 0].legend(fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.18))
    bottom = np.zeros(len(d))
    for c, col in zip([c for c in d.columns if c.startswith("lat_")], sns.color_palette("Blues", 6)):
        ax[0, 1].bar(x, d[c], bottom=bottom, label=c[4:], color=col)
        bottom += d[c].values
    ax[0, 1].axhline(50, color="k", ls=":", lw=1)
    ax[0, 1].set(title="Stage latency per flow step (dotted = 50 ms budget)", ylabel="ms")
    ax[0, 1].legend(fontsize=7, ncol=2)
    ax[1, 0].bar(x - 0.2, d.gini, 0.4, color="#7c3aed", label="Page Gini-Simpson diversity")
    ax[1, 0].bar(x + 0.2, d.pctr, 0.4, color="#d97706", label="Mean pCTR of displayed items")
    ax[1, 0].set(title="Diversity and relevance per flow step")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].bar(x, d.margin, color="#16a34a")
    for i, n in enumerate(d.new):
        ax[1, 1].text(i, d.margin[i], f"{int(n)} new", ha="center", va="bottom", fontsize=7)
    ax[1, 1].set(title="Expected net margin of page ($) and new arrivals shown", ylabel="$")
    for a_ in ax.ravel():
        a_.set_xticks(x)
        a_.set_xticklabels(d.label, rotation=70, fontsize=8)
    key = "  |  ".join(f"F{i}: {fl['title'].split(' - ')[1]}" for i, fl in enumerate(res["flows"], 1))
    fig.suptitle(f"End-to-end flows (E = example, S = step)   {key}", fontsize=10)
    _save(fig, pm.plot("end_to_end_flow_metrics.png"))


def plot_latency(pm: Any) -> None:
    d = pd.read_csv(pm.metric("latency_raw.csv"))
    stages = [c for c in d.columns if c != "total"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sns.boxplot(data=d[stages], orient="h", ax=ax[0], color="#93c5fd", fliersize=2)
    ax[0].set(xlabel="Latency (ms)", title="Per-stage latency over %d requests" % len(d))
    ax[1].hist(d.total, bins=40, color="#2563eb", alpha=0.85)
    for q, c in ((0.5, "#16a34a"), (0.95, "#d97706"), (0.99, "#dc2626")):
        v = d.total.quantile(q)
        ax[1].axvline(v, color=c, lw=2, label=f"p{int(q * 100)} = {v:.1f} ms")
    ax[1].axvline(50, color="k", ls=":", label="50 ms budget")
    ax[1].set(xlabel="End-to-end latency (ms)", ylabel="Requests", title="Total latency distribution")
    ax[1].legend()
    _save(fig, pm.plot("inference_latency_breakdown.png"))


# ---------------------------------------------------------------------- feature_visualizations/
def _project(eng: Any) -> Tuple[Any, np.ndarray]:
    """Fit UMAP (t-SNE fallback) on item embeddings; returns (reducer or None, 2D coords)."""
    emb = eng.item_emb.cpu().numpy()
    try:
        import umap
        red = umap.UMAP(n_neighbors=25, min_dist=0.2, metric="cosine", random_state=42)
        return red, red.fit_transform(emb)
    except Exception as e:  # pragma: no cover
        log.warning("UMAP unavailable (%s); using t-SNE", e)
        from sklearn.manifold import TSNE
        return None, TSNE(n_components=2, random_state=42, init="pca").fit_transform(emb)


def viz_item_embeddings(eng: Any, pm: Any, red: Any, xy: np.ndarray) -> None:
    cats = eng.data["item"]["cat"]
    names = eng.data["category_names"]
    pal = sns.color_palette("husl", len(names))
    fig, ax = plt.subplots(figsize=(9, 7))
    for c, n in enumerate(names):
        m = cats == c
        ax.scatter(xy[m, 0], xy[m, 1], s=7, color=pal[c], label=n, alpha=0.8, linewidths=0)
    ax.legend(markerscale=3, fontsize=8, ncol=2, title="Category")
    ax.set(title="Two-Tower item embeddings (UMAP, cosine) coloured by category", xlabel="UMAP-1", ylabel="UMAP-2")
    _save(fig, pm.feature_viz("item_embedding_umap_categories.png"))


def viz_cold_vs_warm(eng: Any, pm: Any, xy: np.ndarray) -> None:
    emb = eng.item_emb
    new, cats = eng.fs.item_is_new, eng.fs.item_cat
    warm_idx, cold_idx = torch.where(~new)[0], torch.where(new)[0]
    # k-NN category agreement: do cold items land among same-category warm items?
    sims = emb[cold_idx] @ emb[warm_idx].T
    nn_cat = cats[warm_idx][sims.topk(10, dim=1).indices]
    agree = (nn_cat == cats[cold_idx].unsqueeze(1)).float().mean().item()
    cat_np, new_np = cats.cpu().numpy(), new.cpu().numpy()
    pal = sns.color_palette("husl", eng.dims["n_cat"])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(xy[~new_np, 0], xy[~new_np, 1], s=6, c=[pal[c] for c in cat_np[~new_np]], alpha=0.35, linewidths=0)
    ax.scatter(xy[new_np, 0], xy[new_np, 1], s=34, c=[pal[c] for c in cat_np[new_np]], marker="*",
               edgecolor="black", linewidths=0.4, label=f"Cold-start SKUs (n={int(new_np.sum())})")
    ax.scatter([], [], s=10, color="gray", alpha=0.5, label=f"Warm SKUs (n={int((~new_np).sum())})")
    ax.legend(loc="upper right")
    ax.set(title=f"Cold-start vs warm alignment - 10-NN same-category agreement = {agree:.1%}",
           xlabel="UMAP-1", ylabel="UMAP-2")
    _save(fig, pm.feature_viz("cold_vs_warm_item_alignment.png"))
    pd.Series({"cold_10nn_same_category_agreement": agree}).to_json(pm.metric("cold_alignment.json"))


def _user_vecs(eng: Any, users: np.ndarray, hists: np.ndarray) -> torch.Tensor:
    """Embed (user, session history) pairs with neutral context; ``hists`` holds item ids, -1 = pad."""
    n, K = hists.shape
    h = torch.as_tensor(hists + 1, device=eng.device).long()
    h = torch.where(h > 0, h, torch.zeros_like(h))
    z = torch.zeros(n, dtype=torch.long, device=eng.device)
    return eng.tt.encode_users(eng.fs, torch.as_tensor(users, device=eng.device).long(), h, z, z + 1, z)


@torch.no_grad()
def viz_session_drift(eng: Any, pm: Any, red: Any, xy: np.ndarray) -> None:
    """Trajectory of a user embedding as session clicks move from category A to category B."""
    d = eng.data
    cats, pop, warm = d["item"]["cat"], d["item"]["pop"], ~d["item"]["is_new"]
    K = eng.dims["K"]
    names = d["category_names"]
    top_items = {c: [int(i) for i in np.argsort(-(pop * (cats == c) * warm))[:6]] for c in range(len(names))}
    rng = np.random.default_rng(0)
    users = rng.choice(np.where(d["user"]["seg"] != 3)[0], 200, replace=False)

    def session(a: int, b: int, k: int) -> np.ndarray:
        clicks = (top_items[a][:4] + top_items[b][:6])[:k]
        out = -np.ones(K, dtype=np.int64)
        if clicks:
            out[K - len(clicks[-K:]):] = clicks[-K:]
        return out

    ab = [(u, int(np.argsort(-d["user"]["aff_true"][u])[0]), int(np.argsort(-d["user"]["aff_true"][u])[3])) for u in users]
    share = {}
    for k in (0, 4, 10):
        v = _user_vecs(eng, np.array([u for u, _, _ in ab]), np.stack([session(a, b, k) for _, a, b in ab]))
        top = (v @ eng.item_emb.T).topk(30, dim=1).indices.cpu().numpy()
        share[k] = np.array([[(cats[t] == a).mean(), (cats[t] == b).mean()] for t, (_, a, b) in zip(top, ab)])
    gain = share[10][:, 1] - share[0][:, 1]
    summary = {"n_users": len(ab), "mean_share_target_before": float(share[0][:, 1].mean()),
               "mean_share_target_after": float(share[10][:, 1].mean()),
               "frac_users_shifted_toward_intent": float((gain > 0).mean())}
    pd.Series(summary).to_json(pm.metric("session_drift.json"))
    best = int(np.argmax(gain))
    uid, a, b = ab[best]
    traj = _user_vecs(eng, np.full(11, uid), np.stack([session(a, b, k) for k in range(11)]))
    sims = traj @ eng.item_emb.T
    w, idx = sims.topk(20, dim=1)
    wn = torch.softmax(w * 20.0, dim=1).cpu().numpy()
    pts = np.einsum("tk,tkd->td", wn, xy[idx.cpu().numpy()])
    pal = sns.color_palette("husl", len(names))
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(xy[:, 0], xy[:, 1], s=5, c=[pal[c] for c in cats], alpha=0.22, linewidths=0)
    for c, lab in ((a, "long-term favourite"), (b, "session shift target")):
        m = cats == c
        ax.scatter(xy[m, 0], xy[m, 1], s=10, color=pal[c], alpha=0.85, linewidths=0, label=f"{names[c]} ({lab})")
    for k in range(10):
        ax.annotate("", xy=pts[k + 1], xytext=pts[k], arrowprops=dict(arrowstyle="->", color="black", lw=1.3))
    ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(11), cmap="autumn_r", s=70, edgecolor="black", zorder=5)
    for k, (x, y) in enumerate(pts):
        ax.annotate(str(k), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8, weight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.set(title=f"Real-time intent drift (user {uid}): 4 clicks in {names[a]}, then 6 in {names[b]}\n"
                 f"step k = clicks so far; position = similarity-weighted mean of the top-20 retrieved items",
           xlabel="UMAP-1", ylabel="UMAP-2")
    fig.text(0.01, -0.02, "Across %d users, the retrieved top-30 share of the shift category rose from %.1f%% to %.1f%%; "
             "%.0f%% of users shifted toward the new intent." % (
                 summary["n_users"], 100 * summary["mean_share_target_before"], 100 * summary["mean_share_target_after"],
                 100 * summary["frac_users_shifted_toward_intent"]), fontsize=8)
    _save(fig, pm.feature_viz("user_session_intent_drift.png"))


def viz_gate_heatmap(pm: Any, rk: Dict[str, Any]) -> None:
    g = rk["gates"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.heatmap(g, annot=True, fmt=".2f", cmap="viridis", ax=ax, yticklabels=TASKS,
                xticklabels=[f"E{i}" for i in range(g.shape[1])], cbar_kws={"label": "mean softmax gate weight"})
    ax.set(title="MMoE expert gate activation (test split, mean over rows)", xlabel="Expert", ylabel="Task")
    _save(fig, pm.feature_viz("mmoe_expert_gate_heatmap.png"))


def viz_feature_distributions(eng: Any, pm: Any) -> None:
    d = eng.data
    u, it, ev = d["user"], d["item"], d["events"]
    segs, cats = d["segment_names"], d["category_names"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    aff = np.stack([u["aff_true"][u["seg"] == s].mean(0) for s in range(4)])
    sns.heatmap(aff, ax=ax[0, 0], cmap="mako_r", annot=True, fmt=".2f", annot_kws={"size": 7},
                xticklabels=cats, yticklabels=segs, cbar_kws={"label": "mean affinity"})
    ax[0, 0].set_title("Long-term category affinity by segment")
    ax[0, 0].tick_params(axis="x", rotation=60)
    tier = pd.crosstab(pd.Series(np.array(segs)[u["seg"]], name="segment"),
                       pd.Series(np.array(["Budget", "Mid", "Premium"])[u["price_tier"]], name="tier"),
                       normalize="index")[["Budget", "Mid", "Premium"]]
    tier.plot(kind="bar", stacked=True, ax=ax[0, 1], color=["#93c5fd", "#3b82f6", "#1e3a8a"], rot=15)
    ax[0, 1].set(title="Price-sensitivity tier mix by segment", ylabel="Share of users")
    cov = (it["store_stock"] > 0).mean(0)
    ax[1, 0].hist(cov, bins=25, color="#16a34a", alpha=0.85)
    ax[1, 0].axvline(cov.mean(), color="k", ls="--", label=f"mean store coverage {cov.mean():.0%}")
    ax[1, 0].set(title="BOPIS stock coverage (share of stores holding each SKU)", xlabel="Store coverage", ylabel="SKUs")
    ax[1, 0].legend()
    tr = d["split"] == 0
    rates = {"Click": ev["click"][tr].mean(), "Add-to-cart": ev["atc"][tr].mean(),
             "Purchase": ev["purchase"][tr].mean(), "Return": ev["ret"][tr].sum() / max(ev["purchase"][tr].sum(), 1),
             "Repeat 7d": ev["repeat7"][tr].mean()}
    bars = ax[1, 1].bar(list(rates), list(rates.values()), color=["#2563eb", "#16a34a", "#d97706", "#dc2626", "#7c3aed"])
    for b_, v in zip(bars, rates.values()):
        ax[1, 1].text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
    ax[1, 1].set(title="Funnel rates (train split; Return = per purchase)", ylabel="Rate", ylim=(0, max(rates.values()) * 1.2))
    _save(fig, pm.feature_viz("omnichannel_feature_distributions.png"))


def render_all(eng: Any, pm: Any, cfg: Dict[str, Any]) -> None:
    """Render all 10 required figures."""
    rk = ranking_metrics(eng)
    plot_two_tower(pm)
    plot_mmoe_history(pm)
    plot_roc_pr(pm, rk)
    plot_mmr_tradeoff(pm)
    plot_latency(pm)
    plot_flows(pm)
    red, xy = _project(eng)
    viz_item_embeddings(eng, pm, red, xy)
    viz_cold_vs_warm(eng, pm, xy)
    viz_session_drift(eng, pm, red, xy)
    viz_gate_heatmap(pm, rk)
    viz_feature_distributions(eng, pm)
