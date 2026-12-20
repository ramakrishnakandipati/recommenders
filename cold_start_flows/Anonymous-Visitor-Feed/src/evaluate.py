"""Offline ranking metrics, OPE (IPS / SNIPS / DR), latency benchmark and publication plots."""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import get_config, setup_logging, logger
from .data_generator import encode_context, CTX_DIM, TAXONOMY

PAL = ["#2a6fdb", "#e07b22", "#2e9e6b", "#c0392b", "#7b5ea7", "#888888"]
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "font.size": 10, "axes.titleweight": "bold"})


def _save(fig, name, cfg):
    p = cfg.sub("visualizations") / name; fig.tight_layout(); fig.savefig(p, dpi=160); plt.close(fig); return p


def _html(fig, name, cfg):
    try: fig.write_html(str(cfg.sub("visualizations") / name), include_plotlyjs="cdn")
    except Exception as e: logger.warning("plotly html failed %s" % e)


def plot_training(hist, cfg):
    h = pd.DataFrame(hist); fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.epoch, h.loss, color=PAL[0], marker="o"); ax[0].set(title="SASRec training loss", xlabel="epoch", ylabel="BCE loss")
    ax[1].plot(h.epoch, h.val_ndcg10, color=PAL[1], marker="o", label="NDCG@10"); ax[1].plot(h.epoch, h.val_hr10, color=PAL[2], marker="s", label="HR@10")
    ax[1].set(title="Validation next-item ranking", xlabel="epoch"); ax[1].legend()
    _save(fig, "sasrec_training_curves.png", cfg)
    import plotly.graph_objects as go
    f = go.Figure(); f.add_scatter(x=h.epoch, y=h.val_ndcg10, name="val NDCG@10"); f.add_scatter(x=h.epoch, y=h.loss, name="loss", yaxis="y2")
    f.update_layout(title="SASRec training", yaxis2=dict(overlaying="y", side="right")); _html(f, "sasrec_training_curves.html", cfg)


# ---------- simulator ground truth (click model of data_generator) ----------------------------
def click_prob_matrix(sess: pd.DataFrame, catalog: pd.DataFrame, K=24):
    arm_cat = catalog.drop_duplicates("arm").set_index("arm")["category"].to_dict()
    arm_subs = catalog.groupby("arm")["sub_category"].agg(lambda s: set(s)).to_dict()
    P = np.zeros((len(sess), K))
    mob = sess.device_os.isin(["ios", "android"]).values
    for a in range(K):
        full = sess.intent_sub.map(lambda s: s in arm_subs[a]).values
        cm = (sess.intent_cat == arm_cat[a]).values
        P[:, a] = 0.12 + 0.50 * full + 0.22 * (cm & ~full) - 0.04 * mob
    return P


def _ctx_matrix(df):
    return np.stack([encode_context(r) for r in df.to_dict("records")])


def _ridge_pred(Xtr, atr, ytr, Xte, K=24, lam=1.0):
    out = np.zeros((len(Xte), K)); d = Xtr.shape[1]
    for a in range(K):
        m = atr == a; Xa = Xtr[m]
        th = np.linalg.solve(Xa.T @ Xa + lam * np.eye(d), Xa.T @ ytr[m]) if m.sum() else np.zeros(d)
        out[:, a] = Xte @ th
    return out


def softmax_rows(z, t):
    z = z / t; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def ope_estimates(pi, a_log, p_log, y, q, clip=20.0, n_boot=200, seed=0):
    """pi [N,K] eval policy, q [N,K] reward model. Returns dict of estimates with bootstrap 95% CI."""
    N = len(y); w = np.minimum(pi[np.arange(N), a_log] / p_log, clip)
    dm = (pi * q).sum(1); dr = dm + w * (y - q[np.arange(N), a_log]); ips = w * y
    est = {"IPS": ips, "DR": dr, "DM": dm}
    out = {k: float(v.mean()) for k, v in est.items()}; out["SNIPS"] = float((w * y).sum() / w.sum())
    rng = np.random.default_rng(seed); ci = {}
    for k, v in list(est.items()):
        bs = [v[rng.integers(0, N, N)].mean() for _ in range(n_boot)]; ci[k] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out["ci95"] = ci; out["ess"] = float(w.sum() ** 2 / (w ** 2).sum()); return out


def run_ope(cfg, pipe):
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet")
    tr, te = sess[sess.split == "train"], sess[sess.split == "test"]
    Xtr, Xte = _ctx_matrix(tr), _ctx_matrix(te)
    a_tr, a_te, p_log = tr.logged_arm.values, te.logged_arm.values, te.propensity.values
    Y = {"bounce_rate": te.bounce.values.astype(float), "cvr": te.purchase.values.astype(float), "mean_reward": te.reward.values}
    Q = {"bounce_rate": _ridge_pred(Xtr, a_tr, tr.bounce.values.astype(float), Xte),
         "cvr": _ridge_pred(Xtr, a_tr, tr.purchase.values.astype(float), Xte),
         "mean_reward": _ridge_pred(Xtr, a_tr, tr.reward.values, Xte)}
    # evaluation policies (all arms get support so weights are bounded)
    from .models.contextual_bandit import GPUContextualBandit
    b = pipe.bandit; mu, var = b.mean_and_var(Xte); mu, var = mu.cpu().numpy(), var.cpu().numpy()
    ucb = mu + b.alpha0 * np.sqrt(var)
    pol = {"Uniform random": np.full((len(te), 24), 1 / 24)}
    pop = np.bincount(a_tr, weights=tr.reward.values, minlength=24) / np.maximum(np.bincount(a_tr, minlength=24), 1)
    pol["Global best arm (non-contextual)"] = softmax_rows(np.tile(pop, (len(te), 1)), 0.05)
    pol["LinUCB bandit (t=0)"] = softmax_rows(ucb, 0.05)
    th = np.zeros((len(te), 24))
    for _ in range(50):
        s = b.thompson(torch.as_tensor(Xte, device=b.device)); th[np.arange(len(te)), s.argmax(1).cpu().numpy()] += 1
    pol["Thompson sampling (t=0)"] = 0.98 * th / th.sum(1, keepdims=True) + 0.02 / 24
    res = {"logging_policy": {k: float(v.mean()) for k, v in Y.items()}, "n_test": int(len(te)), "policies": {}}
    P = click_prob_matrix(te, pipe.catalog)
    for name, pi in pol.items():
        r = {m: ope_estimates(pi, a_te, p_log, Y[m], Q[m]) for m in Y}
        r["simulated_true_bounce_rate"] = float((pi * (1 - P)).sum(1).mean())
        res["policies"][name] = r
    res["logging_policy"]["simulated_true_bounce_rate"] = float(np.mean([1 - P[i, a_te[i]] for i in range(len(te))]))
    (cfg.sub("metrics") / "ope.json").write_text(json.dumps(res, indent=2))
    rows = [{"policy": n, "metric": m, **{k: v[k] for k in ("IPS", "SNIPS", "DR")}} for n, r in res["policies"].items() for m, v in r.items() if isinstance(v, dict)]
    pd.DataFrame(rows).to_csv(cfg.sub("metrics") / "ope.csv", index=False)
    # plot
    names = list(pol); base = res["logging_policy"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axi, m, t in [(ax[0], "bounce_rate", "Bounce rate (lower is better)"), (ax[1], "cvr", "First-session CVR (higher is better)")]:
        x = np.arange(len(names)); wd = .27
        for j, est in enumerate(["IPS", "SNIPS", "DR"]):
            v = [res["policies"][n][m][est] for n in names]
            axi.bar(x + (j - 1) * wd, v, wd, label=est, color=PAL[j])
        axi.axhline(base[m], color="k", ls="--", lw=1, label="logging policy"); axi.set_xticks(x); axi.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7); axi.set_title(t)
    ax[0].legend(fontsize=8); _save(fig, "ope_policy_comparison.png", cfg)
    import plotly.graph_objects as go
    f = go.Figure([go.Bar(name=e, x=names, y=[res["policies"][n]["bounce_rate"][e] for n in names]) for e in ["IPS", "SNIPS", "DR"]])
    f.update_layout(title="OPE bounce rate by policy", barmode="group"); _html(f, "ope_policy_comparison.html", cfg)
    return res


def run_regret(cfg, pipe):
    from .models.contextual_bandit import GPUContextualBandit
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet"); s = sess.sample(6000, random_state=1).reset_index(drop=True)
    P = click_prob_matrix(s, pipe.catalog); X = _ctx_matrix(s); rng = np.random.default_rng(3)
    ER = P * 0.1 - (1 - P); best = ER.max(1)
    out = {}
    for name in ["LinUCB (alpha decay)", "Thompson", "Random"]:
        bd = GPUContextualBandit(24, CTX_DIM, cfg.bandit["alpha0"], cfg.bandit["ridge"], cfg.bandit["ts_scale"], pipe.dev); reg = []
        for i in range(len(s)):
            x = torch.as_tensor(X[i], device=bd.device)
            if name.startswith("LinUCB"): a = int(bd.ucb(x, alpha=bd.alpha())[0].argmax())
            elif name == "Thompson": a = int(bd.thompson(x).argmax())
            else: a = int(rng.integers(24))
            r = 0.1 if rng.random() < P[i, a] else -1.0
            bd.update(x, a, r); reg.append(best[i] - ER[i, a])
        out[name] = np.cumsum(reg)
    ks = np.arange(0, 3000); fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for j, (n, c) in enumerate(out.items()): ax[0].plot(c, label=n, color=PAL[[0, 2, 5][j]])
    ax[0].set(title="Cumulative regret (online simulation)", xlabel="sessions", ylabel="regret"); ax[0].legend()
    for a0, c in [(0.5, PAL[2]), (1.0, PAL[0]), (2.0, PAL[1])]:
        ax[1].plot(ks, a0 / np.sqrt(ks + 1), color=c, label="alpha0=%.1f" % a0)
    ax[1].set(title="Exploration decay  alpha(k)=alpha0/sqrt(k+1)", xlabel="k", ylabel="alpha"); ax[1].legend()
    _save(fig, "bandit_regret_and_decay.png", cfg)
    import plotly.graph_objects as go
    f = go.Figure([go.Scatter(y=v, name=n) for n, v in out.items()]); f.update_layout(title="Cumulative regret"); _html(f, "bandit_regret.html", cfg)
    res = {n: float(v[-1]) for n, v in out.items()}
    return res


def run_ranking(cfg, pipe, n_sess=1200, policy="hybrid"):
    from .train import build_sequences, eval_next_item
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet"); te = sess[sess.split == "test"]
    L = cfg.sasrec["max_len"]; I, A, D = build_sequences(te, L)
    hr, nd = eval_next_item(pipe.model, I, A, D, pipe.dev, L)
    # popularity baseline on same protocol
    pop_rank = np.argsort(-pipe.catalog.popularity.values); top = set(pipe.ids[pop_rank[:10]].tolist())
    tgt = I[:, -1]; pop_hr = float(np.mean([t in top for t in tgt if t]))
    # full hybrid slates
    multi = [(r.session_id, json.loads(r.events), r) for r in te.itertuples() if len(json.loads(r.events)) >= 3][:n_sess]
    hits = 0; ndcg = 0.0; items_seen = set(); ilds = []; sub6 = []
    for sid, ev, r in multi:
        evs = [dict(item_id=e[0], action=e[1], ts=e[2]) for e in ev[:-1]]
        ctx = dict(utm_source=r.utm_source, utm_campaign=r.utm_campaign, referrer=r.referrer, device_os=r.device_os, geo_region=r.geo_region, hour_of_day=r.hour_of_day)
        out = pipe.recommend("eval_" + sid, ctx, evs, 10, record=False, policy=policy)
        ids = [i["item_id"] for i in out["items"]]; items_seen.update(ids); sub6.append(out["subcats_above_fold"])
        if ev[-1][0] in ids: hits += 1; ndcg += 1 / np.log2(ids.index(ev[-1][0]) + 2)
        E = pipe.content[[pipe.row_of[i] for i in ids]]; S = E @ E.T; ilds.append(float(1 - (S.sum() - len(ids)) / (len(ids) * (len(ids) - 1))))
        pipe.store.delete("eval_" + sid)
    m = {"sasrec_next_item_HR@10": hr, "sasrec_next_item_NDCG@10": nd, "popularity_HR@10": pop_hr,
         "hybrid_slate_HR@10": hits / len(multi), "hybrid_slate_NDCG@10": ndcg / len(multi),
         "catalog_coverage": len(items_seen) / len(pipe.ids), "intra_list_diversity": float(np.mean(ilds)),
         "mean_subcats_above_fold": float(np.mean(sub6)), "pct_slates_ge3_subcats": float(np.mean([s >= 3 for s in sub6])), "n_eval_sessions": len(multi)}
    return m


def run_latency(cfg, pipe, n=300):
    ctx = dict(utm_source="tiktok", utm_campaign="influencer_drop", referrer="tiktok.com", device_os="ios", geo_region="us-west", hour_of_day=20)
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet"); evs = json.loads(sess[sess.events.map(lambda e: len(json.loads(e)) >= 6)].iloc[0].events)
    ev = [dict(item_id=e[0], action=e[1], ts=e[2]) for e in evs[:6]]
    res = {}
    for name, events in [("zero_click_bandit", []), ("hybrid_sasrec_bandit", ev)]:
        for i in range(40): pipe.recommend("lat", ctx, events, 10, record=False)
        rows = [pipe.recommend("lat", ctx, events, 10, record=False)["latency_ms"] for _ in range(n)]
        df = pd.DataFrame(rows)
        res[name] = {c: {"p50": float(df[c].quantile(.5)), "p95": float(df[c].quantile(.95)), "p99": float(df[c].quantile(.99))} for c in df.columns}
    res["meets_30ms_p99"] = bool(all(res[k]["total"]["p99"] < 30 for k in ("zero_click_bandit", "hybrid_sasrec_bandit")))
    return res


def run_embedding_plots(cfg, pipe):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import plotly.graph_objects as go
    cat = pipe.catalog.category.values; E = pipe._index_vectors()
    P = PCA(2, random_state=0).fit_transform(E); T = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(E)
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet"); te = sess[(sess.split == "test")]
    te = te[te.events.map(lambda e: len(json.loads(e)) >= 3)].head(600)
    U = np.vstack([pipe.user_vector([dict(item_id=e[0], action=e[1], ts=e[2]) for e in json.loads(r.events)]).cpu().numpy() for r in te.itertuples()])
    both = PCA(2, random_state=0).fit(np.vstack([E, U])); PE, PU = both.transform(E), both.transform(U)
    cats = list(TAXONOMY); fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for j, c in enumerate(cats):
        m = cat == c
        ax[0].scatter(*P[m].T, s=4, label=c, alpha=.7); ax[1].scatter(*T[m].T, s=4, alpha=.7)
    ax[0].set_title("Item embeddings - PCA"); ax[1].set_title("Item embeddings - t-SNE")
    ax[0].legend(fontsize=6, markerscale=3)
    ax[2].scatter(*PE.T, s=3, c="#cccccc"); ic = te.intent_cat.map({c: i for i, c in enumerate(cats)}).values
    sc = ax[2].scatter(*PU.T, s=10, c=ic, cmap="tab10"); ax[2].set_title("Session intent vectors u_t over items (PCA)")
    _save(fig, "embedding_projections.png", cfg)
    f = go.Figure([go.Scatter(x=T[cat == c, 0], y=T[cat == c, 1], mode="markers", name=c, text=pipe.catalog.name.values[cat == c], marker=dict(size=4)) for c in dict.fromkeys(cat)])
    f.update_layout(title="Item embeddings t-SNE"); _html(f, "embedding_tsne.html", cfg)


def run_attention(cfg, pipe):
    sess = pd.read_parquet(cfg.sub("data") / "sessions.parquet")
    r = next(r for r in sess[sess.split == "test"].itertuples() if len(json.loads(r.events)) >= 7)
    ev = json.loads(r.events)[:7]; evs = [dict(item_id=e[0], action=e[1], ts=e[2]) for e in ev]
    _, attn = pipe.user_vector(evs, attn=True); L = attn[0].shape[0]; n = len(ev)
    labels = ["%s\n%s" % (pipe.catalog.iloc[pipe.row_of[e[0]]].sub_category[:12], e[1]) for e in ev]
    fig, ax = plt.subplots(1, len(attn), figsize=(5.4 * len(attn), 4.6))
    for k, a in enumerate(np.atleast_1d(ax)):
        im = a.imshow(attn[k][-n:, -n:], cmap="viridis"); a.set_xticks(range(n)); a.set_yticks(range(n)); a.set_xticklabels(labels, fontsize=6, rotation=45, ha="right"); a.set_yticklabels(labels, fontsize=6)
        a.set_title("SASRec causal attention - layer %d" % (k + 1)); a.grid(False); fig.colorbar(im, ax=a, fraction=.046)
    _save(fig, "sasrec_attention_heatmap.png", cfg)
    import plotly.graph_objects as go
    f = go.Figure(go.Heatmap(z=attn[-1][-n:, -n:], colorscale="Viridis")); f.update_layout(title="Attention (last layer)", yaxis_autorange="reversed"); _html(f, "sasrec_attention_heatmap.html", cfg)


def main():
    from .pipeline import Pipeline
    cfg = get_config(); setup_logging("evaluation.log"); pipe = Pipeline(cfg)
    m = cfg.sub("metrics"); out = {}
    out["ranking"] = run_ranking(cfg, pipe); logger.info("ranking %s" % out["ranking"])
    out["ope"] = run_ope(cfg, pipe); out["regret_final"] = run_regret(cfg, pipe); logger.info("regret %s" % out["regret_final"])
    out["latency"] = run_latency(cfg, pipe); logger.info("latency %s" % {k: v["total"] for k, v in out["latency"].items() if isinstance(v, dict)})
    run_embedding_plots(cfg, pipe); run_attention(cfg, pipe)
    out["gpu"] = pipe.dm.info(); out["index_backend"] = pipe.index.backend
    (m / "evaluation.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame([out["ranking"]]).T.rename(columns={0: "value"}).to_csv(m / "ranking_metrics.csv")
    logger.info("evaluation complete")


if __name__ == "__main__":
    main()
