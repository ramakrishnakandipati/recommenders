"""Compare our models against simple baselines on the same test split.

  * Retrieval : popularity | long-term category affinity x popularity | Two-Tower without session | Two-Tower (full)
  * Ranking   : logistic regression (same features) | MMoE, per task AUC
  * Objective : pCTR only | business score | business score + MMR (homepage diversity / margin)

Writes outputs/metrics/model_comparison.json and outputs/plots/model_comparison.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.data.dataset import EventDataset, make_loader, to_device  # noqa: E402
from src.engine import Engine  # noqa: E402
from src.evaluation.metrics import KS, _eval_sessions, json_clean, slate_stats  # noqa: E402
from src.models.mmoe import TASKS, build_rank_matrix, task_targets  # noqa: E402
from src.utils.device import get_device, seed_everything  # noqa: E402
from src.utils.paths import PathManager, load_config  # noqa: E402


def recall_from_scores(score_fn, eng: Engine, ds: EventDataset) -> dict:
    """Recall@K overall / cold-start for any ``score_fn(batch) -> [B, n_items]`` scorer."""
    ranks, items = [], []
    for b in make_loader(ds, 2048, False):
        b = to_device(b, eng.device)
        s = score_fn(b)
        top = s.topk(max(KS), dim=1).indices
        m = top == b["item"].unsqueeze(1)
        ranks.append(torch.where(m.any(1), m.float().argmax(1), torch.full_like(b["item"], 10 ** 6)).cpu())
        items.append(b["item"].cpu())
    r, it = torch.cat(ranks).numpy(), torch.cat(items).numpy()
    cold = eng.data["item"]["is_new"][it]
    out = {}
    for k in KS:
        out[f"recall@{k}"] = float((r < k).mean())
        out[f"cold_recall@{k}"] = float((r[cold] < k).mean())
    return out


def main() -> None:
    cfg = load_config()
    pm = PathManager(cfg)
    seed_everything(cfg["seed"])
    eng = Engine(cfg, pm, get_device())
    dev, fs, data = eng.device, eng.fs, eng.data
    nI, nC = eng.dims["n_items"], eng.dims["n_cat"]
    test = EventDataset(data, 2, positives_only=True)

    # ---- retrieval baselines
    ev, sp = data["events"], data["split"]
    clicks = np.bincount(ev["item"][(sp == 0) & (ev["click"] > 0)], minlength=nI).astype(np.float32)
    pop = torch.as_tensor(clicks, device=dev)
    cat_of = fs.item_cat
    retrieval = {
        "Popularity (train clicks)": recall_from_scores(lambda b: pop.expand(len(b["item"]), -1), eng, test),
        "Long-term affinity x popularity": recall_from_scores(
            lambda b: fs.user_aff[b["user"]][:, cat_of] * (pop + 1e-3), eng, test)}

    def tt_scores(b, drop_session: bool):
        hist = torch.zeros_like(b["hist"]) if drop_session else b["hist"]
        u = eng.tt.encode_users(fs, b["user"], hist, b["dev"], b["tod"], b["chan"])
        return u @ eng.item_emb.T

    with torch.no_grad():
        retrieval["Two-Tower without session encoder input"] = recall_from_scores(lambda b: tt_scores(b, True), eng, test)
        retrieval["Two-Tower (full)"] = recall_from_scores(lambda b: tt_scores(b, False), eng, test)

    # ---- ranking baselines: logistic regression on identical features
    Xtr, Ytr, _ = build_rank_matrix(eng.tt, fs, EventDataset(data, 0), dev)
    Xte, Yte, _ = build_rank_matrix(eng.tt, fs, EventDataset(data, 2), dev)
    ytr, mtr = (t.cpu().numpy() for t in task_targets(Ytr))
    yte, mte = (t.cpu().numpy() for t in task_targets(Yte))
    sc = StandardScaler().fit(Xtr.cpu().numpy())
    xtr, xte = sc.transform(Xtr.cpu().numpy()), sc.transform(Xte.cpu().numpy())
    with torch.no_grad():
        mm_p = torch.sigmoid(eng.mmoe(Xte)).cpu().numpy()
    ranking = {"Logistic regression": {}, "MMoE": {}}
    for t, name in enumerate(TASKS):
        a, b = mtr[:, t] > 0, mte[:, t] > 0
        lr = LogisticRegression(max_iter=300, C=0.5).fit(xtr[a], ytr[a, t])
        ranking["Logistic regression"][name] = float(roc_auc_score(yte[b, t], lr.predict_proba(xte[b])[:, 1]))
        ranking["MMoE"][name] = float(roc_auc_score(yte[b, t], mm_p[b, t]))
        print(name, ranking["Logistic regression"][name], ranking["MMoE"][name], flush=True)

    # ---- objective comparison on the homepage (Top Picks)
    reqs = _eval_sessions(eng, 150)
    base = eng.objective
    cfgs = {"pCTR only, no MMR": (base.update({"w_cvr": 0, "w_ret": 0, "w_rtn": 0, "mmr_lambda": 1.0}), False),
            "Business score, no MMR": (base, False),
            "Business score + MMR (default)": (base, True)}
    objective = {k: slate_stats(eng, reqs, o, mmr=m) for k, (o, m) in cfgs.items()}
    res = {"retrieval": retrieval, "ranking_auc": ranking, "objective": objective}
    pm.metric("model_comparison.json").write_text(json.dumps(json_clean(res), indent=2))

    # ---- plot
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    pal = sns.color_palette("viridis", 4)
    names = list(retrieval)
    for j, (k, lab) in enumerate((("recall@50", "Recall@50"), ("recall@500", "Recall@500"), ("cold_recall@500", "Cold-start Recall@500"))):
        ax[0].bar(np.arange(len(names)) + (j - 1) * 0.27, [retrieval[n][k] for n in names], 0.27, label=lab, color=pal[j])
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels([n.replace(" ", "\n", 2) for n in names], fontsize=8)
    ax[0].set(title="Retrieval: recall by model", ylim=(0, 1))
    ax[0].legend(fontsize=8)
    x = np.arange(len(TASKS))
    ax[1].bar(x - 0.2, [ranking["Logistic regression"][t] for t in TASKS], 0.4, label="Logistic regression", color="#9ca3af")
    ax[1].bar(x + 0.2, [ranking["MMoE"][t] for t in TASKS], 0.4, label="MMoE", color="#0f766e")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(TASKS, fontsize=8)
    ax[1].set(title="Ranking: AUC per task", ylim=(0.5, 0.9))
    ax[1].legend(fontsize=8)
    on = list(objective)
    ax[2].bar(np.arange(3) - 0.2, [objective[n]["net_margin@10"] for n in on], 0.4, color="#0f766e", label="Net margin@10 ($)")
    ax2 = ax[2].twinx()
    ax2.bar(np.arange(3) + 0.2, [objective[n]["gini_diversity"] for n in on], 0.4, color="#f59e0b", label="Diversity (Gini-Simpson)")
    ax[2].set_xticks(range(3))
    ax[2].set_xticklabels([n.replace(", ", ",\n").replace(" + ", "\n+ ") for n in on], fontsize=8)
    ax[2].set(title="Objective: margin vs diversity (Top Picks)", ylabel="$")
    ax2.set_ylabel("diversity")
    ax2.grid(False)
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(pm.plot("model_comparison.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print(json.dumps(json_clean(res), indent=1))


if __name__ == "__main__":
    main()
