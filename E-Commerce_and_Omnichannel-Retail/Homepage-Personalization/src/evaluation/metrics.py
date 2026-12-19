"""Offline evaluation: retrieval recall, task AUC/GAUC, NDCG@10, diversity, margin and latency."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src.data.dataset import EventDataset, make_loader, to_device
from src.models.mmoe import TASKS, build_rank_matrix, cross_features, rank_inputs, task_targets
from src.ranking.reranker import Objective, business_score
from src.utils.logger import JsonlLogger

log = logging.getLogger("omni.eval")
KS = (50, 200, 500)


def json_clean(o: Any) -> Any:
    """Recursively convert NaN/inf floats to None so the output is strict JSON."""
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def gini_simpson(cats: List[int]) -> float:
    """Gini-Simpson diversity ``1 - sum p_c^2`` of category labels in one list."""
    if not cats:
        return 0.0
    p = np.bincount(cats) / len(cats)
    return float(1.0 - (p ** 2).sum())


def exposure_gini(counts: np.ndarray) -> float:
    """Gini coefficient of item exposure (0 = perfectly even)."""
    x = np.sort(counts.astype(np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def gauc(users: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    """Impression-weighted per-user AUC (users lacking both classes are skipped)."""
    df = pd.DataFrame({"u": users, "y": y, "s": s})
    num, den = 0.0, 0
    for _, g in df.groupby("u"):
        if 0 < g.y.sum() < len(g):
            num += roc_auc_score(g.y, g.s) * len(g)
            den += len(g)
    return float(num / den) if den else float("nan")


@torch.no_grad()
def retrieval_recall(eng: Any) -> Dict[str, float]:
    """Recall@K of the clicked test item via the ANN index; overall, warm and cold-start."""
    ds = EventDataset(eng.data, 2, positives_only=True)
    ranks, items = [], []
    for b in make_loader(ds, 4096, False):
        b = to_device(b, eng.device)
        u = eng.tt.encode_users(eng.fs, b["user"], b["hist"], b["dev"], b["tod"], b["chan"])
        _, ids = eng.index.search(u, max(KS))
        match = ids == b["item"].unsqueeze(1)
        r = torch.where(match.any(1), match.float().argmax(1), torch.full_like(b["item"], 10 ** 6))
        ranks.append(r.cpu())
        items.append(b["item"].cpu())
    ranks, items = torch.cat(ranks).numpy(), torch.cat(items).numpy()
    cold = eng.data["item"]["is_new"][items]
    n_items = eng.dims["n_items"]
    out: Dict[str, float] = {"n_test_positives": int(len(ranks)), "n_cold_positives": int(cold.sum())}
    for k in KS:
        out[f"recall@{k}"] = float((ranks < k).mean())
        out[f"warm_recall@{k}"] = float((ranks[~cold] < k).mean())
        out[f"cold_start_recall@{k}"] = float((ranks[cold] < k).mean()) if cold.any() else float("nan")
        out[f"random_recall@{k}"] = k / n_items
    return out


@torch.no_grad()
def ranking_metrics(eng: Any) -> Dict[str, Any]:
    """Task AUC / logloss / GAUC on test rows plus the gate matrix."""
    ds = EventDataset(eng.data, 2)
    X, Y, U = build_rank_matrix(eng.tt, eng.fs, ds, eng.device)
    logits, gates = eng.mmoe(X, return_gates=True)
    P = torch.sigmoid(logits).cpu().numpy()
    y, m = task_targets(Y)
    y, m, U = y.cpu().numpy(), m.cpu().numpy() > 0, U.cpu().numpy()
    rows, per_task = [], {}
    for t, name in enumerate(TASKS):
        yt, st = y[m[:, t], t], P[m[:, t], t]
        auc = float(roc_auc_score(yt, st))
        g = gauc(U[m[:, t]], yt, st) if name in ("pCTR", "pATC", "pCVR", "pRetention") else float("nan")
        rows.append(dict(task=name, auc=auc, gauc=g, logloss=float(log_loss(yt, st, labels=[0, 1])),
                         base_rate=float(yt.mean()), n=int(len(yt))))
        per_task[name] = auc
    return {"rows": rows, "auc": per_task, "gates": gates.mean(0).cpu().numpy(), "P": P, "Y": y, "M": m}


def _eval_sessions(eng: Any, n: int, seed: int = 0) -> List[Dict[str, Any]]:
    """Sample distinct test-event users with their real session context."""
    ev, sp = eng.data["events"], eng.data["split"]
    rows = np.where(sp == 2)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    seen, out = set(), []
    for r in rows:
        u = int(ev["user"][r])
        if u in seen:
            continue
        seen.add(u)
        out.append(dict(user=u, session=[int(h) - 1 for h in ev["hist"][r] if h > 0],
                        store=int(eng.data["user"]["store"][u]),
                        context=dict(device=int(ev["device"][r]), tod=int(ev["tod"][r]), channel=int(ev["chan"][r]))))
        if len(out) >= n:
            break
    return out


def slate_stats(eng: Any, reqs: List[Dict[str, Any]], obj: Objective, mmr: bool = True,
                carousel: str = "top_picks", k: int = 10) -> Dict[str, float]:
    """Mean Gini-Simpson diversity, expected net margin@k and coverage for one carousel over requests."""
    gs, nm, shown = [], [], []
    for r in reqs:
        out = eng.recommend(r["user"], r["store"], False, r["session"], obj, mmr, r["context"], with_gates=False)
        items = next(c for c in out["carousels"] if c["id"] == carousel)["items"][:k]
        gs.append(gini_simpson([i["category_id"] for i in items]))
        nm.append(sum(i["probs"]["pCVR"] * i["margin"] * i["price"] * (1 - i["probs"]["pReturn"]) for i in items))
        shown += [i["item_id"] for i in items]
    return {"gini_diversity": float(np.mean(gs)), "net_margin@10": float(np.mean(nm)),
            "n_unique_items": len(set(shown))}


@torch.no_grad()
def ndcg_at_10(eng: Any, n_events: int = 600) -> Dict[str, float]:
    """NDCG@10 of the clicked item after retrieval + MMoE, ranked by pCTR and by the business score."""
    ev, sp = eng.data["events"], eng.data["split"]
    rows = np.where((sp == 2) & (ev["click"] > 0))[0][:n_events]
    gains = {"pctr": [], "business": []}
    obj = eng.objective
    for i in range(0, len(rows), 50):
        r = rows[i:i + 50]
        t = lambda a: torch.as_tensor(a[r], device=eng.device).long()  # noqa: E731
        user, hist, tgt = t(ev["user"]), t(ev["hist"]), t(ev["item"])
        u = eng.tt.encode_users(eng.fs, user, hist, t(ev["device"]), t(ev["tod"]), t(ev["chan"]))
        _, ids = eng.index.search(u, 500)
        B, N = ids.shape
        flat = ids.reshape(-1)
        ur, hr, usr = u.repeat_interleave(N, 0), hist.repeat_interleave(N, 0), user.repeat_interleave(N)
        x = rank_inputs(ur, eng.item_emb[flat], cross_features(eng.fs, usr, flat, hr))
        probs = torch.sigmoid(eng.mmoe(x))
        scores = {"pctr": probs[:, 0].view(B, N),
                  "business": business_score(probs, eng.fs.item_margin[flat], eng.fs.item_price[flat], obj,
                                             eng.ref_price).view(B, N)}
        for name, sc in scores.items():
            order = ids.gather(1, sc.argsort(1, descending=True))
            match = order == tgt.unsqueeze(1)
            pos = torch.where(match.any(1), match.float().argmax(1), torch.full((B,), 10 ** 6, device=eng.device))
            g = torch.where(pos < 10, 1.0 / torch.log2(pos.float() + 2.0), torch.zeros_like(pos, dtype=torch.float32))
            gains[name].append(g.cpu())
    return {k: float(torch.cat(v).mean()) for k, v in gains.items()}


def latency_benchmark(eng: Any, n: int, audit: JsonlLogger) -> pd.DataFrame:
    """Time ``n`` end-to-end requests; returns the per-request stage latencies."""
    reqs = _eval_sessions(eng, n, seed=1)
    reqs = (reqs * (n // len(reqs) + 1))[:n]
    rows = []
    for r in reqs:
        out = eng.recommend(r["user"], r["store"], False, r["session"], context=r["context"], with_gates=False)
        rows.append(out["latency_ms"])
    df = pd.DataFrame(rows)
    audit.write({"stage": "latency", "n": n, "p50": float(df.total.quantile(.5)), "p99": float(df.total.quantile(.99))})
    return df


def run_offline_eval(eng: Any, pm: Any, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compute and persist every offline metric under ``outputs/metrics``."""
    audit = JsonlLogger(pm.log("eval_audit.jsonl"))
    summary: Dict[str, Any] = {"retrieval_backend": eng.index.backend}
    summary["retrieval"] = retrieval_recall(eng)
    log.info("Retrieval: %s", {k: round(v, 4) for k, v in summary["retrieval"].items() if "recall" in k})
    rk = ranking_metrics(eng)
    pd.DataFrame(rk["rows"]).to_csv(pm.metric("task_metrics.csv"), index=False)
    summary["task_auc"] = rk["auc"]
    summary["gauc"] = {r["task"]: r["gauc"] for r in rk["rows"]}
    nd = ndcg_at_10(eng)
    summary["ndcg@10"] = nd["pctr"]
    summary["ndcg@10_business_score"] = nd["business"]
    pd.DataFrame(rk["gates"], index=TASKS, columns=[f"expert_{i}" for i in range(rk["gates"].shape[1])]) \
        .to_csv(pm.metric("expert_gate_matrix.csv"))

    reqs = _eval_sessions(eng, 300)
    base = slate_stats(eng, reqs, eng.objective)
    all_ids = []
    for r in reqs:
        out = eng.recommend(r["user"], r["store"], False, r["session"], context=r["context"], with_gates=False)
        all_ids += [i["item_id"] for c in out["carousels"] for i in c["items"]]
    counts = np.bincount(all_ids, minlength=eng.dims["n_items"])
    summary["homepage"] = {**base, "catalog_coverage": float((counts > 0).mean()),
                           "exposure_gini": exposure_gini(counts), "n_requests": len(reqs)}
    sweep = []
    for lam in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        s = slate_stats(eng, reqs[:150], eng.objective.update({"mmr_lambda": lam}), mmr=True)
        sweep.append(dict(mmr_lambda=lam, **s))
    pd.DataFrame(sweep).to_csv(pm.metric("mmr_sweep.csv"), index=False)
    summary["mmr_sweep"] = sweep

    lat = latency_benchmark(eng, 500, audit)
    lat.to_csv(pm.metric("latency_raw.csv"), index=False)
    bench = {c: {"p50": float(lat[c].quantile(.5)), "p95": float(lat[c].quantile(.95)),
                 "p99": float(lat[c].quantile(.99)), "mean": float(lat[c].mean())} for c in lat.columns}
    bench["n_requests"] = len(lat)
    bench["budget_ms"] = cfg["api"]["latency_budget_ms"]
    bench["pct_under_budget"] = float((lat.total < cfg["api"]["latency_budget_ms"]).mean())
    with open(pm.metric("latency_benchmarks.json"), "w") as f:
        json.dump(json_clean(bench), f, indent=2)
    summary["latency_ms"] = {k: bench["total"][k] for k in ("p50", "p95", "p99")}
    with open(pm.metric("offline_eval_summary.json"), "w") as f:
        json.dump(json_clean(summary), f, indent=2, default=float)
    audit.write({"stage": "summary", **{k: v for k, v in summary.items() if k in ("ndcg@10",)}})
    log.info("Eval summary written. NDCG@10=%.4f latency p50/p95/p99=%s", summary["ndcg@10"], summary["latency_ms"])
    return summary
