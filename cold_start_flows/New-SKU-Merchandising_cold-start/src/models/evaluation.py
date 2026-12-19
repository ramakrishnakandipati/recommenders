"""Offline cold-start metrics: Recall@K, NDCG@K, linear CKA and simple baselines.

Ground truth: for each user, the K_REL cold SKUs with the highest *latent* affinity are
relevant. Candidates are always the full cold pool (all 300 zero-click SKUs).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

K_REL = 10


@torch.no_grad()
def cold_start_metrics(user_emb: torch.Tensor, cold_emb: torch.Tensor, true_aff: torch.Tensor,
                       ks: Sequence[int] = (10, 20)) -> Dict[str, float]:
    """user_emb (U,D), cold_emb (C,D), true_aff (U,C). Returns Recall@k, NDCG@10 and Precision@10."""
    return score_matrix_metrics(user_emb @ cold_emb.T, true_aff, ks)


@torch.no_grad()
def score_matrix_metrics(scores: torch.Tensor, true_aff: torch.Tensor, ks: Sequence[int] = (10, 20)) -> Dict[str, float]:
    """Recall@k and NDCG@k (binary relevance = top-K_REL latent-affinity cold SKUs) for each k in ks (+10)."""
    scores, true_aff = scores.float(), true_aff.float().to(scores.device)
    rel_idx = true_aff.topk(K_REL, dim=1).indices
    rel = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, rel_idx, True)
    ks = sorted(set(ks) | {10})
    top = scores.topk(max(ks), dim=1).indices
    hit = rel.gather(1, top).float()                                   # (U,maxk)
    disc = 1.0 / torch.log2(torch.arange(2, max(ks) + 2, device=scores.device).float())
    out: Dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = float((hit[:, :k].sum(1) / K_REL).mean())
        dcg = (hit[:, :k] * disc[:k]).sum(1)
        idcg = disc[:min(k, K_REL)].sum()
        out[f"ndcg@{k}"] = float((dcg / idcg).mean())
    return out


@torch.no_grad()
def per_style_recall(scores: torch.Tensor, true_aff: torch.Tensor, user_style: np.ndarray, styles: Sequence[str],
                     k: int = 10) -> Dict[str, float]:
    rel_idx = true_aff.float().topk(K_REL, dim=1).indices
    rel = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, rel_idx.to(scores.device), True)
    top = scores.topk(k, dim=1).indices
    r = (rel.gather(1, top).float().sum(1) / K_REL).cpu().numpy()
    return {s: float(r[user_style == s].mean()) for s in styles if (user_style == s).any()}


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019) between two representations of the same rows."""
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    xty = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(xty / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro") + 1e-12))


def random_baseline(n_users: int, true_aff: torch.Tensor, seed: int = 42) -> Dict[str, float]:
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(true_aff.shape, generator=g)
    return score_matrix_metrics(scores, true_aff)


def category_popularity_baseline(user_cat_share: np.ndarray, cold_cat_idx: np.ndarray, cat_pop: np.ndarray,
                                 true_aff: torch.Tensor) -> Dict[str, float]:
    """Cold SKUs scored by (user's historical category share) x (warm category popularity); no content."""
    s = user_cat_share[:, cold_cat_idx] * cat_pop[cold_cat_idx][None, :]
    # tiny deterministic tie-break so equal-category items are not ordered by index alone
    s = s + 1e-9 * np.random.default_rng(42).random(s.shape)
    return score_matrix_metrics(torch.from_numpy(s), true_aff)
