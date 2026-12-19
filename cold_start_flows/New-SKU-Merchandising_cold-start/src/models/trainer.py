"""GPU AMP training for the Two-Tower and the MMoE ranker.

Leakage controls
  * cold SKUs never appear in interactions, histories, positives or negative pools;
  * model selection uses cold-start Recall@10 on *validation users*; reported numbers use the
    disjoint *test users* (same 300 cold SKUs, different users);
  * interactions are time split (train: day < 150, validation: day >= 150).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from config import settings
from src.data.synthetic_catalog import load_catalog, user_feature_matrix
from src.features.multimodal_encoder import load_features
from src.models.evaluation import (category_popularity_baseline, cold_start_metrics, linear_cka, per_style_recall,
                                   random_baseline, score_matrix_metrics)
from src.models.multitask_ranker import MMoERanker, esmm_loss
from src.models.two_tower import MODALITIES, TwoTower
from src.utils.logger import get_logger, log_training

log = get_logger("trainer")
SPLIT_DAY = 150


# ------------------------------------------------------------------ data context
def build_histories(inter: pd.DataFrame, n_users: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row history of the user's last-n purchases strictly before the row's day (-1 padded),
    plus per-user final history. `inter` must be sorted by (user_id, day)."""
    hist = np.full((len(inter), n), -1, dtype=np.int32)
    final = np.full((n_users, n), -1, dtype=np.int32)
    uid = inter["user_id"].to_numpy()
    day = inter["day"].to_numpy()
    sku = inter["sku_id"].to_numpy()
    purch = inter["purchase"].to_numpy() == 1
    bounds = np.flatnonzero(np.diff(uid)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(uid)]])
    for s, e in zip(starts, ends):
        u = uid[s]
        pm = purch[s:e]
        pd_, pi = day[s:e][pm], sku[s:e][pm]
        cnt = np.searchsorted(pd_, day[s:e], side="left")
        for k in range(n):
            idx = cnt - 1 - k
            valid = idx >= 0
            hist[s:e, k] = np.where(valid, pi[np.clip(idx, 0, None)] if len(pi) else -1, -1)
        m = len(pi)
        last = pi[::-1][:n]
        final[u, :len(last)] = last
    return hist, final


@dataclass
class Context:
    device: str
    catalog: pd.DataFrame
    users: pd.DataFrame
    inter: pd.DataFrame
    hist: np.ndarray
    final_hist: np.ndarray
    feats: Dict[str, torch.Tensor]       # all SKUs, on device (visual/text/tabular)
    user_feats: torch.Tensor
    n_warm: int
    cold_idx: torch.Tensor
    cold_aff: torch.Tensor               # (U, C) on device
    val_users: np.ndarray
    test_users: np.ndarray
    cat_pool: torch.Tensor               # (n_cat, max) warm items by category, padded
    cat_count: torch.Tensor
    item_cat: torch.Tensor


def load_context(device: Optional[str] = None) -> Context:
    device = device or settings.get_device()
    data = load_catalog()
    f = load_features()
    cat = data.catalog
    assert (f["sku_ids"].numpy() == cat["sku_id"].to_numpy()).all() and (cat["sku_id"].to_numpy() == np.arange(len(cat))).all()
    warm_mask = ~cat["is_cold_start"].to_numpy()
    n_warm = int(warm_mask.sum())
    assert warm_mask[:n_warm].all(), "warm SKUs must precede cold SKUs"
    hist, final = build_histories(data.interactions, len(data.users), settings.HISTORY_LEN)
    rng = np.random.default_rng(settings.SEED)
    perm = rng.permutation(len(data.users))
    half = len(perm) // 2
    cats = f["category_idx"]
    n_cat = len(settings.CATEGORIES)
    pools = [torch.nonzero(cats[:n_warm] == c).squeeze(1) for c in range(n_cat)]
    mx = max(len(p) for p in pools)
    pool = torch.zeros(n_cat, mx, dtype=torch.long)
    for c, p in enumerate(pools):
        pool[c, :len(p)] = p
    return Context(
        device=device, catalog=cat, users=data.users, inter=data.interactions, hist=hist, final_hist=final,
        feats={k: f[k].to(device) for k in ("visual", "text", "tabular")},
        user_feats=torch.from_numpy(user_feature_matrix(data.users)).to(device), n_warm=n_warm,
        cold_idx=torch.arange(n_warm, len(cat), device=device),
        cold_aff=torch.from_numpy(data.cold_affinity).to(device),
        val_users=np.sort(perm[:half]), test_users=np.sort(perm[half:]),
        cat_pool=pool.to(device), cat_count=torch.tensor([len(p) for p in pools], device=device),
        item_cat=cats.to(device))


# ------------------------------------------------------------------ dataloader
class BatchDataset(Dataset):
    """Returns whole pre-built mini-batches so DataLoader workers only slice arrays."""

    def __init__(self, uid: np.ndarray, pos: np.ndarray, hist: np.ndarray, batch_size: int, perm: torch.Tensor) -> None:
        self.uid, self.pos, self.hist, self.bs = uid, pos, hist, batch_size
        self.perm = perm        # shared-memory tensor: updated in place each epoch, visible to persistent workers

    def __len__(self) -> int:
        return len(self.perm) // self.bs          # drop last partial batch

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, ...]:
        ix = self.perm[i * self.bs:(i + 1) * self.bs].numpy()
        return (torch.from_numpy(self.uid[ix]).long(), torch.from_numpy(self.pos[ix]).long(),
                torch.from_numpy(self.hist[ix]).long())


def _autocast(device: str):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda")


# ------------------------------------------------------------------ two-tower
@dataclass
class TowerResult:
    model: TwoTower
    best_epoch: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    val_metrics: Dict[str, float] = field(default_factory=dict)
    test_metrics: Dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def embed_all(model: TwoTower, ctx: Context) -> Tuple[torch.Tensor, torch.Tensor]:
    """(E_all items (n_sku, D), U_all users with final history (n_users, D)). Eval mode, AMP."""
    model.eval()
    with _autocast(ctx.device):
        E = model.encode_items(ctx.feats["visual"], ctx.feats["text"], ctx.feats["tabular"])
        fh = torch.from_numpy(ctx.final_hist).long().to(ctx.device)
        U = torch.cat([model.encode_users(ctx.user_feats[i:i + 1024], fh[i:i + 1024], E)
                       for i in range(0, ctx.user_feats.shape[0], 1024)])
    return E.float(), U.float()


def eval_cold(model: TwoTower, ctx: Context, users: np.ndarray) -> Dict[str, float]:
    E, U = embed_all(model, ctx)
    ux = torch.from_numpy(users).to(ctx.device)
    return cold_start_metrics(U[ux], E[ctx.cold_idx], ctx.cold_aff[ux])


def train_two_tower(ctx: Context, modalities: Sequence[str] = MODALITIES, epochs: int = 20, batch_size: int = 512,
                    lr: float = 1.5e-3, n_hard: int = 4, num_workers: int = 4, save: bool = True,
                    tag: str = "full", log_every_epoch: bool = True) -> TowerResult:
    settings.seed_everything()
    dev = ctx.device
    model = TwoTower(user_dim=ctx.user_feats.shape[1], tab_dim=ctx.feats["tabular"].shape[1],
                     modalities=modalities).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    inter = ctx.inter
    m = ((inter["click"].to_numpy() == 1) & (inter["day"].to_numpy() < SPLIT_DAY))
    uid, pos, hist = (inter["user_id"].to_numpy()[m], inter["sku_id"].to_numpy()[m], ctx.hist[m])
    assert pos.max() < ctx.n_warm, "cold SKU leaked into training positives"
    steps_per_epoch = len(uid) // batch_size
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps_per_epoch) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    warm = slice(0, ctx.n_warm)
    best, best_state, best_ep, hist_log = -1.0, None, -1, []
    g = np.random.default_rng(settings.SEED)
    perm = torch.arange(len(uid)).share_memory_()
    ds = BatchDataset(uid, pos, hist, batch_size, perm)
    dl = DataLoader(ds, batch_size=None, shuffle=False, num_workers=num_workers, pin_memory=dev == "cuda",
                    persistent_workers=num_workers > 0)

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm.copy_(torch.from_numpy(g.permutation(len(uid))))
        tot, nb = 0.0, 0
        for b_uid, b_pos, b_hist in dl:
            b_uid, b_pos, b_hist = (x.to(dev, non_blocking=True) for x in (b_uid, b_pos, b_hist))
            with _autocast(dev):
                E = model.encode_items(ctx.feats["visual"][warm], ctx.feats["text"][warm], ctx.feats["tabular"][warm])
                u = model.encode_users(ctx.user_feats[b_uid], b_hist, E)
                # category-matched hard negatives
                c = ctx.item_cat[b_pos]
                ridx = (torch.rand(len(b_pos), n_hard, device=dev) * ctx.cat_count[c][:, None]).long()
                hard_ids = ctx.cat_pool[c[:, None], ridx]
                loss = TwoTower.symmetric_infonce(u.float(), E[b_pos].float(), E[hard_ids].float(), b_pos, hard_ids,
                                                  model.logit_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, np.log(100))
            tot += float(loss.detach())
            nb += 1
        val = eval_cold(model, ctx, ctx.val_users)
        rec = {"tag": tag, "epoch": ep, "train_loss": tot / max(nb, 1), "lr": opt.param_groups[0]["lr"],
               "temperature": float(1 / model.logit_scale.exp()), "val_recall@10": val["recall@10"],
               "val_recall@20": val["recall@20"], "val_ndcg@10": val["ndcg@10"], "epoch_s": time.time() - t0}
        hist_log.append(rec)
        if log_every_epoch:
            log_training(rec)
            log.info("[%s] epoch %02d loss %.4f cold R@10 %.4f R@20 %.4f NDCG@10 %.4f (%.1fs)", tag, ep,
                     rec["train_loss"], val["recall@10"], val["recall@20"], val["ndcg@10"], rec["epoch_s"])
        if val["recall@10"] > best:
            best, best_ep = val["recall@10"], ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = TowerResult(model=model, best_epoch=best_ep, history=hist_log,
                      val_metrics=eval_cold(model, ctx, ctx.val_users),
                      test_metrics=eval_cold(model, ctx, ctx.test_users))
    if save:
        torch.save({"state_dict": best_state, "config": model.config, "best_epoch": best_ep,
                    "val_metrics": res.val_metrics, "test_metrics": res.test_metrics}, settings.F_TWO_TOWER)
        log.info("Saved %s (best epoch %d)", settings.F_TWO_TOWER, best_ep)
    return res


def load_two_tower(ctx_or_dim: Any, device: Optional[str] = None) -> TwoTower:
    device = device or settings.get_device()
    ck = torch.load(settings.F_TWO_TOWER, map_location=device, weights_only=False)
    m = TwoTower(**ck["config"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def run_ablation(ctx: Context, epochs: int = 10, num_workers: int = 4) -> Dict[str, Dict[str, float]]:
    variants = {"visual_only": ("visual",), "text_only": ("text",), "tabular_only": ("tabular",),
                "visual+text": ("visual", "text")}
    out = {}
    for name, mods in variants.items():
        r = train_two_tower(ctx, modalities=mods, epochs=epochs, num_workers=num_workers, save=False, tag=f"abl_{name}",
                            log_every_epoch=False)
        out[name] = r.test_metrics
        log.info("Ablation %-13s test R@10 %.4f R@20 %.4f NDCG@10 %.4f", name, *(r.test_metrics[k] for k in ("recall@10", "recall@20", "ndcg@10")))
    return out


# ------------------------------------------------------------------ baselines
def compute_baselines(ctx: Context, users: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Content-free baselines on the same cold pool: random, and category popularity x user category share."""
    cidx = ctx.item_cat.cpu().numpy()
    n_cat = len(settings.CATEGORIES)
    clicks = ctx.inter[ctx.inter["click"] == 1]
    share = np.zeros((len(ctx.users), n_cat))
    np.add.at(share, (clicks["user_id"].to_numpy(), cidx[clicks["sku_id"].to_numpy()]), 1)
    share = share / np.maximum(share.sum(1, keepdims=True), 1)
    cat_clicks = np.bincount(cidx[clicks["sku_id"].to_numpy()], minlength=n_cat).astype(float)
    cat_pop = cat_clicks / np.maximum(np.bincount(cidx[:ctx.n_warm], minlength=n_cat), 1)
    aff = ctx.cold_aff.cpu()[users]
    cold_cat = cidx[ctx.n_warm:]
    return {"random": random_baseline(len(users), aff),
            "category_popularity": category_popularity_baseline(share[users], cold_cat, cat_pop, aff)}


# ------------------------------------------------------------------ ranker
def train_ranker(ctx: Context, tower: TwoTower, epochs: int = 8, batch_size: int = 4096, lr: float = 2e-3,
                 save: bool = True) -> Dict[str, Any]:
    """Train the MMoE (pCTR, pCVR) on frozen Two-Tower features; time-split validation AUCs."""
    settings.seed_everything()
    dev = ctx.device
    tower.eval()
    E, _ = embed_all(tower, ctx)
    inter = ctx.inter
    n = len(inter)
    hist = torch.from_numpy(ctx.hist).long().to(dev)
    uid = torch.from_numpy(inter["user_id"].to_numpy()).long().to(dev)
    sku = torch.from_numpy(inter["sku_id"].to_numpy()).long().to(dev)
    click = torch.from_numpy(inter["click"].to_numpy()).float().to(dev)
    buy = torch.from_numpy(inter["purchase"].to_numpy()).float().to(dev)
    with torch.no_grad(), _autocast(dev):
        U = torch.cat([tower.encode_users(ctx.user_feats[uid[i:i + 8192]], hist[i:i + 8192], E)
                       for i in range(0, n, 8192)]).float()
    tab = ctx.feats["tabular"]
    X = torch.cat([MMoERanker.build_input(U[i:i + 65536], E[sku[i:i + 65536]], tab[sku[i:i + 65536]])
                   for i in range(0, n, 65536)])
    day = torch.from_numpy(inter["day"].to_numpy()).to(dev)
    tr = torch.nonzero(day < SPLIT_DAY).squeeze(1)
    va = torch.nonzero(day >= SPLIT_DAY).squeeze(1)
    model = MMoERanker(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, hist_log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot, nb = 0.0, 0
        for i in range(0, len(perm), batch_size):
            ix = perm[i:i + batch_size]
            with _autocast(dev):
                c_l, v_l = model(X[ix])
            loss = esmm_loss(c_l, v_l, click[ix], buy[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        model.eval()
        with torch.no_grad(), _autocast(dev):
            c_l, v_l = model(X[va])
        yc, yb = click[va].cpu().numpy(), buy[va].cpu().numpy()
        auc_ctr = roc_auc_score(yc, c_l.float().cpu().numpy())
        clicked = yc == 1
        auc_cvr = roc_auc_score(yb[clicked], v_l.float().cpu().numpy()[clicked])
        rec = {"tag": "ranker", "epoch": ep, "train_loss": tot / nb, "val_auc_ctr": auc_ctr, "val_auc_cvr": auc_cvr}
        hist_log.append(rec)
        log_training(rec)
        log.info("[ranker] epoch %d loss %.4f AUC ctr %.4f cvr %.4f", ep, rec["train_loss"], auc_ctr, auc_cvr)
        if auc_ctr + auc_cvr > best:
            best = auc_ctr + auc_cvr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    best_rec = max(hist_log, key=lambda r: r["val_auc_ctr"] + r["val_auc_cvr"])
    if save:
        torch.save({"state_dict": best_state, "config": model.config, "val_auc_ctr": best_rec["val_auc_ctr"],
                    "val_auc_cvr": best_rec["val_auc_cvr"]}, settings.F_RANKER)
    return {"model": model, "history": hist_log, "val_auc_ctr": best_rec["val_auc_ctr"],
            "val_auc_cvr": best_rec["val_auc_cvr"]}


def load_ranker(device: Optional[str] = None) -> MMoERanker:
    device = device or settings.get_device()
    ck = torch.load(settings.F_RANKER, map_location=device, weights_only=False)
    m = MMoERanker(**ck["config"]).to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def write_model_config(extra: Dict[str, Any]) -> None:
    cfg = {"embed_dim": settings.EMBED_DIM, "history_len": settings.HISTORY_LEN, "seed": settings.SEED,
           "clip": f"{settings.CLIP_MODEL}/{settings.CLIP_PRETRAINED}", "text_model": settings.TEXT_MODEL,
           "torch": torch.__version__, "device": settings.get_device(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "amp_dtype": "bfloat16" if torch.cuda.is_available() else None,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    settings.F_MODEL_CONFIG.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
