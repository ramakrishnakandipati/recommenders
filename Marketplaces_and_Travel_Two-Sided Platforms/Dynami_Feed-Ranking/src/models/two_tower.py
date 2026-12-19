"""Stage 1: geo/availability filter + GPU two-tower retrieval + FAISS(-GPU) index."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.feature_store import STAY_CATS, FeatureStore
from src.utils.device import amp_ctx, get_device, make_scaler, maybe_compile

log = logging.getLogger("two_tower")


class Tower(nn.Module):
    """Categorical embeddings (+ optional id embedding with dropout) + numerics -> L2-normalised vector."""

    def __init__(self, cat_card: Sequence[int], n_num: int, out_dim: int, emb: int = 12, id_dropout: float = 0.3) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, 16 if i == len(cat_card) - 1 else emb) for i, c in enumerate(cat_card)])
        d = sum(e.embedding_dim for e in self.embs) + n_num
        self.mlp = nn.Sequential(nn.Linear(d, 192), nn.ReLU(), nn.Linear(192, 128), nn.ReLU(), nn.Linear(128, out_dim))
        self.id_dropout = id_dropout

    def forward(self, num: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        parts = [e(cat[:, i]) for i, e in enumerate(self.embs)]
        if self.training and self.id_dropout > 0:  # cold-start robustness: randomly hide the id embedding
            keep = (torch.rand(cat.shape[0], 1, device=cat.device) > self.id_dropout).float()
            parts[-1] = parts[-1] * keep
        return F.normalize(self.mlp(torch.cat(parts + [num], 1)), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_listings: int, n_user_num: int, n_list_num: int, dim: int = 64) -> None:
        super().__init__()
        self.user = Tower([3, 6, 6, 4, n_users], n_user_num, dim)
        self.item = Tower([6, 4, 3, n_listings], n_list_num, dim)
        self.log_temp = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.dim = dim

    def forward(self, un, uc, ln, lc):
        return self.user(un, uc), self.item(ln, lc)


def info_nce(u: torch.Tensor, v: torch.Tensor, log_temp: torch.Tensor, item_ids: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """In-batch sampled softmax with logQ correction; duplicate items in the batch are masked as false negatives."""
    logits = (u @ v.T) * log_temp.exp().clamp(max=100) - log_q[None, :]
    same = item_ids[:, None] == item_ids[None, :]
    logits = logits.masked_fill(same & ~torch.eye(len(u), dtype=torch.bool, device=u.device), -1e4)
    tgt = torch.arange(len(u), device=u.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def train_two_tower(fs: FeatureStore, imps, cfg, device: Optional[torch.device] = None, train_mask: Optional[np.ndarray] = None) -> Tuple[TwoTower, Dict[str, List[float]]]:
    device = device or get_device()
    pos = imps[(imps["click"] == 1) & (train_mask if train_mask is not None else True)]
    u, l = pos["user_id"].to_numpy(), pos["listing_id"].to_numpy()
    un, uc = fs.user_tower_inputs(u, pos["hour"].to_numpy(), pos["lead_days"].to_numpy(), pos["weekend"].to_numpy())
    ln, lc = fs.listing_tower_inputs(l)
    freq = np.bincount(l, minlength=len(fs.L)).astype(np.float32) + 1.0
    log_q = torch.tensor(np.log(freq / freq.sum()), device=device)
    ds = TensorDataset(*(torch.from_numpy(a) for a in (un, uc, ln, lc, l)))
    metro_of = fs.L["metro_idx"].to_numpy()[l]
    bs, rng = cfg.retrieval.batch_size, np.random.default_rng(cfg.seed)

    class MetroBatches:
        """Metro-homogeneous batches so in-batch negatives are same-metro (hard) rather than trivially cross-metro."""
        def __len__(self) -> int:
            return sum(int((metro_of == m).sum()) // bs for m in range(4))

        def __iter__(self):
            out = []
            for m in range(4):
                ix = rng.permutation(np.nonzero(metro_of == m)[0])
                out += [ix[i:i + bs].tolist() for i in range(0, len(ix) - bs + 1, bs)]
            for j in rng.permutation(len(out)):
                yield out[j]

    dl = DataLoader(ds, batch_sampler=MetroBatches(), pin_memory=device.type == "cuda")
    model = TwoTower(len(fs.U), len(fs.L), un.shape[1], ln.shape[1], cfg.retrieval.emb_dim).to(device)
    fwd = maybe_compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.retrieval.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.retrieval.lr, total_steps=cfg.retrieval.epochs * len(dl))
    scaler, hist = make_scaler(device), {"loss": []}
    for ep in range(cfg.retrieval.epochs):
        model.train(); tot = 0.0
        for un_, uc_, ln_, lc_, ids in dl:
            un_, uc_, ln_, lc_, ids = (t.to(device, non_blocking=True) for t in (un_, uc_, ln_, lc_, ids))
            with amp_ctx(device):
                eu, ev = fwd(un_, uc_, ln_, lc_)
            loss = info_nce(eu.float(), ev.float(), model.log_temp, ids, log_q[ids])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        hist["loss"].append(tot / max(1, len(dl)))
        log.info("two-tower epoch %d loss %.4f", ep + 1, hist["loss"][-1])
    return model.eval(), hist


@torch.no_grad()
def embed_listings(model: TwoTower, fs: FeatureStore, device: torch.device, supply=None) -> np.ndarray:
    ln, lc = fs.listing_tower_inputs(np.arange(len(fs.L)), supply)
    return model.item(torch.from_numpy(ln).to(device), torch.from_numpy(lc).to(device)).float().cpu().numpy()


@torch.no_grad()
def embed_users(model: TwoTower, fs: FeatureStore, device: torch.device, u, hour, lead, wk) -> torch.Tensor:
    un, uc = fs.user_tower_inputs(np.asarray(u), hour, lead, wk)
    return model.user(torch.from_numpy(un).to(device), torch.from_numpy(uc).to(device)).float()


# ---------------------------------------------------------------------------
class GeoFilter:
    """Hard filter: stays by metro destination, delivery/dining by H3 k-ring around the current cell; inventory > 0."""

    def __init__(self, fs: FeatureStore, device: torch.device) -> None:
        L = fs.L
        self.device = device
        self.cell_int = torch.tensor([h3.str_to_int(c) for c in L["h3"]], dtype=torch.int64, device=device)
        self.metro = torch.tensor(L["metro_idx"].to_numpy(), device=device)
        self.is_stay = torch.tensor(np.isin(L["cat_idx"].to_numpy(), list(STAY_CATS)), device=device)

    def mask(self, metro_idx: int, cell: str, k: int, inventory: np.ndarray, category_filter: Optional[Sequence[int]] = None, cat_idx: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, Dict[str, int]]:
        disk = torch.tensor([h3.str_to_int(c) for c in h3.grid_disk(cell, k)], dtype=torch.int64, device=self.device)
        in_metro = self.metro == metro_idx
        near = torch.isin(self.cell_int, disk)
        geo = in_metro & (self.is_stay | near)
        avail = geo & (torch.as_tensor(inventory, device=self.device) > 0)
        return avail, {"all": int(len(self.metro)), "after_geo": int(geo.sum()), "after_availability": int(avail.sum())}


# ---------------------------------------------------------------------------
class VectorIndex:
    """Inner-product ANN index. Backends: faiss-gpu -> faiss-cpu -> torch-gpu exact. Supports pre-filtering by allowed ids."""

    def __init__(self, backend_pref: str = "auto") -> None:
        self.backend, self._gpu_res, self._index, self._t = "none", None, None, None
        self.pref = backend_pref
        self.device = get_device()

    def build(self, emb: np.ndarray) -> "VectorIndex":
        emb = np.ascontiguousarray(emb.astype(np.float32))
        self.n, self.dim = emb.shape
        try:
            if self.pref == "torch":
                raise ImportError("torch backend requested")
            import faiss

            cpu = faiss.IndexFlatIP(self.dim); cpu.add(emb)
            if hasattr(faiss, "StandardGpuResources") and torch.cuda.is_available() and self.pref in ("auto", "faiss-gpu"):
                self._gpu_res = faiss.StandardGpuResources()
                self._index = faiss.index_cpu_to_gpu(self._gpu_res, 0, cpu)
                self.backend = "faiss-gpu"
            else:
                self._index, self.backend = cpu, "faiss-cpu"
            self._cpu_ref = cpu
        except Exception as e:
            log.info("FAISS unavailable (%s) -> torch exact index", e)
            self._t, self.backend = torch.from_numpy(emb).to(self.device), "torch-gpu" if self.device.type == "cuda" else "torch-cpu"
        log.info("vector index backend=%s n=%d", self.backend, self.n)
        return self

    def search(self, q: torch.Tensor | np.ndarray, k: int, allowed: Optional[torch.Tensor] = None) -> Tuple[np.ndarray, np.ndarray]:
        """q: [B, D]; allowed: bool mask over items (pre-filter). Returns (scores, ids) of shape [B, k] (ids -1 where exhausted)."""
        if self._t is not None:
            qt = torch.as_tensor(q, device=self._t.device).float()
            s = qt @ self._t.T
            if allowed is not None:
                s = s.masked_fill(~allowed.to(s.device)[None, :], -1e9)
            kk = min(k, self.n)
            sc, ix = torch.topk(s, kk, dim=1)
            ix = ix.masked_fill(sc < -1e8, -1)
            return sc.cpu().numpy(), ix.cpu().numpy()
        import faiss

        qn = np.ascontiguousarray((q.detach().float().cpu().numpy() if isinstance(q, torch.Tensor) else q).astype(np.float32))
        if allowed is None:
            return self._index.search(qn, min(k, self.n))
        ids = np.nonzero(allowed.cpu().numpy())[0].astype(np.int64)
        if self.backend == "faiss-cpu":
            params = faiss.SearchParametersIVF() if False else faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(ids)
            return self._index.search(qn, min(k, self.n), params=params)
        sc, ix = self._index.search(qn, self.n)  # GPU flat has no selector support: exhaustive search then pre-filter
        keep = np.isin(ix, ids)
        out_s, out_i = np.full((len(qn), k), -1e9, np.float32), np.full((len(qn), k), -1, np.int64)
        for r in range(len(qn)):
            kk = min(k, int(keep[r].sum()))
            out_s[r, :kk], out_i[r, :kk] = sc[r][keep[r]][:kk], ix[r][keep[r]][:kk]
        return out_s, out_i

    def save(self, path: Path) -> None:
        emb = self._t.cpu().numpy() if self._t is not None else self._cpu_ref.reconstruct_n(0, self.n)
        np.save(path.with_suffix(".emb.npy"), emb)
        try:
            import faiss
            if self._t is None:
                faiss.write_index(self._cpu_ref, str(path))
        except Exception:
            pass
        path.with_suffix(".json").write_text(json.dumps({"backend": self.backend, "n": self.n, "dim": self.dim}))

    @classmethod
    def load(cls, path: Path, pref: str = "auto") -> "VectorIndex":
        return cls(pref).build(np.load(path.with_suffix(".emb.npy")))


def benchmark_latency(index: VectorIndex, queries: torch.Tensor, k: int = 200, allowed: Optional[torch.Tensor] = None, n: int = 200) -> Dict[str, float]:
    for i in range(20):
        index.search(queries[i % len(queries)][None], k, allowed)
    ts = []
    for i in range(n):
        t = time.perf_counter(); index.search(queries[i % len(queries)][None], k, allowed)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return {"backend": index.backend, "k": k, "p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)), "p99_ms": float(np.percentile(ts, 99)), "n": n}
