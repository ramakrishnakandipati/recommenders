"""Visual "Complete the Look" compatibility: frozen ResNet50 features + dual-projection InfoNCE head + FAISS."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.utils.device import autocast, get_logger, make_scaler

log = get_logger("visual")


def make_faiss_index(vectors: np.ndarray, use_gpu: bool = True) -> Any:
    """Inner-product FAISS index; uses GPU resources when the GPU build is present, else faiss-cpu."""
    import faiss
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    if use_gpu and hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
        try:
            return faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
        except Exception as exc:  # pragma: no cover - GPU build only
            log.warning("faiss GPU unavailable (%s); using CPU index", exc)
    return index


def save_faiss(index: Any, path: Path) -> None:
    """Persist a (possibly GPU) index as a CPU index file."""
    import faiss
    if hasattr(faiss, "index_gpu_to_cpu") and "Gpu" in type(index).__name__:  # pragma: no cover
        index = faiss.index_gpu_to_cpu(index)
    faiss.write_index(index, str(path))


def load_backbone(device: torch.device) -> tuple[nn.Module, str]:
    """ResNet50 trunk (ImageNet weights when downloadable, random init otherwise) returning 2048-d pooled features."""
    import torchvision
    name = "resnet50-imagenet"
    try:
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    except Exception as exc:
        log.warning("ImageNet weights unavailable (%s); using random-init ResNet50", exc)
        net = torchvision.models.resnet50(weights=None)
        name = "resnet50-random-init"
    net.fc = nn.Identity()
    return net.to(device).eval(), name


@torch.no_grad()
def extract_features(image_paths: list[str], device: torch.device, batch: int = 64) -> tuple[np.ndarray, str]:
    """Pooled ResNet50 features ``(N, 2048)`` for product images, computed on GPU under autocast."""
    net, name = load_backbone(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for s in range(0, len(image_paths), batch):
        arr = np.stack([np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0 for p in image_paths[s:s + batch]])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
        with autocast(device):
            f = net((x - mean) / std)
        feats.append(f.float().cpu().numpy())
    return np.concatenate(feats), name


class DualProjection(nn.Module):
    """Two MLP heads: ``a`` embeds the anchor (cart) side, ``b`` embeds the complement (candidate) side."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        def mlp() -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        self.a, self.b = mlp(), mlp()

    def forward(self, x: torch.Tensor, side: str) -> torch.Tensor:
        return F.normalize((self.a if side == "a" else self.b)(x), dim=-1)


def cross_category_pairs(baskets: list[list[int]], l3: np.ndarray) -> np.ndarray:
    """All ordered co-purchased item pairs ``(i, j)`` with different ``category_l3`` (positives for InfoNCE)."""
    pairs = [(i, j) for b in baskets for i in b for j in b if i != j and l3[i] != l3[j]]
    return np.array(pairs, np.int64)


def info_nce(za: torch.Tensor, zb: torch.Tensor, pos_item: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE; in-batch entries that are the *same candidate item* as the positive are masked."""
    logits = za @ zb.T / tau
    same = pos_item[:, None] == pos_item[None, :]
    eye = torch.eye(len(za), dtype=torch.bool, device=za.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    tgt = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T.masked_fill(same.T & ~eye, float("-inf")), tgt))


class VisualCompat:
    """Wrapper holding features, the trained head and the two embedding tables."""

    def __init__(self, feats: np.ndarray, head: DualProjection, emb_a: np.ndarray, emb_b: np.ndarray, backbone: str) -> None:
        self.feats, self.head, self.emb_a, self.emb_b, self.backbone = feats, head, emb_a, emb_b, backbone

    @classmethod
    def train(cls, feats: np.ndarray, backbone: str, pairs: np.ndarray, cfg: dict[str, Any], device: torch.device,
              history_path: Path) -> "VisualCompat":
        """Train the dual projection head with AMP on cached backbone features."""
        c = cfg["visual"]
        x = torch.from_numpy(feats).to(device)
        head = DualProjection(feats.shape[1], c["hidden"], c["embed_dim"]).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        scaler = make_scaler(device)
        pt = torch.from_numpy(pairs).to(device)
        hist: list[float] = []
        for ep in range(c["epochs"]):
            head.train()
            perm = torch.randperm(len(pt), device=device)
            tot, nb = 0.0, 0
            for s in range(0, len(pt) - c["batch_size"] + 1, c["batch_size"]):
                bp = pt[perm[s:s + c["batch_size"]]]
                with autocast(device):
                    za, zb = head(x[bp[:, 0]], "a"), head(x[bp[:, 1]], "b")
                loss = info_nce(za.float(), zb.float(), bp[:, 1], c["temperature"])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tot += loss.item(); nb += 1
            hist.append(tot / max(nb, 1))
            if ep % 5 == 0 or ep == c["epochs"] - 1:
                log.info("epoch %02d InfoNCE %.4f", ep + 1, hist[-1])
        history_path.write_text(json.dumps({"loss": hist, "backbone": [backbone]}))
        return cls._finalize(feats, head.eval(), backbone, device)

    @staticmethod
    @torch.no_grad()
    def _embed(feats: np.ndarray, head: DualProjection, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(feats).to(device)
        return head(x, "a").float().cpu().numpy(), head(x, "b").float().cpu().numpy()

    @classmethod
    def _finalize(cls, feats: np.ndarray, head: DualProjection, backbone: str, device: torch.device) -> "VisualCompat":
        a, b = cls._embed(feats, head, device)
        return cls(feats, head, a, b, backbone)

    def save(self, path: Path) -> None:
        torch.save({"head": self.head.state_dict(), "in_dim": self.feats.shape[1], "hidden": self.head.a[1].out_features,
                    "out": self.head.a[3].out_features, "backbone": self.backbone}, path)
        np.save(path.with_suffix(".feats.npy"), self.feats)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "VisualCompat":
        ck = torch.load(path, map_location=device, weights_only=False)
        head = DualProjection(ck["in_dim"], ck["hidden"], ck["out"]).to(device)
        head.load_state_dict(ck["head"])
        feats = np.load(path.with_suffix(".feats.npy"))
        return cls._finalize(feats, head.eval(), ck["backbone"], device)
