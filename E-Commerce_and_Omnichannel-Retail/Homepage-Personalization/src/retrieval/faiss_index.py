"""GPU-accelerated ANN retrieval over item embeddings.

Backends (chosen automatically, reported by ``backend``):
  * ``faiss-gpu``   - ``faiss.StandardGpuResources`` + ``index_cpu_to_all_gpus`` (Linux faiss-gpu builds)
  * ``torch-cuda``  - exact inner-product search via GPU matmul + top-k (when faiss has no GPU support)
  * ``faiss-cpu``   - CPU FAISS (no CUDA at all)
A CPU FAISS index is always persisted so the artifact is portable.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import faiss
import numpy as np
import torch

log = logging.getLogger("omni.retrieval")


class ItemIndex:
    """Inner-product index over L2-normalized item embeddings."""

    def __init__(self, device: torch.device, use_gpu_faiss: bool = True, kind: str = "flat") -> None:
        self.device, self.kind = device, kind
        self.use_gpu_faiss = use_gpu_faiss
        self.backend = "faiss-cpu"
        self.cpu_index: Optional[faiss.Index] = None
        self._gpu_index = None
        self._res = None
        self.emb: Optional[torch.Tensor] = None
        self.size = 0
        self._x: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ build / io
    def build(self, embeddings: np.ndarray) -> "ItemIndex":
        """Build the index from ``[N, d]`` float32 embeddings."""
        x = np.ascontiguousarray(embeddings.astype(np.float32))
        n, d = x.shape
        if self.kind == "ivf" and n >= 1000:
            nlist = int(np.sqrt(n))
            quant = faiss.IndexFlatIP(d)
            idx = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
            idx.train(x)
            idx.nprobe = max(8, nlist // 4)
        else:
            idx = faiss.IndexFlatIP(d)
        idx.add(x)
        self.cpu_index = idx
        self._activate(x)
        return self

    def _activate(self, x: np.ndarray) -> None:
        self.size = x.shape[0]
        self._x = x
        if self.device.type == "cuda" and self.use_gpu_faiss and hasattr(faiss, "StandardGpuResources"):
            self._res = faiss.StandardGpuResources()
            self._gpu_index = faiss.index_cpu_to_all_gpus(self.cpu_index)
            self.backend = "faiss-gpu"
        elif self.device.type == "cuda":
            self.emb = torch.as_tensor(x, device=self.device)
            self.backend = "torch-cuda"
        else:
            self.backend = "faiss-cpu"
        log.info("ItemIndex ready: %d vectors, backend=%s", self.size, self.backend)

    def save(self, index_path: Path, emb_path: Optional[Path] = None) -> None:
        """Persist the CPU FAISS index (and optionally the raw embeddings as .npy)."""
        faiss.write_index(self.cpu_index, str(index_path))
        if emb_path is not None:
            np.save(emb_path, self._x)

    @classmethod
    def load(cls, index_path: Path, device: torch.device, use_gpu_faiss: bool = True) -> "ItemIndex":
        """Load a persisted index and move it to the GPU backend."""
        obj = cls(device, use_gpu_faiss)
        obj.cpu_index = faiss.read_index(str(index_path))
        x = obj.cpu_index.reconstruct_n(0, obj.cpu_index.ntotal)  # flat indexes support reconstruct
        obj._activate(x)
        return obj

    # ------------------------------------------------------------------ search
    def search(self, queries: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-k inner-product search. ``queries`` is ``[B, d]``; returns (scores, ids) tensors."""
        k = min(k, self.size)
        if self.backend == "torch-cuda":
            s = queries.float() @ self.emb.T
            return s.topk(k, dim=1)
        q = np.ascontiguousarray(queries.detach().float().cpu().numpy())
        index = self._gpu_index if self.backend == "faiss-gpu" else self.cpu_index
        sc, ids = index.search(q, k)
        return torch.as_tensor(sc, device=queries.device), torch.as_tensor(ids, device=queries.device)
