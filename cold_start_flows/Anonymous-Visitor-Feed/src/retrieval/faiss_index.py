"""Item vector index. FAISS-GPU when available, else torch-CUDA exact inner-product search; FAISS CPU copy is kept for serialization."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Tuple
import faiss
import numpy as np
import torch


class ItemIndex:
    def __init__(self, dim: int, device: torch.device = None, use_ivf: bool = False):
        self.dim = dim
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cpu = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.ids = np.zeros(0, dtype=np.int64)
        self.mat = torch.zeros(0, dim, device=self.device)
        self.faiss_gpu = None
        self.backend = "faiss-cpu"
        if hasattr(faiss, "StandardGpuResources") and self.device.type == "cuda":
            try:
                self.res = faiss.StandardGpuResources(); self.backend = "faiss-gpu"
            except Exception:
                self.res = None
        if self.backend != "faiss-gpu":
            self.backend = "torch-cuda-exact" if self.device.type == "cuda" else "faiss-cpu"

    @property
    def ntotal(self) -> int:
        return int(self.cpu.ntotal)

    def add(self, ids, vecs):
        ids = np.asarray(ids, dtype=np.int64); vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        self.cpu.add_with_ids(vecs, ids)
        self.ids = np.concatenate([self.ids, ids])
        self.mat = torch.cat([self.mat, torch.as_tensor(vecs, device=self.device)], 0)
        if self.backend == "faiss-gpu":
            self.faiss_gpu = faiss.index_cpu_to_gpu(self.res, self.device.index or 0, self.cpu)

    def search(self, q, k: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        q = torch.as_tensor(q, dtype=torch.float32, device=self.device)
        if q.dim() == 1: q = q.unsqueeze(0)
        k = min(k, self.ntotal)
        if self.backend == "faiss-gpu" and self.faiss_gpu is not None:
            s, i = self.faiss_gpu.search(q.cpu().numpy(), k); return s, i
        if self.backend.startswith("torch"):
            s, ix = (q @ self.mat.t()).topk(k, dim=1)
            return s.cpu().numpy(), self.ids[ix.cpu().numpy()]
        s, i = self.cpu.search(q.cpu().numpy(), k); return s, i

    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.cpu, str(d / "items.faiss"))
        (d / "id_map.json").write_text(json.dumps({"ids": self.ids.tolist(), "backend": self.backend}))

    @classmethod
    def load(cls, directory, dim, device=None):
        d = Path(directory); ix = cls(dim, device)
        cpu = faiss.read_index(str(d / "items.faiss"))
        ids = np.array(json.loads((d / "id_map.json").read_text())["ids"], dtype=np.int64)
        vecs = np.vstack([cpu.reconstruct(int(i)) for i in ids]) if len(ids) else np.zeros((0, dim), np.float32)
        ix.add(ids, vecs)
        return ix
