"""Dual retrieval indices: a warm catalog index and a cold-start index (exact inner product).

Backends (picked automatically, reported by `backend`):
  * "faiss-gpu"           - faiss.StandardGpuResources() + GpuIndexFlatIP (Linux builds of faiss-gpu)
  * "faiss-cpu+torch-cuda" - faiss IndexFlatIP is the persisted source of truth; searches run as an
                             exact matmul/top-k on a CUDA mirror (faiss-gpu has no Windows wheel)
  * "faiss-cpu"           - no CUDA available
All three are exact, so results are identical; only where the matmul runs differs.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import faiss
import numpy as np
import torch

from config import settings
from src.utils.logger import get_logger

log = get_logger("index")
Array = Union[np.ndarray, torch.Tensor]


def _np32(x: Array) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.ascontiguousarray(x, dtype=np.float32)


class _FlatIndex:
    """One flat-IP index with CPU (persisted) copy and optional GPU search path."""

    def __init__(self, dim: int, device: str) -> None:
        self.dim, self.device = dim, device
        self.cpu = faiss.IndexFlatIP(dim)
        self.ids: List[int] = []
        self.gpu_faiss = None
        self.mirror: Optional[torch.Tensor] = None
        self.res = None
        if device == "cuda" and hasattr(faiss, "StandardGpuResources"):
            try:
                self.res = faiss.StandardGpuResources()
                self.gpu_faiss = faiss.index_cpu_to_gpu(self.res, 0, faiss.IndexFlatIP(dim))
            except Exception as e:  # pragma: no cover - depends on faiss build
                log.warning("faiss GPU unavailable (%s); using torch-CUDA mirror", e)
                self.gpu_faiss = None

    @property
    def backend(self) -> str:
        if self.gpu_faiss is not None:
            return "faiss-gpu"
        return "faiss-cpu+torch-cuda" if self.device == "cuda" else "faiss-cpu"

    def add(self, vecs: np.ndarray, ids: Sequence[int]) -> None:
        self.cpu.add(vecs)
        self.ids.extend(int(i) for i in ids)
        if self.gpu_faiss is not None:
            self.gpu_faiss.add(vecs)
        elif self.device == "cuda":
            t = torch.from_numpy(vecs).to(self.device)
            self.mirror = t if self.mirror is None else torch.cat([self.mirror, t])

    def load(self, cpu_index: "faiss.Index", ids: Sequence[int]) -> None:
        self.cpu = cpu_index
        self.ids = [int(i) for i in ids]
        vecs = faiss.rev_swig_ptr(cpu_index.get_xb(), cpu_index.ntotal * self.dim).reshape(-1, self.dim).copy() \
            if cpu_index.ntotal else np.zeros((0, self.dim), dtype=np.float32)
        if self.gpu_faiss is not None:
            self.gpu_faiss.reset()
            if len(vecs):
                self.gpu_faiss.add(vecs)
        elif self.device == "cuda":
            self.mirror = torch.from_numpy(vecs).to(self.device) if len(vecs) else None

    def search(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        n = self.cpu.ntotal
        if n == 0:
            return np.zeros((len(q), 0), np.float32), np.zeros((len(q), 0), np.int64)
        k = min(k, n)
        if self.gpu_faiss is not None:
            s, ix = self.gpu_faiss.search(q, k)
        elif self.mirror is not None:
            s_t, ix_t = (torch.from_numpy(q).to(self.device) @ self.mirror.T).topk(k, dim=1)
            s, ix = s_t.cpu().numpy(), ix_t.cpu().numpy()
        else:
            s, ix = self.cpu.search(q, k)
        return s, np.asarray(self.ids, dtype=np.int64)[ix]

    def vectors(self) -> np.ndarray:
        n = self.cpu.ntotal
        return faiss.rev_swig_ptr(self.cpu.get_xb(), n * self.dim).reshape(n, self.dim).copy() if n else \
            np.zeros((0, self.dim), np.float32)


class DualFaissIndex:
    """warm_index + cold_start_index with hot ingestion and on-disk persistence."""

    def __init__(self, dim: int = settings.EMBED_DIM, device: Optional[str] = None,
                 indices_dir: Path = settings.INDICES_DIR) -> None:
        self.dim = dim
        self.device = device or settings.get_device()
        self.dir = Path(indices_dir)
        self.warm = _FlatIndex(dim, self.device)
        self.cold = _FlatIndex(dim, self.device)
        self._lock = threading.RLock()

    @property
    def backend(self) -> str:
        return self.warm.backend

    @property
    def paths(self) -> Dict[str, Path]:
        return {"warm": self.dir / "warm_catalog.index", "cold": self.dir / "cold_start.index",
                "map": self.dir / "sku_id_map.json"}

    # ---- build / persist ----
    def build(self, warm_vecs: Array, warm_ids: Sequence[int], cold_vecs: Array, cold_ids: Sequence[int]) -> None:
        with self._lock:
            self.warm = _FlatIndex(self.dim, self.device)
            self.cold = _FlatIndex(self.dim, self.device)
            self.warm.add(_np32(warm_vecs), warm_ids)
            self.cold.add(_np32(cold_vecs), cold_ids)
        log.info("Built indices (%s): warm=%d cold=%d", self.backend, self.warm.cpu.ntotal, self.cold.cpu.ntotal)

    def save(self, which: Sequence[str] = ("warm", "cold")) -> None:
        with self._lock:
            p = self.paths
            self.dir.mkdir(parents=True, exist_ok=True)
            if "warm" in which:
                faiss.write_index(self.warm.cpu, str(p["warm"]))
            if "cold" in which:
                faiss.write_index(self.cold.cpu, str(p["cold"]))
            p["map"].write_text(json.dumps({"dim": self.dim, "backend": self.backend, "metric": "inner_product",
                                            "warm_ids": self.warm.ids, "cold_ids": self.cold.ids,
                                            "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")

    @classmethod
    def load(cls, indices_dir: Path = settings.INDICES_DIR, device: Optional[str] = None) -> "DualFaissIndex":
        obj = cls(device=device, indices_dir=indices_dir)
        p = obj.paths
        m = json.loads(p["map"].read_text(encoding="utf-8"))
        obj.dim = m["dim"]
        obj.warm = _FlatIndex(obj.dim, obj.device)
        obj.cold = _FlatIndex(obj.dim, obj.device)
        obj.warm.load(faiss.read_index(str(p["warm"])), m["warm_ids"])
        obj.cold.load(faiss.read_index(str(p["cold"])), m["cold_ids"])
        return obj

    # ---- search ----
    def search_warm(self, q: Array, k: int) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self.warm.search(_np32(q).reshape(-1, self.dim), k)

    def search_cold(self, q: Array, k: int) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self.cold.search(_np32(q).reshape(-1, self.dim), k)

    # ---- hot ingestion ----
    def hot_ingest(self, item_vec: Array, sku_id: int, persist: bool = True) -> float:
        """Add one brand-new SKU vector to the cold-start index (no retraining). Returns ms taken."""
        t0 = time.perf_counter()
        with self._lock:
            v = _np32(item_vec).reshape(1, self.dim)
            if sku_id in self.cold.ids:
                raise ValueError(f"sku_id {sku_id} already in cold index")
            self.cold.add(v, [sku_id])
            if persist:
                self.save(which=("cold",))
        ms = (time.perf_counter() - t0) * 1000
        log.info("Hot-ingested sku %d into cold index in %.2f ms (size %d)", sku_id, ms, self.cold.cpu.ntotal)
        return ms

    def sizes(self) -> Dict[str, int]:
        return {"warm": self.warm.cpu.ntotal, "cold_start": self.cold.cpu.ntotal}
