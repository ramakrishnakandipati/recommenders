"""GPU open_clip (ViT-B-32, fp16) image+text encoder and a GPU/CPU inner-product vector index."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from config.settings import settings
from src.utils.logging_utils import get_logger, jlog

log = get_logger("training")
DIM = 512


def l2n(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


# ============================================================ vector index
class VectorIndex:
    """Inner-product index. Backend chain: faiss-gpu -> faiss-cpu -> torch matmul on the active device.

    Files are always persisted in CPU-compatible FAISS format (or .npy when faiss is unavailable)."""

    def __init__(self, dim: int = DIM, device: Optional[str] = None) -> None:
        self.dim = dim
        self.device = device or settings.device
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._faiss: Any = None
        self._gpu_res: Any = None
        self.backend = "torch-" + self.device
        try:
            import faiss  # type: ignore
            self._fa = faiss
            if self.device == "cuda" and hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
                self.backend = "faiss-gpu"
            else:
                self.backend = "faiss-cpu"
            self._faiss = faiss.IndexFlatIP(dim)
            if self.backend == "faiss-gpu":
                self._gpu_res = faiss.StandardGpuResources()
                self._faiss = faiss.index_cpu_to_gpu(self._gpu_res, 0, self._faiss)
        except Exception:  # faiss missing/broken -> torch searcher
            self._fa = None
            self._faiss = None
        self._t: Optional[torch.Tensor] = None

    @property
    def ntotal(self) -> int:
        return len(self._vecs)

    def add(self, vecs: np.ndarray) -> None:
        v = np.ascontiguousarray(vecs, dtype=np.float32).reshape(-1, self.dim)
        self._vecs = np.vstack([self._vecs, v])
        if self._faiss is not None:
            self._faiss.add(v)
        self._t = None

    def search(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1, self.dim)
        k = min(k, self.ntotal)
        if self._faiss is not None:
            s, i = self._faiss.search(q, k)
            return s, i
        if self._t is None:
            self._t = torch.from_numpy(self._vecs).to(self.device)
        sc = torch.from_numpy(q).to(self.device) @ self._t.T
        s, i = torch.topk(sc, k, dim=1)
        return s.cpu().numpy(), i.cpu().numpy()

    def save(self, path: Path) -> None:
        if self._fa is not None:
            cpu = self._fa.IndexFlatIP(self.dim)
            cpu.add(self._vecs)
            self._fa.write_index(cpu, str(path))
        else:
            with open(path, "wb") as fh:
                np.save(fh, self._vecs)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "VectorIndex":
        idx = cls(DIM, device)
        try:
            import faiss  # type: ignore
            cpu = faiss.read_index(str(path))
            vecs = cpu.reconstruct_n(0, cpu.ntotal)
        except Exception:
            vecs = np.load(str(path), allow_pickle=False)
        idx.add(vecs)
        return idx


# ============================================================ encoders
class HashedEncoder:
    """Deterministic offline fallback (no downloads): char n-gram text hashing + colour/layout image features."""

    name = "hashed-fallback"

    def __init__(self) -> None:
        rng = np.random.default_rng(7)
        self.proj = rng.normal(0, 1, (8 * 8 * 3 + 24, DIM)).astype(np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for r, t in enumerate(texts):
            t = t.lower()
            for w in t.replace("|", " ").replace(";", " ").split():
                for g in [w] + [w[i:i + 3] for i in range(max(1, len(w) - 2))]:
                    h = sum((ord(c) * 131 ** k) for k, c in enumerate(g)) % (2 ** 31)
                    out[r, h % DIM] += 1.0 if h & 1 else -1.0
        return l2n(out)

    def encode_images(self, paths: Sequence[Any]) -> np.ndarray:
        from PIL import Image
        feats = []
        for p in paths:
            im = Image.open(p).convert("RGB").resize((8, 8))
            a = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
            big = np.asarray(Image.open(p).convert("L").resize((24, 1)), dtype=np.float32).reshape(-1) / 255.0
            feats.append(np.concatenate([a, big]))
        return l2n(np.stack(feats) @ self.proj)


class ClipEncoder:
    """open_clip ViT-B-32 on CUDA in fp16 (bf16 if requested), CPU fp32 fallback."""

    def __init__(self, device: Optional[str] = None, model_name: str = "ViT-B-32",
                 pretrained: str = "laion2b_s34b_b79k") -> None:
        import open_clip
        self.device = device or settings.device
        self.name = "open_clip:%s/%s" % (model_name, pretrained)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.tok = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            t = self.tok(list(texts[i:i + batch])).to(self.device)
            out.append(self.model.encode_text(t).float().cpu().numpy())
        return l2n(np.vstack(out))

    @torch.no_grad()
    def encode_images(self, paths: Sequence[Any], batch: int = 64) -> np.ndarray:
        from PIL import Image
        out = []
        for i in range(0, len(paths), batch):
            x = torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            out.append(self.model.encode_image(x.to(self.device, self.dtype)).float().cpu().numpy())
        return l2n(np.vstack(out))


class MultimodalEncoder:
    """Facade: picks CLIP, falls back to the hashed encoder if weights are unavailable."""

    def __init__(self, device: Optional[str] = None, force_fallback: bool = False) -> None:
        self.device = device or settings.device
        self.impl: Any
        if force_fallback:
            self.impl = HashedEncoder()
        else:
            try:
                self.impl = ClipEncoder(self.device)
            except Exception as e:  # offline / missing weights
                log.warning("CLIP unavailable (%s) -> hashed fallback encoder", str(e)[:120])
                self.impl = HashedEncoder()
        self.backend = self.impl.name

    def encode(self, image_paths: Sequence[Any], texts: Sequence[str]) -> Dict[str, np.ndarray]:
        img = self.impl.encode_images(image_paths)
        txt = self.impl.encode_texts(texts)
        return {"image": img, "text": txt, "joint": l2n(img + txt)}


# ============================================================ build / persist
def build_embeddings(force_fallback: bool = False) -> Dict[str, Any]:
    t = time.time()
    cat = pd.read_parquet(settings.p("data", "catalog.parquet"))
    enc = MultimodalEncoder(force_fallback=force_fallback)
    paths = [settings.p("data", r) for r in cat["image_path"]]
    emb = enc.encode(paths, cat["specs_text"].tolist())
    np.save(settings.p("models", "multimodal_embeddings.npy"), emb["joint"])
    np.save(settings.p("models", "image_embeddings.npy"), emb["image"])
    np.save(settings.p("models", "text_embeddings.npy"), emb["text"])
    idx = VectorIndex(DIM)
    idx.add(emb["joint"])
    idx.save(settings.p("models", "faiss_multimodal.index"))
    meta = {"encoder_backend": enc.backend, "index_backend": idx.backend, "device": enc.device, "dim": DIM,
            "n": int(len(cat)), "sku_ids": cat["sku_id"].tolist(), "seconds": round(time.time() - t, 2),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if enc.device == "cuda" else 0}
    with open(settings.p("models", "encoder_meta.json"), "w") as fh:
        json.dump(meta, fh)
    jlog(log, "embeddings_built", **{k: v for k, v in meta.items() if k != "sku_ids"})
    return meta


if __name__ == "__main__":
    m = build_embeddings()
    print({k: v for k, v in m.items() if k != "sku_ids"})
