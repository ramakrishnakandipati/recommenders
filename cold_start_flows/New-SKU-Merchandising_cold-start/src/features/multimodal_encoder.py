"""GPU multimodal feature pipeline: OpenCLIP visual + BGE text + tabular features."""
from __future__ import annotations

import pickle
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from config import settings
from src.utils.logger import get_logger

log = get_logger("encoder")

CATS = settings.CATEGORIES
TAB_DIM = 6 + len(CATS)  # 6 numeric + category one-hot


def _autocast(device: str):
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def build_text(row: Dict[str, Any], tags: Optional[Sequence[str]] = None, extra: str = "") -> str:
    """title + brand + category + VLM-enriched tags + description."""
    parts = [str(row.get("title", "")), str(row.get("brand", "")), str(row.get("category", ""))]
    if tags:
        parts.append(" ".join(tags))
    if extra:
        parts.append(extra)
    parts.append(str(row.get("description", "")))
    return ". ".join(p for p in parts if p)


class _ImageDataset(Dataset):
    def __init__(self, paths: Sequence[Union[str, Path]], preprocess) -> None:
        self.paths, self.preprocess = list(paths), preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


class TabularFeaturizer:
    """Standardised price, category-relative price ratio, margin, seasonality, inventory depth.

    Fitted on warm SKUs only so cold SKUs are transformed with warm statistics.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.cat_median_price: Dict[str, float] = {}
        self.fitted = False

    @staticmethod
    def _raw(df: pd.DataFrame, med: Dict[str, float]) -> np.ndarray:
        price = df["price"].to_numpy(dtype=np.float64)
        ratio = np.log(price / df["category"].map(med).to_numpy(dtype=np.float64))
        month = df["publish_month"].to_numpy(dtype=np.float64)
        return np.stack([np.log(price), ratio, df["margin_pct"].to_numpy(dtype=np.float64),
                         np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
                         np.log1p(df["inventory"].to_numpy(dtype=np.float64))], axis=1)

    def fit(self, warm: pd.DataFrame) -> "TabularFeaturizer":
        self.cat_median_price = warm.groupby("category")["price"].median().to_dict()
        for c in CATS:
            self.cat_median_price.setdefault(c, float(warm["price"].median()))
        self.scaler.fit(self._raw(warm, self.cat_median_price))
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.scaler.transform(self._raw(df, self.cat_median_price))
        onehot = np.eye(len(CATS))[df["category"].map({c: i for i, c in enumerate(CATS)}).to_numpy()]
        return np.hstack([raw, onehot]).astype(np.float32)


class MultimodalEncoder:
    """Holds the CLIP and BGE models on `device` and encodes images / text in AMP batches."""

    def __init__(self, device: Optional[str] = None) -> None:
        import open_clip
        from sentence_transformers import SentenceTransformer
        self.device = device or settings.get_device()
        t0 = time.time()
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            settings.CLIP_MODEL, pretrained=settings.CLIP_PRETRAINED, device=self.device)
        self.clip.eval()
        self.text_model = SentenceTransformer(settings.TEXT_MODEL, device=self.device)
        self.text_model.eval()
        self.tabular = TabularFeaturizer()
        log.info("Encoders loaded on %s in %.1fs (CLIP %s, text %s)", self.device, time.time() - t0,
                 settings.CLIP_MODEL, settings.TEXT_MODEL)

    # ---- visual ----
    @torch.no_grad()
    def encode_images(self, paths: Sequence[Union[str, Path]], batch_size: int = 128,
                      num_workers: int = 4) -> np.ndarray:
        ds = _ImageDataset(paths, self.preprocess)
        dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
                        pin_memory=self.device == "cuda", persistent_workers=False)
        outs: List[torch.Tensor] = []
        for x in dl:
            x = x.to(self.device, non_blocking=True)
            with _autocast(self.device):
                f = self.clip.encode_image(x)
            outs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
        return torch.cat(outs).numpy()

    @torch.no_grad()
    def encode_pil(self, img: Image.Image) -> np.ndarray:
        x = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)
        with _autocast(self.device):
            f = self.clip.encode_image(x)
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    # ---- text ----
    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        with _autocast(self.device):
            e = self.text_model.encode(list(texts), batch_size=batch_size, convert_to_tensor=True,
                                       normalize_embeddings=True, show_progress_bar=False)
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    # ---- full catalog ----
    def encode_catalog(self, catalog: pd.DataFrame, enrichment: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
        """Encode every SKU and persist multimodal_features.pt + feature_scalers.pkl."""
        t0 = time.time()
        paths = [settings.DATA_DIR / p for p in catalog["image_path"]]
        visual = self.encode_images(paths)
        texts = [build_text(r, enrichment.get(int(r["sku_id"]), {}).get("style_tags"),
                            extra=enrichment.get(int(r["sku_id"]), {}).get("occasion", ""))
                 for r in catalog.to_dict("records")]
        text = self.encode_text(texts)
        self.tabular.fit(catalog[~catalog["is_cold_start"]])
        tab = self.tabular.transform(catalog)
        feats = {
            "sku_ids": torch.tensor(catalog["sku_id"].to_numpy(), dtype=torch.long),
            "visual": torch.from_numpy(visual), "text": torch.from_numpy(text),
            "tabular": torch.from_numpy(tab),
            "is_cold": torch.tensor(catalog["is_cold_start"].to_numpy(), dtype=torch.bool),
            "category_idx": torch.tensor(catalog["category"].map({c: i for i, c in enumerate(CATS)}).to_numpy(),
                                         dtype=torch.long),
            "texts": texts,
        }
        torch.save(feats, settings.F_FEATURES)
        with open(settings.F_SCALERS, "wb") as f:
            pickle.dump(self.tabular, f)
        log.info("Encoded %d SKUs in %.1fs: visual %s text %s tab %s", len(catalog), time.time() - t0,
                 tuple(visual.shape), tuple(text.shape), tuple(tab.shape))
        return feats

    # ---- single new SKU (hot ingestion) ----
    def encode_single(self, img: Image.Image, meta: Dict[str, Any], tags: Optional[Sequence[str]],
                      occasion: str = "") -> Dict[str, torch.Tensor]:
        v = self.encode_pil(img)
        t = self.encode_text([build_text(meta, tags, extra=occasion)])
        tab = self.tabular.transform(pd.DataFrame([meta]))
        return {"visual": torch.from_numpy(v), "text": torch.from_numpy(t), "tabular": torch.from_numpy(tab)}


def load_features() -> Dict[str, Any]:
    return torch.load(settings.F_FEATURES, map_location="cpu", weights_only=False)


def load_tabular() -> TabularFeaturizer:
    with open(settings.F_SCALERS, "rb") as f:
        return pickle.load(f)
