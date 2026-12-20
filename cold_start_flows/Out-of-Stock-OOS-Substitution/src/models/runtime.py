"""Loads every persisted artifact into a ready-to-use HybridRetriever (shared by pipeline, API, UI, tests)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from config.settings import settings
from src.data.feature_store import FeatureStore
from src.models.covisitation_graph import CovisGraph
from src.models.hybrid_retriever import HybridRetriever
from src.models.multimodal_encoder import VectorIndex
from src.models.substitution_ranker import MODEL_PATH_NAME, SubstitutionRanker


def load_retriever(with_ranker: bool = True, device: Optional[str] = None) -> HybridRetriever:
    m = settings.dirs["models"]
    dev = device or settings.device
    ranker = None
    if with_ranker and (m / MODEL_PATH_NAME).exists():
        ranker = SubstitutionRanker.load(m / MODEL_PATH_NAME, dev)
    return HybridRetriever(
        FeatureStore.load(), CovisGraph.load(m / "covisitation_graph.pt", dev), VectorIndex.load(m / "faiss_multimodal.index", dev),
        np.load(m / "multimodal_embeddings.npy"), np.load(m / "image_embeddings.npy"), np.load(m / "text_embeddings.npy"), ranker)
