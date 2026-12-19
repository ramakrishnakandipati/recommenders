"""Model shapes, GPU placement, retrieval recall, UCB / re-ranking logic and artifact completeness."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from config import settings
from src.models.multitask_ranker import MMoERanker, UCBScorer, esmm_loss
from src.models.two_tower import ItemTower, TwoTower, UserTower
from src.retrieval.dual_faiss_index import DualFaissIndex
from src.retrieval.reranker import RerankConfig, compute_scores, guardrail_mask, select_slate

DEV = "cuda" if torch.cuda.is_available() else "cpu"
needs_artifacts = pytest.mark.skipif(not (settings.F_TWO_TOWER.exists() and settings.F_FEATURES.exists()),
                                     reason="run scripts/run_pipeline.py first")


# ------------------------------------------------------------------ models
def test_device_enforced_when_cuda_available():
    assert settings.get_device() == ("cuda" if torch.cuda.is_available() else "cpu")


def test_item_tower_shapes_unit_norm_and_no_id_embedding():
    tower = ItemTower(tab_dim=12).to(DEV).eval()
    assert not any(isinstance(m, nn.Embedding) for m in tower.modules()), "item tower must be content-only"
    v, t, b = torch.randn(7, 512, device=DEV), torch.randn(7, 384, device=DEV), torch.randn(7, 12, device=DEV)
    out = tower(v, t, b)
    assert out.shape == (7, settings.EMBED_DIM)
    assert out.device.type == DEV
    assert torch.allclose(out.norm(dim=-1), torch.ones(7, device=DEV), atol=1e-4)


def test_user_tower_handles_empty_history_and_shapes():
    ut = UserTower(user_dim=17).to(DEV).eval()
    feats = torch.randn(4, 17, device=DEV)
    hist = torch.randn(4, 10, settings.EMBED_DIM, device=DEV)
    mask = torch.zeros(4, 10, dtype=torch.bool, device=DEV)
    mask[1:, :5] = True                                   # user 0 has no history
    out = ut(feats, hist, mask)
    assert out.shape == (4, settings.EMBED_DIM) and torch.isfinite(out).all()
    assert torch.allclose(out.norm(dim=-1), torch.ones(4, device=DEV), atol=1e-4)


def test_item_tower_independent_of_other_items_in_batch():
    tower = ItemTower(tab_dim=12).to(DEV).eval()
    v, t, b = torch.randn(5, 512, device=DEV), torch.randn(5, 384, device=DEV), torch.randn(5, 12, device=DEV)
    full = tower(v, t, b)[2]
    alone = tower(v[2:3], t[2:3], b[2:3])[0]
    assert torch.allclose(full, alone, atol=1e-5), "warm and cold SKUs must share identical per-item geometry"


def test_infonce_prefers_aligned_pairs():
    torch.manual_seed(0)
    B, D = 32, 16
    items = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    hard = torch.nn.functional.normalize(torch.randn(B, 4, D), dim=-1)
    ids, hid = torch.arange(B), torch.arange(B * 4).view(B, 4) + 1000
    scale = torch.tensor(math.log(1 / 0.07))
    aligned = TwoTower.symmetric_infonce(items, items, hard, ids, hid, scale)
    shuffled = TwoTower.symmetric_infonce(items[torch.randperm(B)], items, hard, ids, hid, scale)
    assert torch.isfinite(aligned) and aligned < shuffled


def test_mmoe_outputs_probabilities_and_esmm_loss():
    m = MMoERanker(MMoERanker.input_dim()).to(DEV).eval()
    x = torch.randn(16, MMoERanker.input_dim(), device=DEV)
    c, v = m(x)
    assert c.shape == v.shape == (16,)
    pred = m.predict(x[:, :128], x[:, 128:256], x[:, -12:])
    assert ((pred["pctr"] >= 0) & (pred["pctr"] <= 1)).all()
    assert torch.allclose(pred["p_buy"], pred["pctr"] * pred["pcvr"])
    loss = esmm_loss(c, v, torch.randint(0, 2, (16,), device=DEV).float(), torch.zeros(16, device=DEV))
    assert torch.isfinite(loss)


# ------------------------------------------------------------------ UCB + re-ranking
def test_ucb_formula_and_monotonicity():
    s = UCBScorer(alpha=0.5)
    n = np.array([0, 9, 99, 999])
    T = 10_000
    expected = 0.5 * np.sqrt(math.log(T) / (n + 1))
    assert np.allclose(s.bonus(T, n), expected)
    assert (np.diff(s.bonus(T, n)) < 0).all(), "bonus must shrink as impressions grow"
    assert np.isclose(s.score(0.1, 0.4, T, np.array([0]))[0], 0.1 * 0.4 + expected[0])
    t = s.bonus(T, torch.tensor([0.0, 100.0]))
    assert t[0] > t[1]


def _slate_inputs(B=2, C=30, D=8, n_cold=10):
    g = torch.Generator().manual_seed(1)
    score = torch.rand(B, C, generator=g)
    emb = torch.nn.functional.normalize(torch.randn(B, C, D, generator=g), dim=-1)
    is_cold = torch.zeros(B, C, dtype=torch.bool)
    is_cold[:, -n_cold:] = True
    score[:, -n_cold:] *= 0.1                              # cold SKUs score poorly -> quota must rescue them
    return score, emb, torch.ones(B, C, dtype=torch.bool), is_cold


def test_cold_slot_quota_is_enforced():
    score, emb, valid, is_cold = _slate_inputs()
    sel = select_slate(score, emb, valid, is_cold, k=10, cold_slots=3, mmr_lambda=0.9)
    for b in range(sel.shape[0]):
        assert is_cold[b, sel[b]].sum().item() >= 3
        assert len(set(sel[b].tolist())) == 10
    none = select_slate(score, emb, valid, is_cold, k=10, cold_slots=0, mmr_lambda=1.0)
    assert is_cold[0, none[0]].sum().item() < 3


def test_guardrails_exclude_low_stock_and_low_margin():
    cfg = RerankConfig(min_stock=3, margin_floor=0.3)
    stock = torch.tensor([[10.0, 2.0, 50.0, 5.0]])
    margin = torch.tensor([[0.5, 0.5, 0.1, 0.35]])
    ok = guardrail_mask(stock, margin, cfg)
    assert ok.tolist() == [[True, False, False, True]]
    score = torch.tensor([[0.2, 0.9, 0.8, 0.1]])
    emb = torch.nn.functional.normalize(torch.randn(1, 4, 8), dim=-1)
    sel = select_slate(score, emb, ok, torch.zeros(1, 4, dtype=torch.bool), 4, 0, 1.0)[0].tolist()
    assert set(x for x in sel if x >= 0) == {0, 3}


def test_mmr_diversity_avoids_duplicates():
    base = torch.nn.functional.normalize(torch.randn(1, 3, 8), dim=-1)
    emb = torch.cat([base[:, :1].repeat(1, 3, 1), base[:, 1:]], dim=1)       # items 0-2 identical, 3-4 distinct
    score = torch.tensor([[1.0, 0.99, 0.98, 0.5, 0.4]])
    valid, cold = torch.ones(1, 5, dtype=torch.bool), torch.zeros(1, 5, dtype=torch.bool)
    div = select_slate(score, emb, valid, cold, 3, 0, mmr_lambda=0.4)[0].tolist()
    rel = select_slate(score, emb, valid, cold, 3, 0, mmr_lambda=1.0)[0].tolist()
    assert sum(i in (0, 1, 2) for i in div) < sum(i in (0, 1, 2) for i in rel)


def test_compute_scores_matches_formula():
    p, m, n = torch.tensor([[0.1, 0.2]]), torch.tensor([[0.4, 0.5]]), torch.tensor([[0.0, 100.0]])
    s = compute_scores(p, m, n, 1000.0, alpha=0.3)
    assert torch.allclose(s["exploit"], p * m)
    assert torch.allclose(s["ucb_bonus"], 0.3 * torch.sqrt(torch.log(torch.tensor(1000.0)) / (n + 1)))
    assert torch.allclose(s["score"], s["exploit"] + s["ucb_bonus"])


# ------------------------------------------------------------------ dual index
def test_dual_index_exact_search_hot_ingest_and_persistence(tmp_path):
    rng = np.random.default_rng(0)
    norm = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    warm, cold = norm(rng.normal(size=(200, 128))).astype(np.float32), norm(rng.normal(size=(30, 128))).astype(np.float32)
    idx = DualFaissIndex(device=DEV, indices_dir=tmp_path)
    idx.build(warm, np.arange(200), cold, np.arange(1000, 1030))
    q = norm(rng.normal(size=(5, 128))).astype(np.float32)
    s, ids = idx.search_warm(q, 10)
    exact = np.argsort(-(q @ warm.T), axis=1)[:, :10]
    assert (ids == exact).all()
    new = norm(rng.normal(size=(1, 128))).astype(np.float32)
    ms = idx.hot_ingest(new[0], 2000, persist=True)
    assert ms < 100
    assert idx.search_cold(new, 1)[1][0, 0] == 2000
    idx.save()
    for name in ("warm_catalog.index", "cold_start.index", "sku_id_map.json"):
        assert (tmp_path / name).exists()
    re = DualFaissIndex.load(tmp_path, device=DEV)
    assert re.sizes() == {"warm": 200, "cold_start": 31}
    assert re.search_cold(new, 1)[1][0, 0] == 2000
    with pytest.raises(ValueError):
        idx.hot_ingest(new[0], 2000)


# ------------------------------------------------------------------ pipeline artifacts
@needs_artifacts
def test_cold_skus_have_zero_history():
    from src.data.synthetic_catalog import load_catalog
    d = load_catalog()
    cold = d.catalog[d.catalog.is_cold_start]
    assert len(cold) == settings.N_COLD_SKUS
    assert cold[["views", "clicks", "add_to_carts", "purchases"]].to_numpy().sum() == 0
    assert (cold.age_days < 7).all()
    assert not d.interactions.sku_id.isin(cold.sku_id).any()
    assert len(d.catalog) - len(cold) == settings.N_WARM_SKUS and len(d.users) == settings.N_USERS


@needs_artifacts
def test_zero_click_cold_start_recall_beats_baselines():
    from src.models import trainer as T
    ctx = T.load_context()
    tower = T.load_two_tower(None)
    assert next(tower.parameters()).device.type == DEV
    m = T.eval_cold(tower, ctx, ctx.test_users)
    base = T.compute_baselines(ctx, ctx.test_users)
    assert m["recall@10"] > 5 * base["random"]["recall@10"]
    assert m["recall@10"] > 2 * base["category_popularity"]["recall@10"]
    assert m["recall@20"] > m["recall@10"] and m["ndcg@10"] > base["random"]["ndcg@10"]


@needs_artifacts
def test_bandit_ucb_beats_pure_exploitation_on_discovery():
    import pandas as pd
    df = pd.read_csv(settings.F_BANDIT_METRICS)
    last = df[df.day == df.day.max()].set_index("policy")
    assert last.loc["content_ucb", "discovery_rate"] > last.loc["exploit_popularity", "discovery_rate"] + 0.3
    assert last.loc["content_ucb", "graduation_rate"] >= last.loc["content_exploit", "graduation_rate"]


PIPELINE_ARTIFACTS = [
    settings.DATA_DIR / "catalog.parquet", settings.DATA_DIR / "users.parquet", settings.DATA_DIR / "interactions.parquet",
    settings.F_FEATURES, settings.F_SCALERS, settings.F_TWO_TOWER, settings.F_RANKER, settings.F_MODEL_CONFIG,
    settings.F_WARM_INDEX, settings.F_COLD_INDEX, settings.F_SKU_MAP, settings.F_OFFLINE_METRICS,
    settings.F_RECALL_BREAKDOWN, settings.F_BANDIT_METRICS,
    settings.PLOTS_DIR / "training_curves.png", settings.PLOTS_DIR / "cold_start_recall_at_k.png",
    settings.PLOTS_DIR / "modality_ablation_comparison.png", settings.PLOTS_DIR / "bandit_discovery_and_ttfs.png",
    settings.FEATURE_VIZ_DIR / "multimodal_embedding_pca_umap.png", settings.FEATURE_VIZ_DIR / "modality_alignment_heatmap.png",
    settings.FEATURE_VIZ_DIR / "catalog_feature_distributions.png", settings.FEATURE_VIZ_DIR / "cka_alignment.png",
    settings.F_PIPELINE_LOG, settings.F_TRAIN_LOG, settings.F_VLM_LOG,
]


@needs_artifacts
def test_outputs_artifact_completeness():
    missing = [str(p.relative_to(settings.OUTPUT_DIR)) for p in PIPELINE_ARTIFACTS if not p.exists() or p.stat().st_size == 0]
    assert not missing, f"missing/empty artifacts: {missing}"
    assert len(list((settings.DATA_DIR / "images").glob("sku_*.png"))) >= settings.N_WARM_SKUS + settings.N_COLD_SKUS
    feats = torch.load(settings.F_FEATURES, weights_only=False)
    n = settings.N_WARM_SKUS + settings.N_COLD_SKUS
    assert feats["visual"].shape == (n, settings.VISUAL_DIM) and feats["text"].shape == (n, settings.TEXT_DIM)
    assert feats["tabular"].shape[0] == n
