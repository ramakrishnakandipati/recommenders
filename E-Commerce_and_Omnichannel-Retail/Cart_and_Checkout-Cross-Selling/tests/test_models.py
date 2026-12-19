"""Unit tests for the PMI/Swing graph, SASRec and the visual compatibility head."""
import numpy as np
import torch

from src.models.co_visitation import CoVisitationGraph
from src.models.sasrec import SASRec, sampled_softmax_loss
from src.models.visual_compat import VisualCompat, cross_category_pairs


def test_swing_and_pmi_penalise_hub_items():
    # item 0 = anchor, 1 = hub (in almost every basket), 2 = niche partner; both co-occur with the anchor 12 times
    rng = np.random.default_rng(0)
    baskets = [[0, 1, 10 + int(rng.integers(30))] for _ in range(12)] + [[0, 2, 50 + int(rng.integers(30))] for _ in range(12)]
    baskets += [[1, 100 + int(rng.integers(100)), 100 + int(rng.integers(100))] for _ in range(300)]
    baskets = [list(dict.fromkeys(b)) for b in baskets]
    g = CoVisitationGraph(220, {"half_life_days": 30.0, "min_pair_count": 2, "pmi_shrink": 3.0, "swing_alpha": 1.0,
                                "swing_max_baskets": 200, "hub_penalty": 0.25, "top_n": 50})
    g.fit(baskets, np.linspace(0, 10, len(baskets)))
    assert g.pmi[0, 2] > g.pmi[0, 1]
    assert g.swing[0, 2] > g.swing[0, 1]


def test_sasrec_shapes_and_causality():
    torch.manual_seed(0)
    m = SASRec(50, d=16, n_layers=2, n_heads=2, max_len=6, dropout=0.0).eval()
    a = torch.tensor([[3, 7, 9, 0, 0, 0]])
    b = torch.tensor([[3, 7, 9, 12, 5, 0]])  # differs only in future positions
    ha, hb = m(a), m(b)
    assert ha.shape == (1, 6, 16)
    assert torch.allclose(ha[:, :3], hb[:, :3], atol=1e-5)  # causal: past positions unaffected by the future
    assert m.user_repr(a).shape == (1, 16)
    h = m(torch.randint(1, 51, (4, 6)))
    loss = sampled_softmax_loss(h, torch.randint(1, 51, (4, 6)), m.item_emb.weight, 20)
    assert torch.isfinite(loss)


def test_visual_head_learns_cross_category_complements_without_duplicates():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    n_cat, per = 6, 20
    l3 = np.repeat(np.arange(n_cat), per)
    base = rng.normal(size=(n_cat, 32))
    feats = (base[l3] + 0.3 * rng.normal(size=(n_cat * per, 32))).astype(np.float32)
    partner = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    baskets = []
    for _ in range(600):
        c = int(rng.integers(n_cat)); baskets.append([c * per + int(rng.integers(per)), partner[c] * per + int(rng.integers(per))])
    pairs = cross_category_pairs(baskets, l3)
    assert (l3[pairs[:, 0]] != l3[pairs[:, 1]]).all()
    cfg = {"visual": {"embed_dim": 16, "hidden": 32, "batch_size": 128, "epochs": 40, "lr": 0.003, "weight_decay": 0.0, "temperature": 0.1}}
    import tempfile, pathlib
    vc = VisualCompat.train(feats, "toy", pairs, cfg, torch.device("cpu"), pathlib.Path(tempfile.mkdtemp()) / "h.json")
    sims = vc.emb_a @ vc.emb_b.T
    top = sims.argmax(1)
    partner_hit = np.mean([l3[t] == partner[l3[i]] for i, t in enumerate(top)])
    dup_rate = np.mean([l3[t] == l3[i] for i, t in enumerate(top)])
    assert partner_hit > 0.8 and dup_rate < 0.1
