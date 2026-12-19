"""Unit tests for the Two-Tower, LogQ loss and MMoE."""
import torch

from src.models.mmoe import CROSS_DIM, TASKS, MMoE, masked_bce, task_targets
from src.models.two_tower import logq_infonce


def test_item_and_user_embeddings_are_l2_normalized(tiny_env):
    cfg, _, eng = tiny_env
    assert eng.item_emb.shape == (eng.dims["n_items"], cfg["two_tower"]["emb_dim"])
    assert torch.allclose(eng.item_emb.norm(dim=1), torch.ones(len(eng.item_emb), device=eng.device), atol=1e-4)
    hist = torch.zeros(3, eng.dims["K"], dtype=torch.long, device=eng.device)
    hist[1, -2:] = torch.tensor([5, 9], device=eng.device)
    z = torch.zeros(3, dtype=torch.long, device=eng.device)
    u = eng.tt.encode_users(eng.fs, torch.tensor([0, 1, 2], device=eng.device), hist, z, z, z)
    assert u.shape == (3, cfg["two_tower"]["emb_dim"])
    assert torch.allclose(u.norm(dim=1), torch.ones(3, device=eng.device), atol=1e-4)
    assert torch.isfinite(u).all()  # empty sessions must not produce NaN


def test_session_changes_user_embedding(tiny_env):
    _, _, eng = tiny_env
    z = torch.zeros(1, dtype=torch.long, device=eng.device)
    u0 = torch.tensor([3], device=eng.device)
    h0 = torch.zeros(1, eng.dims["K"], dtype=torch.long, device=eng.device)
    h1 = h0.clone()
    h1[0, -3:] = torch.tensor([10, 11, 12], device=eng.device)
    a = eng.tt.encode_users(eng.fs, u0, h0, z, z, z)
    b = eng.tt.encode_users(eng.fs, u0, h1, z, z, z)
    assert (a - b).abs().max() > 1e-4


def test_logq_correction_matches_formula():
    torch.manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(8, 16), dim=1)
    v = torch.nn.functional.normalize(torch.randn(8, 16), dim=1)
    ids = torch.arange(8)
    log_q = torch.randn(8)
    loss = logq_infonce(u, v, ids, log_q, 0.1)
    logits = u @ v.T / 0.1 - log_q[ids][None, :]
    expected = torch.nn.functional.cross_entropy(logits, torch.arange(8))
    assert torch.allclose(loss, expected, atol=1e-6)
    # a popular item (high logQ) is penalised as a negative -> lower loss than without correction
    assert not torch.allclose(loss, logq_infonce(u, v, ids, torch.zeros(8), 0.1))


def test_logq_masks_duplicate_in_batch_items():
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    v = u.clone()
    ids = torch.tensor([1, 1, 2, 3])
    assert torch.isfinite(logq_infonce(u, v, ids, torch.zeros(5), 0.1))


def test_mmoe_gates_and_heads():
    cfg = {"n_experts": 6, "n_tasks": 5, "expert_dim": 32, "tower_dim": 16, "dropout": 0.1}
    m = MMoE(40, cfg).eval()
    assert len(m.experts) == 6 and len(m.gates) == 5 and len(m.towers) == 5 and len(TASKS) == 5
    logits, gates = m(torch.randn(7, 40), return_gates=True)
    assert logits.shape == (7, 5) and gates.shape == (7, 5, 6)
    assert torch.allclose(gates.sum(-1), torch.ones(7, 5), atol=1e-5)
    assert CROSS_DIM == 11


def test_return_task_is_masked_to_purchases():
    labels = torch.tensor([[1, 1, 1, 1, 1.0], [1, 0, 0, 0, 0.0]])
    y, mask = task_targets(labels)
    assert mask[:, 3].tolist() == [1.0, 0.0]
    loss, per = masked_bce(torch.zeros(2, 5), y, mask, torch.ones(5))
    assert torch.isfinite(loss) and per.shape == (5,)
