"""Stage 2: Progressive Layered Extraction (PLE) multi-task ranker with a PAL position-examination tower."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = ["ctr", "cvr", "cancel", "gmv", "repeat"]


def _mlp(i: int, o: int, h: int) -> nn.Module:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.ReLU())


class CGCLayer(nn.Module):
    """Customized Gate Control: shared + task-specific experts; one gate per task (+ shared gate unless last layer)."""

    def __init__(self, in_dim: int, dim: int, n_shared: int, n_task: int, n_tasks: int, last: bool) -> None:
        super().__init__()
        self.n_tasks, self.n_shared, self.n_task, self.last = n_tasks, n_shared, n_task, last
        ind = in_dim if in_dim else dim
        self.shared = nn.ModuleList([_mlp(ind, dim, dim * 2) for _ in range(n_shared)])
        self.task = nn.ModuleList([nn.ModuleList([_mlp(ind, dim, dim * 2) for _ in range(n_task)]) for _ in range(n_tasks)])
        self.gates = nn.ModuleList([nn.Linear(ind, n_task + n_shared) for _ in range(n_tasks)])
        self.sgate = None if last else nn.Linear(ind, n_tasks * n_task + n_shared)

    def forward(self, xs: List[torch.Tensor], xshared: torch.Tensor) -> tuple:
        sh = [e(xshared) for e in self.shared]
        outs, all_task = [], []
        for t in range(self.n_tasks):
            te = [e(xs[t]) for e in self.task[t]]
            all_task += te
            g = F.softmax(self.gates[t](xs[t]), -1)
            stack = torch.stack(te + sh, 1)
            outs.append((g.unsqueeze(-1) * stack).sum(1))
        sout = None
        if not self.last:
            g = F.softmax(self.sgate(xshared), -1)
            sout = (g.unsqueeze(-1) * torch.stack(all_task + sh, 1)).sum(1)
        return outs, sout


class PLERanker(nn.Module):
    """5-head PLE. Position examination (PAL) multiplies relevance for pCTR in training only."""

    def __init__(self, n_num: int, cat_card: Sequence[int], dim: int = 64, n_shared: int = 2, n_task: int = 2, n_layers: int = 2, n_slots: int = 21) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, 8) for c in cat_card])
        in_dim = n_num + 8 * len(cat_card)
        self.proj = nn.Linear(in_dim, dim)
        self.layers = nn.ModuleList([CGCLayer(dim, dim, n_shared, n_task, len(TASKS), last=(i == n_layers - 1)) for i in range(n_layers)])
        self.heads = nn.ModuleDict({t: nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1)) for t in TASKS})
        # PAL position tower: slot embedding -> examination logit (log-odds of being examined)
        self.pos_emb = nn.Embedding(n_slots, 8)
        self.pos_head = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, num: torch.Tensor, cat: torch.Tensor, slot: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Returns logits per task. If `slot` is given (training), 'ctr_obs' = logit of P(click)=P(exam)*P(click|exam)."""
        x = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [num], 1)
        h = F.relu(self.proj(x))
        xs, xsh = [h] * len(TASKS), h
        for layer in self.layers:
            xs, xsh = layer(xs, xsh)
        out = {t: self.heads[t](xs[i]).squeeze(-1) for i, t in enumerate(TASKS)}
        if slot is not None:
            exam_logit = self.pos_head(self.pos_emb(slot)).squeeze(-1)
            # P(click) = sigmoid(exam) * sigmoid(rel)  ->  logit via log-prob product
            logp = F.logsigmoid(exam_logit) + F.logsigmoid(out["ctr"])
            out["ctr_obs"] = logp - torch.log1p(-torch.exp(logp).clamp(max=1 - 1e-6))
            out["exam_logit"] = exam_logit
        return out

    @torch.no_grad()
    def predict(self, num: torch.Tensor, cat: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Inference: position tower is dropped, so predictions are position-debiased relevance estimates."""
        o = self.forward(num, cat, slot=None)
        return {"pCTR": torch.sigmoid(o["ctr"]), "pCVR": torch.sigmoid(o["cvr"]), "pCancel": torch.sigmoid(o["cancel"]),
                "logGMV": o["gmv"], "pRepeat": torch.sigmoid(o["repeat"])}


def multitask_loss(out: Dict[str, torch.Tensor], y: Dict[str, torch.Tensor], w: Dict[str, float], esmm: bool = True) -> Dict[str, torch.Tensor]:
    """Masked per-task losses. CTR on all rows (position-aware logit); CVR via ESMM pCTCVR on all rows;
    cancel/gmv/repeat only on the rows where they are defined."""
    bce = F.binary_cross_entropy_with_logits
    L: Dict[str, torch.Tensor] = {"ctr": bce(out["ctr_obs"], y["click"])}
    if esmm:  # P(book) = P(click|exam)*P(book|click) is observed on all rows; avoids sample-selection bias of CVR
        p_ctcvr = torch.sigmoid(out["ctr"]).clamp(1e-6, 1 - 1e-6) * torch.sigmoid(out["cvr"]).clamp(1e-6, 1 - 1e-6)
        # exposure-conditional: book requires examination too; use observed-book likelihood with exam prob
        p_exam = torch.sigmoid(out["exam_logit"]).detach() if "exam_logit" in out else 1.0
        p_book = (p_exam * p_ctcvr).clamp(1e-6, 1 - 1e-6)
        L["cvr"] = F.binary_cross_entropy(p_book, y["book"]) + bce(out["cvr"][y["click"] > 0], y["book"][y["click"] > 0]) if (y["click"] > 0).any() else p_book.sum() * 0
    else:
        m = y["click"] > 0
        L["cvr"] = bce(out["cvr"][m], y["book"][m]) if m.any() else out["cvr"].sum() * 0
    mb = y["book"] > 0
    L["cancel"] = bce(out["cancel"][mb], y["cancel"][mb]) if mb.any() else out["cancel"].sum() * 0
    mc = y["completed"] > 0
    L["repeat"] = bce(out["repeat"][mc], y["repeat"][mc]) if mc.any() else out["repeat"].sum() * 0
    L["gmv"] = F.huber_loss(out["gmv"][mb], y["log_gmv"][mb], delta=0.5) if mb.any() else out["gmv"].sum() * 0
    L["total"] = sum(w[t] * L[t] for t in TASKS)
    return L
