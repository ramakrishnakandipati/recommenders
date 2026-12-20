"""GPU-batched disjoint LinUCB and Linear Thompson Sampling. A [K,d,d], b [K,d] live on CUDA."""
from __future__ import annotations
import math
from typing import Optional
import torch


class GPUContextualBandit:
    def __init__(self, n_arms: int, dim: int, alpha0: float = 1.0, ridge: float = 1.0, ts_scale: float = 0.5,
                 device: Optional[torch.device] = None):
        self.K, self.d = n_arms, dim
        self.alpha0, self.ridge, self.ts_scale = alpha0, ridge, ts_scale
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.reset()

    def reset(self):
        self.A = (self.ridge * torch.eye(self.d, device=self.device)).expand(self.K, -1, -1).clone()
        self.b = torch.zeros(self.K, self.d, device=self.device)
        self.counts = torch.zeros(self.K, device=self.device)
        self.k = 0  # global update counter used by the decay schedule

    def alpha(self, k: Optional[int] = None) -> float:
        """Exploration decay alpha(k) = alpha0 / sqrt(k + 1)."""
        return self.alpha0 / math.sqrt((self.k if k is None else k) + 1)

    def _x(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return x.unsqueeze(0) if x.dim() == 1 else x

    def mean_and_var(self, x):
        """x [B,d] -> mu [B,K], var [B,K] using batched solves on GPU (A_a^-1 [b_a, x])."""
        x = self._x(x); B = x.shape[0]
        rhs = torch.cat([self.b.unsqueeze(-1), x.t().unsqueeze(0).expand(self.K, -1, -1)], dim=2)  # [K,d,1+B]
        sol = torch.linalg.solve(self.A, rhs)                                   # [K,d,1+B]
        theta = sol[:, :, 0]                                                    # [K,d]
        mu = x @ theta.t()                                                      # [B,K]
        var = (x.t().unsqueeze(0) * sol[:, :, 1:]).sum(1).t().clamp_min(0)      # [B,K]  x^T A^-1 x
        return mu, var

    def ucb(self, x, alpha: Optional[float] = None):
        mu, var = self.mean_and_var(x)
        a = self.alpha() if alpha is None else alpha
        return mu + a * var.sqrt(), mu, var

    def thompson(self, x, scale: Optional[float] = None):
        """Sample theta_a ~ N(A^-1 b, v^2 A^-1) per arm via Cholesky; score = x^T theta_a."""
        x = self._x(x); v = self.ts_scale if scale is None else scale
        Ainv = torch.linalg.inv(self.A)                                         # [K,d,d]
        theta = torch.linalg.solve(self.A, self.b.unsqueeze(-1)).squeeze(-1)
        L = torch.linalg.cholesky(0.5 * (Ainv + Ainv.transpose(1, 2)) + 1e-6 * torch.eye(self.d, device=self.device))
        z = torch.randn(self.K, self.d, device=self.device)
        th = theta + v * torch.einsum("kij,kj->ki", L, z)
        return x @ th.t()

    @torch.no_grad()
    def update(self, x, arm: int, reward: float):
        x = self._x(x)[0]
        self.A[arm] += torch.outer(x, x)
        self.b[arm] += float(reward) * x
        self.counts[arm] += 1
        self.k += 1

    @torch.no_grad()
    def update_batch(self, X, arms, rewards):
        X = self._x(X); arms = torch.as_tensor(arms, device=self.device, dtype=torch.long)
        r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        oh = torch.nn.functional.one_hot(arms, self.K).float()                  # [B,K]
        self.A += torch.einsum("bk,bi,bj->kij", oh, X, X)
        self.b += torch.einsum("bk,b,bd->kd", oh, r, X)
        self.counts += oh.sum(0); self.k += X.shape[0]

    def state(self):
        return {"A": self.A.cpu(), "b": self.b.cpu(), "counts": self.counts.cpu(), "k": self.k,
                "alpha0": self.alpha0, "ridge": self.ridge}

    def load_state(self, s):
        self.A, self.b, self.counts = s["A"].to(self.device), s["b"].to(self.device), s["counts"].to(self.device)
        self.k = int(s["k"]); self.alpha0 = s.get("alpha0", self.alpha0)

    def save(self, path):
        torch.save(self.state(), path)

    def load(self, path):
        self.load_state(torch.load(path, map_location="cpu", weights_only=False))
