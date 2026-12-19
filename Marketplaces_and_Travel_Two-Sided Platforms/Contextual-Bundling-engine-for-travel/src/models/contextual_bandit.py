"""Stage 3b: GPU contextual bandits for Next-Best-Action arm selection.

* LinUCB  - per-arm ridge posterior on the raw context, batched Cholesky inverse, UCB exploration.
* Neural Thompson Sampling - MLP trunk (trained offline) + last-layer Bayesian linear posterior per arm;
  Thompson draws use the Cholesky factor of each arm's posterior covariance, all on CUDA.

Composite B2B reward:  R = w1*NetMargin/100 + w2*1[NewFeatureAdopted] + w3*PredictedNDRLift.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from config.settings import get_settings, resolve_device


class PosteriorBank:
    """K independent Bayesian linear regressions r ~ N(phi^T theta_k, sigma^2) in float64."""

    def __init__(self, K: int, D: int, lam: float, device: str):
        self.K, self.D, self.lam, self.device = K, D, lam, device
        eye = torch.eye(D, dtype=torch.float64, device=device)
        self.A = (lam * eye).repeat(K, 1, 1)
        self.A_inv = (eye / lam).repeat(K, 1, 1)
        self.b = torch.zeros(K, D, dtype=torch.float64, device=device)
        self.n = torch.zeros(K, dtype=torch.long, device=device)
        self.sigma = 1.0

    # ---- fitting ---------------------------------------------------------------
    def fit(self, Phi: torch.Tensor, arms: torch.Tensor, r: torch.Tensor) -> None:
        Phi, r = Phi.double(), r.double()
        for k in range(self.K):
            m = arms == k
            P = Phi[m]
            A = self.lam * torch.eye(self.D, dtype=torch.float64, device=self.device) + P.T @ P
            self.A[k] = A
            self.A_inv[k] = torch.cholesky_inverse(torch.linalg.cholesky(A))
            self.b[k] = P.T @ r[m]
            self.n[k] = int(m.sum())
        th = self.theta()
        res = r - (Phi * th[arms]).sum(1)
        self.sigma = float(res.std().clamp_min(1e-3))

    def theta(self) -> torch.Tensor:
        return torch.einsum("kij,kj->ki", self.A_inv, self.b)

    def update(self, Phi: torch.Tensor, arms: torch.Tensor, r: torch.Tensor) -> None:
        Phi, r = Phi.double(), r.double()
        if Phi.shape[0] == 1:                                    # Sherman-Morrison O(D^2) single update
            k, x = int(arms[0]), Phi[0]
            Ax = self.A_inv[k] @ x
            self.A_inv[k] -= torch.outer(Ax, Ax) / (1.0 + x @ Ax)
            self.A[k] += torch.outer(x, x)
            self.b[k] += x * r[0]
            self.n[k] += 1
            return
        for k in torch.unique(arms).tolist():
            m = arms == k
            P = Phi[m]
            self.A[k] += P.T @ P
            self.b[k] += P.T @ r[m]
            self.A_inv[k] = torch.cholesky_inverse(torch.linalg.cholesky(self.A[k]))
            self.n[k] += int(m.sum())

    # ---- inference -------------------------------------------------------------
    def predict(self, Phi: torch.Tensor):
        Phi = Phi.double()
        mean = Phi @ self.theta().T
        var = torch.einsum("bi,kij,bj->bk", Phi, self.A_inv, Phi).clamp_min(0)
        return mean, self.sigma * var.sqrt()

    def sample(self, Phi: torch.Tensor, scale: float, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        Phi = Phi.double()
        L = torch.linalg.cholesky(self.A_inv + 1e-9 * torch.eye(self.D, dtype=torch.float64, device=self.device))
        z = torch.randn(Phi.shape[0], self.K, self.D, dtype=torch.float64, device=self.device, generator=gen)
        th = self.theta()[None] + scale * self.sigma * torch.einsum("kij,bkj->bki", L, z)
        return torch.einsum("bd,bkd->bk", Phi, th)

    def state(self) -> dict:
        return {"A": self.A.cpu(), "A_inv": self.A_inv.cpu(), "b": self.b.cpu(), "n": self.n.cpu(), "sigma": self.sigma}

    def load_state(self, s: dict) -> None:
        self.A, self.A_inv, self.b = (s[k].to(self.device) for k in ("A", "A_inv", "b"))
        self.n, self.sigma = s["n"].to(self.device), s["sigma"]

    def clone_prior(self) -> "PosteriorBank":
        nb = PosteriorBank(self.K, self.D, self.lam, self.device)
        nb.sigma = self.sigma
        return nb


class Trunk(nn.Module):
    def __init__(self, d_in: int, K: int, emb: int = 32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, emb), nn.ReLU())
        self.heads = nn.Linear(emb, K)

    def forward(self, x):
        z = self.body(x)
        return z, self.heads(z)


class NBABandit:
    def __init__(self, d_in: int, K: int = 4, device: Optional[str] = None, alpha: Optional[float] = None,
                 lam: Optional[float] = None, ts_scale: Optional[float] = None, emb: int = 32):
        s = get_settings()
        self.device = device or resolve_device()
        self.d_in, self.K, self.emb = d_in, K, emb
        self.alpha = s.bandit_alpha if alpha is None else alpha
        self.lam = s.bandit_lambda if lam is None else lam
        self.ts_scale = s.ts_scale if ts_scale is None else ts_scale
        self.lin = PosteriorBank(K, d_in + 1, self.lam, self.device)
        self.neu = PosteriorBank(K, emb + 1, self.lam, self.device)
        self.trunk = Trunk(d_in, K, emb).to(self.device)
        self.lock = threading.RLock()
        self.n_updates = 0
        self.softmax_temp = 0.25

    # ---- features --------------------------------------------------------------
    def _x(self, X) -> torch.Tensor:
        if torch.is_tensor(X):
            return X.to(self.device, torch.float32)
        return torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.device)

    def phi(self, X, policy: str) -> torch.Tensor:
        x = self._x(X)
        ones = torch.ones(x.shape[0], 1, device=self.device)
        if policy == "linucb":
            return torch.cat([x, ones], 1)
        with torch.no_grad():
            z, _ = self.trunk(x)
        return torch.cat([z, ones], 1)

    def bank(self, policy: str) -> PosteriorBank:
        return self.lin if policy == "linucb" else self.neu

    # ---- offline training from logged data --------------------------------------
    def fit_offline(self, X, arms, rewards, epochs: int = 25, bs: int = 1024, lr: float = 2e-3) -> Dict[str, float]:
        x, a = self._x(X), torch.as_tensor(np.asarray(arms), dtype=torch.long, device=self.device)
        r = torch.as_tensor(np.asarray(rewards), dtype=torch.float32, device=self.device)
        with self.lock:
            self.lin.fit(torch.cat([x, torch.ones(len(x), 1, device=self.device)], 1), a, r)
            opt = torch.optim.AdamW(self.trunk.parameters(), lr=lr, weight_decay=1e-3)
            n = len(x)
            for ep in range(epochs):
                self.trunk.train()
                perm = torch.randperm(n, device=self.device)
                for i in range(0, n, bs):
                    b = perm[i:i + bs]
                    _, out = self.trunk(x[b])
                    loss = ((out.gather(1, a[b, None]).squeeze(1) - r[b]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            self.trunk.eval()
            self.neu.fit(self.phi(x, "neural_ts"), a, r)
            self.n_updates = 0
        return {"sigma_linucb": self.lin.sigma, "sigma_neural": self.neu.sigma, "n_train": int(n)}

    # ---- scoring / selection ------------------------------------------------------
    @torch.no_grad()
    def score(self, X, policy: str):
        mean, std = self.bank(policy).predict(self.phi(X, policy))
        return mean.float().cpu().numpy(), std.float().cpu().numpy()

    @torch.no_grad()
    def probs_ts(self, X, n_draws: int = 64, chunk: int = 256) -> np.ndarray:
        out = []
        bank = self.neu
        for i in range(0, len(X), chunk):
            P = self.phi(X[i:i + chunk], "neural_ts")
            wins = torch.zeros(P.shape[0], self.K, device=self.device)
            for _ in range(n_draws):
                wins += torch.nn.functional.one_hot(bank.sample(P, self.ts_scale).argmax(1), self.K).float()
            out.append((wins / n_draws).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.K))

    @torch.no_grad()
    def select(self, X, policy: str = "neural_ts", allowed: Optional[np.ndarray] = None, mc_draws: int = 64) -> Dict[str, np.ndarray]:
        """Select arms for contexts X [B,d]. ``allowed`` is a [K] or [B,K] boolean mask (e.g. discount suppression)."""
        X = np.atleast_2d(X)
        with self.lock:
            bank = self.bank(policy)
            P = self.phi(X, policy)
            mean, std = bank.predict(P)
            mean, std = mean.float(), std.float()
            ucb, lcb = mean + self.alpha * std, mean - self.alpha * std
            mask = torch.ones_like(mean, dtype=torch.bool)
            if allowed is not None:
                mask = torch.as_tensor(np.broadcast_to(np.asarray(allowed, bool), mean.shape).copy(), device=self.device)
            neg = torch.tensor(-1e9, device=self.device)
            if policy == "linucb":
                crit = ucb
                probs = torch.softmax(torch.where(mask, ucb, neg) / self.softmax_temp, 1)
            else:
                draw = bank.sample(P, self.ts_scale).float()
                crit = draw
                wins = torch.zeros_like(mean)
                for _ in range(mc_draws):
                    wins += torch.nn.functional.one_hot(torch.where(mask, bank.sample(P, self.ts_scale).float(), neg).argmax(1), self.K).float()
                probs = wins / mc_draws
            arm = torch.where(mask, crit, neg).argmax(1)
        c = lambda t: t.cpu().numpy()
        return {"arm": c(arm), "mean": c(mean), "std": c(std), "ucb": c(ucb), "lcb": c(lcb), "probs": c(probs),
                "policy": policy}

    def greedy_probs(self, X, policy: str = "linucb") -> np.ndarray:
        mean, _ = self.score(X, policy)
        p = np.zeros_like(mean)
        p[np.arange(len(mean)), mean.argmax(1)] = 1.0
        return p

    # ---- online update --------------------------------------------------------------
    def update(self, X, arms, rewards) -> Dict[str, float]:
        X = np.atleast_2d(X)
        a = torch.as_tensor(np.atleast_1d(arms), dtype=torch.long, device=self.device)
        r = torch.as_tensor(np.atleast_1d(rewards), dtype=torch.float32, device=self.device)
        with self.lock:
            self.lin.update(self.phi(X, "linucb"), a, r)
            self.neu.update(self.phi(X, "neural_ts"), a, r)
            self.n_updates += int(len(a))
        return {"n_updates": self.n_updates}

    # ---- persistence --------------------------------------------------------------
    def save(self, path: Path) -> None:
        with self.lock:
            torch.save({"lin": self.lin.state(), "neu": self.neu.state(), "trunk": self.trunk.state_dict(),
                        "d_in": self.d_in, "K": self.K, "emb": self.emb, "n_updates": self.n_updates,
                        "alpha": self.alpha, "ts_scale": self.ts_scale}, path)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "NBABandit":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        b = cls(ck["d_in"], ck["K"], device, alpha=ck["alpha"], ts_scale=ck["ts_scale"], emb=ck["emb"])
        b.lin.load_state(ck["lin"])
        b.neu.load_state(ck["neu"])
        b.trunk.load_state_dict(ck["trunk"])
        b.trunk.eval()
        b.n_updates = ck["n_updates"]
        return b

    def cold_copy(self) -> "NBABandit":
        """Fresh priors, same (pre-trained) trunk: for cold-start regret simulations."""
        nb = NBABandit(self.d_in, self.K, self.device, self.alpha, self.lam, self.ts_scale, self.emb)
        nb.trunk.load_state_dict(self.trunk.state_dict())
        nb.trunk.eval()
        nb.lin.sigma, nb.neu.sigma = self.lin.sigma, self.neu.sigma
        return nb


def simulate_regret(template: NBABandit, X: np.ndarray, mu: np.ndarray, kind: str, T: int = 12000, batch: int = 20,
                    noise_sd: float = 1.0, seed: int = 0, eps: float = 0.1) -> Dict[str, np.ndarray]:
    """Online replay on oracle expected rewards ``mu`` [N,K]. Returns per-round regret and chosen arms."""
    rng = np.random.default_rng(seed)
    bandit = template.cold_copy()
    n = len(X)
    regrets, rows = [], []
    for t in range(0, T, batch):
        idx = rng.integers(0, n, batch)
        x = X[idx]
        if kind == "random":
            arm = rng.integers(0, template.K, batch)
        elif kind == "epsilon_greedy":
            m, _ = bandit.score(x, "linucb")
            arm = np.where(rng.random(batch) < eps, rng.integers(0, template.K, batch), m.argmax(1))
        else:
            arm = bandit.select(x, kind, mc_draws=1)["arm"]
        reward = mu[idx, arm] + rng.normal(0, noise_sd, batch)
        regrets.append(mu[idx].max(1) - mu[idx, arm])
        rows.append(idx)
        if kind != "random":
            bandit.update(x, arm, reward)
    return {"regret": np.concatenate(regrets), "idx": np.concatenate(rows)}
