"""Off-Policy Evaluation: IPS, SNIPS, Doubly Robust (with bootstrap CIs) and Qini / AUUC uplift scores."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from config.settings import ARMS, resolve_device, xgb_params


# ----------------------------------------------------------------------------- estimators
def importance_weights(pi: np.ndarray, arm: np.ndarray, prop: np.ndarray, clip: Optional[float] = None) -> np.ndarray:
    w = pi[np.arange(len(arm)), arm] / prop
    return np.minimum(w, clip) if clip else w


def ips(r, w) -> float:
    return float(np.mean(w * r))


def snips(r, w) -> float:
    return float(np.sum(w * r) / np.sum(w)) if np.sum(w) > 0 else 0.0


def dr_contrib(r, w, q_all, pi, arm) -> np.ndarray:
    dm = (pi * q_all).sum(1)
    return dm + w * (r - q_all[np.arange(len(arm)), arm])


def doubly_robust(r, w, q_all, pi, arm) -> float:
    return float(dr_contrib(r, w, q_all, pi, arm).mean())


def bootstrap_ci(r, w, q_all, pi, arm, n_boot: int = 300, seed: int = 0) -> Dict[str, tuple]:
    rng = np.random.default_rng(seed)
    n = len(r)
    idx = rng.integers(0, n, (n_boot, n))
    wr = w * r
    c_dr = dr_contrib(r, w, q_all, pi, arm)
    b_ips = wr[idx].mean(1)
    b_sn = wr[idx].sum(1) / w[idx].sum(1)
    b_dr = c_dr[idx].mean(1)
    q = lambda b: (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))
    return {"ips": q(b_ips), "snips": q(b_sn), "dr": q(b_dr)}


def fit_reward_model(X: np.ndarray, arm: np.ndarray, r: np.ndarray, K: int = 4, device: Optional[str] = None):
    """Direct-method reward model q(x,a): GPU XGBoost on [x, one-hot(a)]."""
    A = np.eye(K)[arm]
    m = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         random_state=0, **xgb_params(device or resolve_device()))
    m.fit(np.concatenate([X, A], 1), r)
    return m


def predict_q_all(model, X: np.ndarray, K: int = 4) -> np.ndarray:
    return np.stack([model.predict(np.concatenate([X, np.tile(np.eye(K)[a], (len(X), 1))], 1)) for a in range(K)], 1)


def evaluate_policies(logs: pd.DataFrame, policies: Dict[str, np.ndarray], q_all: np.ndarray, n_boot: int = 300,
                      w_clip: Optional[float] = None) -> pd.DataFrame:
    """logs needs: arm, propensity, reward, oracle_mu_0..3 (oracle used only to report the true value)."""
    arm = logs.arm.values
    prop = logs.propensity.values
    r = logs.reward.values
    mu = logs[[f"oracle_mu_{a}" for a in range(len(ARMS))]].values
    rows = []
    for name, pi in policies.items():
        w = importance_weights(pi, arm, prop, w_clip)
        ci = bootstrap_ci(r, w, q_all, pi, arm, n_boot)
        true_v = float((pi * mu).sum(1).mean())
        rows.append({"policy": name, "ips": ips(r, w), "snips": snips(r, w), "dr": doubly_robust(r, w, q_all, pi, arm),
                     "ips_lo": ci["ips"][0], "ips_hi": ci["ips"][1], "snips_lo": ci["snips"][0], "snips_hi": ci["snips"][1],
                     "dr_lo": ci["dr"][0], "dr_hi": ci["dr"][1], "true_value": true_v,
                     "ess": float(w.sum() ** 2 / (w ** 2).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- uplift curves
def qini_curve(score: np.ndarray, T: np.ndarray, Y: np.ndarray, e: np.ndarray) -> Dict[str, np.ndarray]:
    """IPW-adjusted Qini curve (valid for non-randomised logs with known propensity e = P(T=1|x))."""
    order = np.argsort(-score, kind="stable")
    t, y, ee = T[order], Y[order], e[order]
    contrib = t * y / ee - (1 - t) * y / (1 - ee)
    cum = np.cumsum(contrib) / len(T)
    x = np.arange(1, len(T) + 1) / len(T)
    return {"x": x, "gain": cum}


def auuc(curve: Dict[str, np.ndarray]) -> float:
    return float(np.trapz(curve["gain"], curve["x"]))


def qini_scores(score, T, Y, e, oracle_score: Optional[np.ndarray] = None) -> Dict[str, float]:
    c = qini_curve(score, T, Y, e)
    rand = 0.5 * c["gain"][-1]
    out = {"auuc": auuc(c), "qini_coefficient": auuc(c) - rand, "total_gain": float(c["gain"][-1])}
    if oracle_score is not None:
        co = qini_curve(oracle_score, T, Y, e)
        denom = auuc(co) - 0.5 * co["gain"][-1]
        out["qini_vs_oracle"] = float(out["qini_coefficient"] / denom) if denom != 0 else float("nan")
        out["auuc_oracle"] = auuc(co)
    return out
