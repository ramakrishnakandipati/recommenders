"""Stage 3: multi-objective value utility (expected GMV, net margin, cancellation risk, friction)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import torch

DEFAULT_WEIGHTS: Dict[str, float] = {
    "w_ctr": 0.4, "w_margin": 0.4, "w_gmv": 0.3, "w_repeat": 0.2, "lambda_eta": 0.15,
    "fairness_strength": 0.5, "liquidity_boost": 0.4, "diversity_lambda": 0.3,
}


@dataclass
class UtilityTerms:
    """Per-candidate decomposition (all tensors [N])."""
    p_ctr: torch.Tensor
    p_cvr: torch.Tensor
    p_cancel: torch.Tensor
    p_repeat: torch.Tensor
    e_gmv: torch.Tensor
    net_margin: torch.Tensor
    friction: torch.Tensor
    margin_term: torch.Tensor      # pCVR * (1 - pCancel) * NetMargin
    gmv_term: torch.Tensor         # pCVR * E[GMV]
    utility: torch.Tensor
    extras: Dict[str, torch.Tensor] = field(default_factory=dict)


def net_margin(e_gmv: torch.Tensor, take_rate: torch.Tensor, subsidy: torch.Tensor, fulfillment: torch.Tensor) -> torch.Tensor:
    """NetMargin_i = E[GMV_i] * TakeRate_i - Subsidy_i - FulfillmentCost_i."""
    return e_gmv * take_rate - subsidy - fulfillment


def _scale(x: torch.Tensor) -> torch.Tensor:
    """Per-request max-abs scaling to [-1, 1] so dollar-valued and probability terms are weight-comparable."""
    return x / x.abs().max().clamp_min(1e-9)


def compute_utility(p_ctr, p_cvr, p_cancel, p_repeat, e_gmv, take_rate, subsidy, fulfillment, friction, w: Dict[str, float], normalize: bool = True) -> UtilityTerms:
    """Utility = w_ctr*pCTR + w_margin*pCVR(1-pCancel)NetMargin + w_gmv*pCVR*E[GMV] + w_repeat*pRepeat - lambda_eta*Friction."""
    nm = net_margin(e_gmv, take_rate, subsidy, fulfillment)
    margin_term = p_cvr * (1.0 - p_cancel) * nm
    gmv_term = p_cvr * e_gmv
    f = _scale if normalize else (lambda x: x)
    u = (w["w_ctr"] * f(p_ctr) + w["w_margin"] * f(margin_term) + w["w_gmv"] * f(gmv_term) + w["w_repeat"] * f(p_repeat) - w["lambda_eta"] * friction)
    return UtilityTerms(p_ctr, p_cvr, p_cancel, p_repeat, e_gmv, nm, friction, margin_term, gmv_term, u)
