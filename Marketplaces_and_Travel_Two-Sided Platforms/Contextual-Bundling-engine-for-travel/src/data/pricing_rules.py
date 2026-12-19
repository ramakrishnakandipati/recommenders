"""Pricing / policy rules shared by the generator, candidate generation, DCN and the engine.

All functions work on both numpy arrays and torch tensors (pure arithmetic).
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

# Per-policy caps: (hotel nightly, flight fare, max cabin, activity per person, trip cap per person)
POLICY_CAPS = {
    0: dict(hotel=220.0, fare=750.0, cabin=0, activity=120.0, trip_pp=2500.0),    # Strict
    1: dict(hotel=380.0, fare=1500.0, cabin=1, activity=220.0, trip_pp=5000.0),   # Standard
    2: dict(hotel=1e9, fare=1e9, cabin=2, activity=1e9, trip_pp=1e12),            # Flex
}


def _ceil(x):
    if torch is not None and torch.is_tensor(x):
        return torch.ceil(x)
    return np.ceil(x)


def trip_value(duration, party):
    """Rough retail value of a trip, used by the generator's outcome model."""
    return 140.0 * duration * _ceil(party / 2.0) + 740.0 * party


def bundle_totals(h_price, h_net, h_occ, f_fare, f_net, a_price, a_net, duration, party):
    """Return (retail_total, supplier_total) for a (hotel, flight, activity) bundle."""
    rooms = _ceil(party / h_occ)
    retail = h_price * duration * rooms + f_fare * party + a_price * party
    supplier = h_net * duration * rooms + f_net * party + a_net * party
    return retail, supplier


def max_discount(retail, supplier, floor: float = 0.12):
    """Largest discount d such that net margin after discount >= floor."""
    return 1.0 - supplier / ((1.0 - floor) * retail)


def margin_after_discount(retail, supplier, d):
    price = retail * (1.0 - d)
    return (price - supplier) / price
