"""H3 spatial indexing, haversine distance, ETA & surge simulator."""
from __future__ import annotations

from typing import Dict, List, Tuple

import h3
import numpy as np

METROS: Dict[str, Tuple[float, float]] = {
    "Miami": (25.7617, -80.1918),
    "New York": (40.7128, -74.0060),
    "Austin": (30.2672, -97.7431),
    "San Francisco": (37.7749, -122.4194),
}
EARTH_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance in km (numpy broadcasting)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def to_cell(lat: float, lon: float, res: int) -> str:
    return h3.latlng_to_cell(lat, lon, res)


def parent(cell: str, res: int) -> str:
    return h3.cell_to_parent(cell, res)


def k_ring(cell: str, k: int) -> List[str]:
    return list(h3.grid_disk(cell, k))


def cell_latlng(cell: str) -> Tuple[float, float]:
    return h3.cell_to_latlng(cell)


def surge_multiplier(hour: np.ndarray | float, load: np.ndarray | float):
    """Deterministic surge: lunch/dinner/evening peaks plus supply load, bounded [1, 2.2]."""
    h = np.asarray(hour, dtype=float)
    peak = np.exp(-((h - 12.5) ** 2) / 4.0) + np.exp(-((h - 19.0) ** 2) / 5.0)
    return np.clip(1.0 + 0.6 * peak + 0.8 * np.asarray(load, dtype=float), 1.0, 2.2)


def eta_minutes(dist_km, hour, load):
    """ETA (minutes): 6 min base + 3.2 min/km, inflated by congestion tied to surge."""
    s = surge_multiplier(hour, load)
    return (6.0 + 3.2 * np.asarray(dist_km, dtype=float)) * (0.85 + 0.15 * s)


def friction_penalty(eta_min, surge, cancel_rate):
    """Normalised friction in ~[0,1]: long ETA, high surge, merchant flakiness."""
    e = np.clip(np.asarray(eta_min, dtype=float) / 60.0, 0, 1)
    s = (np.asarray(surge, dtype=float) - 1.0) / 1.2
    return np.clip(0.5 * e + 0.25 * s + 0.25 * np.clip(np.asarray(cancel_rate, dtype=float) * 4, 0, 1), 0, 1)
