"""Real-time inventory lookup, unit-price normaliser and hard-facet compatibility validator."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import NODES, settings

LEAF_VERTICAL = {
    "milk": "grocery", "coffee": "grocery", "sparkling_water": "grocery",
    "trail_running_shoes": "apparel", "waterproof_jackets": "apparel",
    "usb_c_gan_charger": "electronics", "laptop_sleeve": "electronics",
    "insulated_tumbler": "home", "air_fryer_liner": "home",
}
GROCERY = {"milk", "coffee", "sparkling_water"}


def _tags(v: Any) -> set:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return set()
    return set(str(v).split("|"))


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def facets_compatible(src: Mapping[str, Any], cand: Mapping[str, Any]) -> Tuple[bool, str]:
    """Hard attribute guardrail. Returns (ok, rejection_reason)."""
    leaf = src["leaf"]
    if cand["leaf"] != leaf:
        return False, "different_leaf_category"
    if leaf in GROCERY:
        missing = _tags(src.get("dietary_tags")) - _tags(cand.get("dietary_tags"))
        if missing:
            return False, "dietary_tags_missing:" + ",".join(sorted(missing))
        a, b = _num(src.get("unit_size_oz")), _num(cand.get("unit_size_oz"))
        if a and b and not (1 / 1.5 <= b / a <= 1.5):
            return False, "unit_size_mismatch"
        a, b = _num(src.get("pack_count")), _num(cand.get("pack_count"))
        if a and b and not (0.5 <= b / a <= 2.0):
            return False, "pack_count_mismatch"
    elif leaf in ("trail_running_shoes", "waterproof_jackets"):
        if src.get("size") != cand.get("size"):
            return False, "size_mismatch"
        sg, cg = src.get("gender"), cand.get("gender")
        if sg != "unisex" and cg not in (sg, "unisex"):
            return False, "gender_mismatch"
        if (_num(cand.get("waterproof_rating")) or 0) < (_num(src.get("waterproof_rating")) or 0):
            return False, "waterproof_rating_lower"
    elif leaf == "usb_c_gan_charger":
        if (_num(cand.get("wattage_min")) or 0) < (_num(src.get("wattage_min")) or 0):
            return False, "wattage_lower"
        if src.get("connector_type") != cand.get("connector_type"):
            return False, "connector_mismatch"
        if src.get("compatible_device") != cand.get("compatible_device"):
            return False, "device_mismatch"
    elif leaf == "laptop_sleeve":
        if src.get("compatible_device") != cand.get("compatible_device"):
            return False, "device_mismatch"
    elif leaf == "insulated_tumbler":
        a, b = _num(src.get("capacity_oz")), _num(cand.get("capacity_oz"))
        if a and b and abs(b - a) / a > 0.15:
            return False, "capacity_out_of_range"
        if src.get("material") != cand.get("material"):
            return False, "material_mismatch"
    elif leaf == "air_fryer_liner":
        if src.get("dimensions") != cand.get("dimensions"):
            return False, "dimensions_mismatch"
        if src.get("material") != cand.get("material"):
            return False, "material_mismatch"
    return True, ""


def node_label(node: str) -> str:
    if node.startswith("STORE_FL_"):
        return "Store #" + node.split("_")[-1]
    return node


class FeatureStore:
    """In-memory catalog + inventory with O(1) lookups. Supports live SKU ingestion."""

    def __init__(self, catalog: pd.DataFrame, inventory: pd.DataFrame) -> None:
        self.catalog = catalog.reset_index(drop=True)
        self.nodes: List[str] = list(NODES)
        self.records: List[Dict[str, Any]] = self.catalog.to_dict("records")
        self.sku_ids: List[str] = [r["sku_id"] for r in self.records]
        self.idx: Dict[str, int] = {s: i for i, s in enumerate(self.sku_ids)}
        stock = np.zeros((len(self.records), len(self.nodes)), dtype=np.int32)
        node_ix = {n: i for i, n in enumerate(self.nodes)}
        for sku, node, qty in zip(inventory["sku_id"], inventory["node"], inventory["qty"]):
            stock[self.idx[sku], node_ix[node]] = int(qty)
        self.stock = stock
        self._refresh_arrays()

    @classmethod
    def load(cls) -> "FeatureStore":
        cat = pd.read_parquet(settings.p("data", "catalog.parquet"))
        inv = pd.read_parquet(settings.p("data", "inventory.parquet"))
        return cls(cat, inv)

    def _refresh_arrays(self) -> None:
        self.leaf = np.array([r["leaf"] for r in self.records])
        self.price = np.array([r["price"] for r in self.records], dtype=np.float64)
        self.unit_price_arr = np.array([r["unit_price"] for r in self.records], dtype=np.float64)
        self.margin_arr = np.array([r["margin"] for r in self.records], dtype=np.float64)
        self.rating_arr = np.array([r["rating"] for r in self.records], dtype=np.float64)
        self.brand_arr = np.array([r["brand"] for r in self.records])

    def __len__(self) -> int:
        return len(self.records)

    def row(self, sku: str) -> Dict[str, Any]:
        return self.records[self.idx[sku]]

    def has(self, sku: str) -> bool:
        return sku in self.idx

    def available_qty(self, sku: str, node: str) -> int:
        return int(self.stock[self.idx[sku], self.nodes.index(node)])

    def stock_row(self, sku: str) -> Dict[str, int]:
        return {n: int(q) for n, q in zip(self.nodes, self.stock[self.idx[sku]])}

    def unit_price(self, sku: str) -> float:
        return float(self.records[self.idx[sku]]["unit_price"])

    def check_hard_facets(self, src_sku: str, cand_sku: str) -> Tuple[bool, str]:
        return facets_compatible(self.row(src_sku), self.row(cand_sku))

    def compat_mask(self, src_sku: str) -> np.ndarray:
        """Boolean mask over the catalog of facet-compatible candidates (excludes the source)."""
        src = self.row(src_sku)
        same = np.where(self.leaf == src["leaf"])[0]
        mask = np.zeros(len(self.records), dtype=bool)
        for j in same:
            if self.records[j]["sku_id"] != src_sku and facets_compatible(src, self.records[j])[0]:
                mask[j] = True
        return mask

    def add_sku(self, record: Dict[str, Any], stock_by_node: Optional[Dict[str, int]] = None) -> int:
        """Live-ingest a brand new SKU. Returns its index."""
        self.records.append(record)
        self.sku_ids.append(record["sku_id"])
        self.idx[record["sku_id"]] = len(self.records) - 1
        qty = np.array([[int((stock_by_node or {}).get(n, 10)) for n in self.nodes]], dtype=np.int32)
        self.stock = np.vstack([self.stock, qty])
        self._refresh_arrays()
        return len(self.records) - 1

    # ------------------------------------------------------------------ badges
    def attribute_diff(self, src_sku: str, cand_sku: str, node: str) -> Dict[str, Any]:
        s, c = self.row(src_sku), self.row(cand_sku)
        qty = self.available_qty(cand_sku, node)
        up_s, up_c = float(s["unit_price"]), float(c["unit_price"])
        return {
            "same_brand": s["brand"] == c["brand"],
            "price_delta": round(float(c["price"]) - float(s["price"]), 2),
            "unit_price_pct": round(100.0 * (up_c - up_s) / up_s, 1) if up_s else 0.0,
            "same_facets": {k: s.get(k) == c.get(k) for k in _FACET_KEYS.get(s["leaf"], [])},
            "src_facets": {k: s.get(k) for k in _FACET_KEYS.get(s["leaf"], [])},
            "cand_facets": {k: c.get(k) for k in _FACET_KEYS.get(s["leaf"], [])},
            "stock_qty": qty, "node": node, "node_label": node_label(node),
            "rating_delta": round(float(c["rating"]) - float(s["rating"]), 2),
        }

    def badges(self, src_sku: str, cand_sku: str, node: str) -> List[str]:
        d = self.attribute_diff(src_sku, cand_sku, node)
        s = self.row(src_sku)
        leaf, out = s["leaf"], []
        sf = d["same_facets"]
        if leaf in ("trail_running_shoes", "waterproof_jackets") and sf.get("size") and sf.get("gender"):
            out.append("Same Size & Fit")
        elif leaf in ("trail_running_shoes", "waterproof_jackets") and sf.get("size"):
            out.append("Same Size")
        if leaf in GROCERY:
            if sf.get("unit_size_oz"):
                out.append("Same %g oz Size" % float(s["unit_size_oz"]))
            if _tags(s.get("dietary_tags")):
                out.append("Same Dietary Tags" if sf.get("dietary_tags") else "Meets Dietary Needs")
        if leaf == "usb_c_gan_charger":
            out.append("Same Connector" if sf.get("connector_type") else "Compatible Connector")
            if sf.get("wattage_min"):
                out.append("Same %dW" % int(s["wattage_min"]))
            else:
                out.append("%dW (≥ original)" % int(self.row(cand_sku)["wattage_min"]))
        if leaf == "laptop_sleeve" and sf.get("compatible_device"):
            out.append("Fits %s" % s["compatible_device"])
        if leaf == "insulated_tumbler":
            out.append("Same %g oz Capacity" % float(s["capacity_oz"]) if sf.get("capacity_oz")
                       else "Capacity within 15%")
        if leaf == "air_fryer_liner" and sf.get("dimensions"):
            out.append("Same Dimensions")
        if leaf in ("insulated_tumbler", "air_fryer_liner") and sf.get("material"):
            out.append("Same Material")
        if leaf == "waterproof_jackets" and not sf.get("waterproof_rating"):
            out.append("Higher Waterproof Rating")
        up = d["unit_price_pct"]
        if up <= -1:
            out.append("%d%% Lower Unit Price" % round(abs(up)))
        elif up >= 1:
            out.append("%d%% Higher Unit Price" % round(up))
        else:
            out.append("Same Unit Price")
        if d["same_brand"]:
            out.append("Same Brand")
        q = d["stock_qty"]
        if node.startswith("STORE_"):
            out.append("In Stock at %s" % d["node_label"] + (" (low)" if q < 5 else ""))
        else:
            out.append("Ships from %s" % node)
        return out


_FACET_KEYS = {
    "milk": ["dietary_tags", "unit_size_oz", "pack_count"],
    "coffee": ["dietary_tags", "unit_size_oz", "pack_count"],
    "sparkling_water": ["dietary_tags", "unit_size_oz", "pack_count"],
    "trail_running_shoes": ["size", "gender", "waterproof_rating"],
    "waterproof_jackets": ["size", "gender", "waterproof_rating"],
    "usb_c_gan_charger": ["wattage_min", "connector_type", "compatible_device"],
    "laptop_sleeve": ["compatible_device"],
    "insulated_tumbler": ["capacity_oz", "material"],
    "air_fryer_liner": ["dimensions", "material"],
}


def facets_dict(rec: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: rec.get(k) for k in _FACET_KEYS.get(rec["leaf"], [])}


def facets_json(rec: Mapping[str, Any]) -> str:
    return json.dumps(facets_dict(rec), default=str)
