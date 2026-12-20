"""Synthetic multi-vertical retail data: 1,500 SKUs, product PNGs, 5-node inventory, 50k OOS switch logs.

Shopper behaviour is generated from a *latent* similarity (observable colour / style / brand tier / price
plus hidden noise) so that graph, content and re-ranker signals are all learnable - but acceptance is
synthetic, so offline numbers demonstrate the pipeline, not real-world lift.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config.settings import NODES, settings
from src.data.feature_store import GROCERY, LEAF_VERTICAL, facets_compatible, facets_json
from src.utils.logging_utils import get_logger, jlog

log = get_logger("pipeline")

LEAF_COUNTS = {
    "milk": 160, "coffee": 160, "sparkling_water": 160, "trail_running_shoes": 190, "waterproof_jackets": 180,
    "usb_c_gan_charger": 190, "laptop_sleeve": 150, "insulated_tumbler": 160, "air_fryer_liner": 150,
}
LEAF_NOUN = {
    "milk": "Milk", "coffee": "Coffee", "sparkling_water": "Sparkling Water", "trail_running_shoes": "Trail Running Shoes",
    "waterproof_jackets": "Waterproof Jacket", "usb_c_gan_charger": "USB-C GaN Charger", "laptop_sleeve": "Laptop Sleeve",
    "insulated_tumbler": "Insulated Tumbler", "air_fryer_liner": "Air Fryer Liners",
}
# brand, tier, brand colour
BRANDS: Dict[str, List[Tuple[str, str, Tuple[int, int, int]]]] = {
    "grocery": [("Meadow Farm", "mid", (86, 150, 90)), ("Pure Peak", "premium", (40, 90, 160)),
                ("Everyday Value", "value", (200, 160, 50)), ("Oatopia", "premium", (150, 110, 60)),
                ("HouseBrand", "value", (120, 120, 130)), ("Bright Brew", "mid", (180, 70, 60)),
                ("Glacier Fizz", "mid", (60, 170, 200)), ("Sunny Roast", "premium", (210, 120, 40))],
    "apparel": [("Trailhead", "premium", (30, 110, 80)), ("NorthPeak", "premium", (40, 60, 140)),
                ("Stride", "mid", (200, 80, 40)), ("Basecamp", "mid", (110, 90, 60)),
                ("Summit Value", "value", (130, 130, 140)), ("Ridgeline", "mid", (90, 50, 120)),
                ("Drift", "value", (60, 150, 170)), ("HouseBrand", "value", (120, 120, 130))],
    "electronics": [("VoltEdge", "premium", (230, 190, 30)), ("Charge Co", "mid", (50, 120, 200)),
                    ("Zapp", "value", (220, 70, 70)), ("Nimbus Tech", "premium", (110, 60, 170)),
                    ("PortPro", "mid", (40, 160, 120)), ("HouseBrand", "value", (120, 120, 130)),
                    ("GridLine", "mid", (200, 110, 40)), ("Arc Power", "premium", (30, 30, 40))],
    "home": [("Hearthly", "premium", (170, 90, 60)), ("Brewhaus", "mid", (60, 100, 90)),
             ("KitchenKind", "mid", (200, 150, 60)), ("HouseBrand", "value", (120, 120, 130)),
             ("Aero Cook", "premium", (50, 80, 150)), ("Everyday Home", "value", (150, 150, 100)),
             ("Frostline", "mid", (90, 160, 200)), ("Nest & Co", "premium", (180, 120, 140))],
}
COLORS: Dict[str, Tuple[int, int, int]] = {
    "Black": (35, 35, 40), "White": (235, 235, 235), "Navy": (30, 50, 110), "Red": (200, 50, 50),
    "Forest": (40, 110, 70), "Sand": (205, 185, 140), "Grey": (130, 135, 145), "Teal": (30, 140, 150),
}
STYLES = ["Classic", "Premium", "Value", "Eco", "Sport", "Everyday"]
TIER_MULT = {"value": 0.82, "mid": 1.0, "premium": 1.32}
TIER_MARGIN = {"value": 0.18, "mid": 0.26, "premium": 0.34}

# facet values every SKU can be repaired to (large compatibility groups)
MODE: Dict[str, Dict[str, Any]] = {
    "milk": {"dietary_tags": "", "unit_size_oz": 64.0, "pack_count": 1},
    "coffee": {"dietary_tags": "", "unit_size_oz": 12.0, "pack_count": 1},
    "sparkling_water": {"dietary_tags": "", "unit_size_oz": 12.0, "pack_count": 12},
    "trail_running_shoes": {"size": "9", "gender": "unisex", "waterproof_rating": 0},
    "waterproof_jackets": {"size": "M", "gender": "unisex", "waterproof_rating": 5000},
    "usb_c_gan_charger": {"wattage_min": 30, "connector_type": "USB-C", "compatible_device": "phone/tablet"},
    "laptop_sleeve": {"compatible_device": "MacBook 14"},
    "insulated_tumbler": {"capacity_oz": 30.0, "material": "stainless_steel"},
    "air_fryer_liner": {"dimensions": "9in round", "material": "parchment"},
}


# ------------------------------------------------------------------ facet sampling
def _pick(rng: np.random.Generator, vals: List[Any], p: List[float] = None) -> Any:
    return vals[int(rng.choice(len(vals), p=p))]


def draw_facets(rng: np.random.Generator, leaf: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    if leaf in GROCERY:
        pool = ["vegan", "gluten_free", "organic", "lactose_free"] if leaf == "milk" else ["organic", "gluten_free", "vegan"]
        tags = [t for t in pool if rng.random() < 0.16]
        f["variant"] = _pick(rng, {"milk": ["Whole", "2%", "Skim", "Oat", "Almond", "Soy"],
                                   "coffee": ["Dark Roast", "Medium Roast", "Light Roast", "Decaf"],
                                   "sparkling_water": ["Lime", "Lemon", "Berry", "Plain", "Grapefruit"]}[leaf])
        if f["variant"] in ("Oat", "Almond", "Soy"):
            tags = sorted(set(tags) | {"vegan"})
        f["dietary_tags"] = "|".join(sorted(tags[:3]))
        f["unit_size_oz"] = float(_pick(rng, {"milk": [32, 64, 96], "coffee": [12, 24, 32], "sparkling_water": [12, 16.9, 33.8]}[leaf],
                                        [0.25, 0.55, 0.20]))
        f["pack_count"] = int(_pick(rng, [1, 2, 4, 6] if leaf != "sparkling_water" else [1, 6, 12, 24], [0.45, 0.3, 0.15, 0.10]))
    elif leaf == "trail_running_shoes":
        f.update(size=_pick(rng, ["8", "9", "10", "11"]), gender=_pick(rng, ["men", "women", "unisex"], [0.4, 0.4, 0.2]),
                 waterproof_rating=int(_pick(rng, [0, 1, 2], [0.5, 0.3, 0.2])))
    elif leaf == "waterproof_jackets":
        f.update(size=_pick(rng, ["S", "M", "L", "XL"]), gender=_pick(rng, ["men", "women", "unisex"], [0.4, 0.4, 0.2]),
                 waterproof_rating=int(_pick(rng, [5000, 10000, 20000], [0.4, 0.4, 0.2])))
    elif leaf == "usb_c_gan_charger":
        f.update(wattage_min=int(_pick(rng, [30, 45, 65, 100, 140], [0.25, 0.25, 0.25, 0.15, 0.10])),
                 connector_type=_pick(rng, ["USB-C", "USB-C + USB-A", "2x USB-C"], [0.5, 0.25, 0.25]),
                 compatible_device=_pick(rng, ["laptop", "phone/tablet"], [0.45, 0.55]))
    elif leaf == "laptop_sleeve":
        f.update(compatible_device=_pick(rng, ["MacBook 13", "MacBook 14", "MacBook 16", "Windows 15", "Surface 13"]),
                 material=_pick(rng, ["neoprene", "felt", "leather"]))
    elif leaf == "insulated_tumbler":
        f.update(capacity_oz=float(_pick(rng, [16, 20, 30, 32, 40], [0.15, 0.2, 0.3, 0.2, 0.15])),
                 material=_pick(rng, ["stainless_steel", "tritan_plastic", "ceramic_coated"], [0.55, 0.25, 0.2]),
                 lid=_pick(rng, ["leak-proof lid", "flip straw lid", "sliding lid"]))
    elif leaf == "air_fryer_liner":
        f.update(dimensions=_pick(rng, ["8in round", "9in round", "10in round", "8in square", "12x9 rectangle"],
                                  [0.15, 0.4, 0.15, 0.15, 0.15]),
                 material=_pick(rng, ["parchment", "silicone"], [0.7, 0.3]), pack_count=int(_pick(rng, [25, 50, 100])))
    return f


def unit_qty(leaf: str, f: Dict[str, Any]) -> float:
    if leaf in GROCERY:
        return float(f["unit_size_oz"]) * float(f["pack_count"])
    if leaf == "usb_c_gan_charger":
        return float(f["wattage_min"])
    if leaf == "insulated_tumbler":
        return float(f["capacity_oz"])
    if leaf == "air_fryer_liner":
        return float(f["pack_count"])
    return 1.0


def base_price(leaf: str, f: Dict[str, Any]) -> float:
    if leaf == "milk":
        return 0.055 * f["unit_size_oz"] * f["pack_count"] ** 0.92
    if leaf == "coffee":
        return 0.52 * f["unit_size_oz"] * f["pack_count"] ** 0.92
    if leaf == "sparkling_water":
        return 0.075 * f["unit_size_oz"] * f["pack_count"] ** 0.92
    if leaf == "trail_running_shoes":
        return 78 + 18 * f["waterproof_rating"]
    if leaf == "waterproof_jackets":
        return 70 + 0.0035 * f["waterproof_rating"] * 10
    if leaf == "usb_c_gan_charger":
        return 14 + 0.34 * f["wattage_min"] + (4 if f["connector_type"] != "USB-C" else 0)
    if leaf == "laptop_sleeve":
        return 18 + {"neoprene": 4, "felt": 9, "leather": 34}[f["material"]]
    if leaf == "insulated_tumbler":
        return 9 + 0.85 * f["capacity_oz"] + (4 if f["material"] == "ceramic_coated" else 0)
    return 5.5 + 0.09 * f["pack_count"] + (3 if f["material"] == "silicone" else 0)


# ------------------------------------------------------------------ images
def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _shade(c: Tuple[int, int, int], k: float) -> Tuple[int, int, int]:
    return tuple(int(max(0, min(255, v * k))) for v in c)  # type: ignore[return-value]


def render_image(rec: Dict[str, Any], path: Any, size: int = 224) -> None:
    S = 448
    col = COLORS[rec["color"]]
    bcol = tuple(int(v) for v in rec["brand_rgb"])
    bg = tuple(int(235 + (v - 235) * 0.10) for v in col)
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    dark, light = _shade(col, 0.6), _shade(col, 1.25)
    leaf = rec["leaf"]
    if leaf == "milk":
        d.rectangle([130, 150, 318, 400], fill=col, outline=dark, width=5)
        d.polygon([(130, 150), (224, 85), (318, 150)], fill=light, outline=dark)
        d.rectangle([175, 70, 270, 100], fill=dark)
        d.rectangle([150, 230, 298, 330], fill=(250, 250, 250))
    elif leaf == "coffee":
        d.polygon([(120, 120), (328, 120), (345, 400), (103, 400)], fill=col, outline=dark)
        for x in range(120, 330, 18):
            d.polygon([(x, 120), (x + 9, 95), (x + 18, 120)], fill=dark)
        d.ellipse([160, 230, 288, 340], fill=(250, 245, 235), outline=dark, width=4)
    elif leaf == "sparkling_water":
        d.rounded_rectangle([145, 110, 303, 400], 30, fill=col, outline=dark, width=5)
        d.ellipse([155, 90, 293, 135], fill=light, outline=dark)
        for y in (200, 250, 300):
            d.line([150, y, 298, y - 25], fill=light, width=10)
    elif leaf == "trail_running_shoes":
        d.polygon([(70, 330), (380, 330), (385, 290), (300, 260), (230, 170), (150, 150), (95, 210), (70, 260)], fill=col, outline=dark)
        d.rectangle([60, 330, 395, 362], fill=dark)
        for x in range(200, 300, 25):
            d.line([x, 200, x + 30, 245], fill=light, width=7)
    elif leaf == "waterproof_jackets":
        d.polygon([(165, 120), (283, 120), (390, 240), (350, 395), (300, 380), (300, 260), (300, 400), (148, 400), (148, 260), (148, 380),
                   (98, 395), (58, 240)], fill=col, outline=dark)
        d.ellipse([185, 75, 263, 150], fill=light, outline=dark)
        d.line([224, 150, 224, 400], fill=dark, width=6)
    elif leaf == "usb_c_gan_charger":
        d.rounded_rectangle([140, 140, 308, 340], 24, fill=col, outline=dark, width=5)
        d.rectangle([185, 95, 205, 140], fill=(190, 190, 195)); d.rectangle([243, 95, 263, 140], fill=(190, 190, 195))
        d.rounded_rectangle([190, 300, 258, 322], 8, fill=dark)
    elif leaf == "laptop_sleeve":
        d.rounded_rectangle([60, 130, 388, 350], 28, fill=col, outline=dark, width=5)
        d.line([60, 190, 388, 190], fill=dark, width=5)
        d.rectangle([200, 165, 250, 215], fill=light, outline=dark)
    elif leaf == "insulated_tumbler":
        d.polygon([(140, 120), (308, 120), (285, 395), (163, 395)], fill=col, outline=dark)
        d.rounded_rectangle([130, 85, 318, 130], 12, fill=dark)
        d.line([270, 85, 295, 30], fill=dark, width=10)
        d.rectangle([165, 240, 283, 270], fill=light)
    else:  # air_fryer_liner
        shape = rec.get("dimensions", "")
        if "round" in shape:
            d.ellipse([80, 80, 368, 368], fill=col, outline=dark, width=5)
        else:
            d.rectangle([80, 110, 368, 340], fill=col, outline=dark, width=5)
        for k in range(8):
            d.line([100 + k * 32, 130, 100 + k * 32, 330], fill=light, width=3)
    # brand cue (top-left), pack badge (bottom-right)
    d.ellipse([14, 14, 88, 88], fill=bcol, outline=(255, 255, 255), width=4)
    d.text((51, 51), rec["brand"][0], fill=(255, 255, 255), font=_font(40), anchor="mm")
    pc = rec.get("pack_count")
    if pc is not None and not (isinstance(pc, float) and math.isnan(pc)) and int(pc) > 1:
        d.ellipse([335, 335, 435, 435], fill=(250, 250, 250), outline=bcol, width=6)
        d.text((385, 385), "x%d" % int(pc), fill=bcol, font=_font(34), anchor="mm")
    im.resize((size, size), Image.LANCZOS).save(path)


# ------------------------------------------------------------------ catalog
def build_catalog(rng: np.random.Generator) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for leaf, n in LEAF_COUNTS.items():
        for _ in range(n):
            r: Dict[str, Any] = {"leaf": leaf, "vertical": LEAF_VERTICAL[leaf]}
            r.update(draw_facets(rng, leaf))
            rows.append(r)
    # repair: every SKU needs >= 8 facet-compatible alternatives, otherwise snap it to the leaf mode
    for _ in range(3):
        by_leaf: Dict[str, List[int]] = {}
        for i, r in enumerate(rows):
            by_leaf.setdefault(r["leaf"], []).append(i)
        bad = 0
        for leaf, ix in by_leaf.items():
            for i in ix:
                cnt = sum(1 for j in ix if j != i and facets_compatible(rows[i], rows[j])[0])
                if cnt < 8:
                    rows[i].update(MODE[leaf]); bad += 1
        if bad == 0:
            break
    perm = rng.permutation(len(rows))
    is_cold = np.zeros(len(rows), dtype=bool)
    is_cold[perm[: int(settings.cold_fraction * len(rows))]] = True
    rank = rng.permutation(len(rows)) + 1
    pop = 1.0 / rank ** 1.05
    pop = pop / pop.max()
    color_names = list(COLORS)
    for i, r in enumerate(rows):
        brand, tier, brgb = BRANDS[r["vertical"]][int(rng.integers(len(BRANDS[r["vertical"]])))]
        style = _pick(rng, STYLES)
        if tier == "premium" and rng.random() < 0.5:
            style = "Premium"
        if tier == "value" and rng.random() < 0.5:
            style = "Value"
        color = _pick(rng, color_names)
        f = {k: r.get(k) for k in r}
        price = base_price(r["leaf"], f) * TIER_MULT[tier] * (1.12 if style == "Premium" else 0.92 if style == "Value" else 1.0)
        price = round(float(price * rng.lognormal(0, 0.06)), 2)
        q = unit_qty(r["leaf"], f)
        margin = float(np.clip(TIER_MARGIN[tier] + (0.06 if brand == "HouseBrand" else 0) + rng.normal(0, 0.03), 0.05, 0.6))
        rating = float(np.clip(rng.normal(4.0 + {"value": -0.1, "mid": 0.1, "premium": 0.25}[tier], 0.4), 2.5, 5.0))
        spec_bits = []
        if r["leaf"] in GROCERY:
            spec_bits = ["%g oz" % r["unit_size_oz"], "%d-pack" % r["pack_count"] if r["pack_count"] > 1 else "single"]
            if r["dietary_tags"]:
                spec_bits.append(r["dietary_tags"].replace("|", ", ").replace("_", " "))
            variant = r["variant"] + " "
        else:
            variant = ""
            for k in ("size", "gender", "waterproof_rating", "wattage_min", "connector_type", "compatible_device",
                      "capacity_oz", "material", "dimensions", "lid"):
                if r.get(k) is not None:
                    spec_bits.append("%s %s" % (k.replace("_", " "), r[k]))
        title = "%s %s %s %s%s" % (brand, style, color, variant, LEAF_NOUN[r["leaf"]])
        r.update({
            "sku_id": "sku_%04d" % (i + 1), "brand": brand, "brand_tier": tier, "brand_rgb": list(brgb), "style": style,
            "color": color, "price": price, "unit_qty": q, "unit_price": round(price / q, 4), "margin": round(margin, 4),
            "rating": round(rating, 1), "popularity": float(pop[i]), "is_cold": bool(is_cold[i]),
            "title": title, "specs_text": title + " | " + "; ".join(spec_bits),
            "image_path": "images/sku_%04d.png" % (i + 1),
        })
    df = pd.DataFrame(rows)
    df["facets_json"] = [facets_json(r) for r in rows]
    df["brand_rgb"] = df["brand_rgb"].apply(json.dumps)
    cols = ["sku_id", "title", "vertical", "leaf", "brand", "brand_tier", "style", "color", "price", "unit_qty", "unit_price",
            "margin", "rating", "popularity", "is_cold", "specs_text", "image_path", "facets_json", "brand_rgb"]
    rest = [c for c in df.columns if c not in cols]
    return df[cols + rest]


def build_inventory(rng: np.random.Generator, cat: pd.DataFrame) -> pd.DataFrame:
    n = len(cat)
    p0 = {"grocery": 0.14, "apparel": 0.12, "electronics": 0.10, "home": 0.09}
    node_mult = np.array([1.0, 1.15, 0.9, 0.45, 0.30])
    stock = np.zeros((n, len(NODES)), dtype=np.int32)
    for i, v in enumerate(cat["vertical"]):
        for k in range(len(NODES)):
            u = rng.random()
            pz = p0[v] * node_mult[k]
            if u < pz:
                stock[i, k] = 0
            elif u < pz + 0.07:
                stock[i, k] = 1
            else:
                stock[i, k] = int(np.clip(2 + rng.exponential(12), 2, 50))
        if not (stock[i, :3] == 0).any():  # every SKU is out of stock somewhere in the store network
            stock[i, int(rng.integers(0, 3))] = 0
    recs = []
    for i, sku in enumerate(cat["sku_id"]):
        for k, node in enumerate(NODES):
            q = int(stock[i, k])
            recs.append({"sku_id": sku, "node": node, "qty": q, "node_type": "store" if node.startswith("STORE") else "warehouse",
                         "status": "oos" if q == 0 else "low" if q == 1 else "healthy"})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ latent similarity & events
def latent_vectors(rng: np.random.Generator, cat: pd.DataFrame) -> np.ndarray:
    n = len(cat)
    rgb = np.array([COLORS[c] for c in cat["color"]], dtype=np.float64) / 255.0
    sty = np.eye(len(STYLES))[[STYLES.index(s) for s in cat["style"]]]
    tier = np.eye(3)[[["value", "mid", "premium"].index(t) for t in cat["brand_tier"]]]
    lp = np.log(cat["price"].values)
    z = np.zeros(n)
    for leaf in cat["leaf"].unique():
        m = (cat["leaf"] == leaf).values
        z[m] = (lp[m] - lp[m].mean()) / (lp[m].std() + 1e-9)
    hidden = rng.normal(0, 1, (n, 4))
    return np.hstack([1.4 * rgb, 0.9 * sty, 0.7 * tier, 0.9 * z[:, None], 0.5 * hidden])


def true_sim_matrix(lat: np.ndarray, leaves: np.ndarray) -> np.ndarray:
    n = len(lat)
    sim = np.zeros((n, n), dtype=np.float32)
    for leaf in np.unique(leaves):
        ix = np.where(leaves == leaf)[0]
        x = lat[ix] - lat[ix].mean(0)
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
        sim[np.ix_(ix, ix)] = x @ x.T
    return sim


def build_events(rng: np.random.Generator, cat: pd.DataFrame, inv: pd.DataFrame, lat: np.ndarray) -> pd.DataFrame:
    n = len(cat)
    skus = cat["sku_id"].values
    stock = np.zeros((n, len(NODES)), dtype=np.int32)
    ix = {s: i for i, s in enumerate(skus)}
    nix = {k: i for i, k in enumerate(NODES)}
    for s, k, q in zip(inv["sku_id"], inv["node"], inv["qty"]):
        stock[ix[s], nix[k]] = q
    leaves = cat["leaf"].values
    sim = true_sim_matrix(lat, leaves)
    recs = cat.to_dict("records")
    price, pop = cat["price"].values, cat["popularity"].values
    lpop = np.log(pop); lpop = (lpop - lpop.mean()) / lpop.std()
    brand = cat["brand"].values
    rating = cat["rating"].values
    cold = cat["is_cold"].values
    warm_idx, cold_idx = np.where(~cold)[0], np.where(cold)[0]
    pw = pop[warm_idx] / pop[warm_idx].sum()
    compat_cache: Dict[int, np.ndarray] = {}

    def compat(i: int) -> np.ndarray:
        if i not in compat_cache:
            m = np.zeros(n, dtype=bool)
            for j in np.where(leaves == leaves[i])[0]:
                if j != i and facets_compatible(recs[i], recs[j])[0]:
                    m[j] = True
            compat_cache[i] = m
        return compat_cache[i]

    def one_event(s: int) -> Dict[str, Any]:
        while True:
            oos_nodes = np.where(stock[s] == 0)[0]
            nd = int(rng.choice(oos_nodes))
            cand = np.where(compat(s) & (stock[:, nd] >= settings.safety_stock_min))[0]
            if len(cand):
                break
            s = int(rng.choice(warm_idx, p=pw))
        lpr = np.log(price[cand] / price[s])
        bm = (brand[cand] == brand[s]).astype(float)
        logit = (4.0 * sim[s, cand] + 0.45 * lpop[cand] + 0.6 * bm - 2.0 * np.maximum(0, lpr) - 0.8 * np.maximum(0, -lpr)
                 + 0.15 * np.log1p(stock[cand, nd]))
        p = np.exp(logit - logit.max()); p /= p.sum()
        k = int(rng.choice(len(cand), p=p))
        j = cand[k]
        acc = (-1.9 + 2.2 * sim[s, j] - 1.8 * max(0.0, lpr[k]) + 0.5 * bm[k] + 0.25 * math.log1p(stock[j, nd])
               + 0.3 * (rating[j] - rating[s]) + rng.normal(0, 0.5))
        rec = rng.random() < 1 / (1 + math.exp(-acc))
        clk = rec or (rng.random() < 0.35)
        dt = float(np.clip(rng.exponential(240.0), 5, 1800))
        return {"oos_sku": skus[s], "switched_sku": skus[j], "leaf": leaves[s], "vertical": cat["vertical"].values[s],
                "node": NODES[nd], "delta_t": round(dt, 2), "propensity": round(float(p[k]), 6), "clicked": int(clk), "cart_recovered": int(rec)}

    n_cold_ev = int(0.05 * settings.n_events)
    n_warm_ev = settings.n_events - n_cold_ev
    t0 = 1_735_689_600.0  # 2025-01-01
    rows: List[Dict[str, Any]] = []
    sid = 0
    done = 0
    while done < n_warm_ev:
        k = 1 if rng.random() < 0.8 else 2
        k = min(k, n_warm_ev - done)
        base = t0 + float(rng.uniform(0, 30 * 86400))
        u = rng.random()
        split = "graph" if u < 0.5 else "rank_train" if u < 0.7 else "rank_val" if u < 0.8 else "test"
        sid += 1
        for e in range(k):
            ev = one_event(int(rng.choice(warm_idx, p=pw)))
            off = 0.0 if e == 0 else float(rng.uniform(30, 600))
            ev.update(session_id="S%06d" % sid, ts_oos=round(base + off, 2), split=split, source_is_cold=False)
            ev["ts_switch"] = round(ev["ts_oos"] + ev["delta_t"], 2)
            rows.append(ev)
        done += k
    cold_split = {}
    cs = rng.permutation(cold_idx)
    for r, i in enumerate(cs):
        f = r / len(cs)
        cold_split[int(i)] = "rank_train" if f < 0.4 else "rank_val" if f < 0.5 else "test"
    for _ in range(n_cold_ev):
        s = int(rng.choice(cold_idx))
        sid += 1
        ev = one_event(s)
        ev.update(session_id="S%06d" % sid, ts_oos=round(t0 + float(rng.uniform(0, 30 * 86400)), 2),
                  split=cold_split[ix[ev["oos_sku"]]], source_is_cold=True)
        ev["ts_switch"] = round(ev["ts_oos"] + ev["delta_t"], 2)
        rows.append(ev)
    df = pd.DataFrame(rows)
    df.insert(0, "event_id", np.arange(len(df)))
    return df


def generate_all(render_images: bool = True) -> Dict[str, Any]:
    t = time.time()
    rng = np.random.default_rng(settings.seed)
    cat = build_catalog(rng)
    inv = build_inventory(rng, cat)
    lat = latent_vectors(rng, cat)
    cat.to_parquet(settings.p("data", "catalog.parquet"), index=False)
    inv.to_parquet(settings.p("data", "inventory.parquet"), index=False)
    log.info("catalog %d SKUs, inventory %d rows", len(cat), len(inv))
    ev = build_events(rng, cat, inv, lat)
    ev.to_parquet(settings.p("data", "session_switches.parquet"), index=False)
    if render_images:
        for r in cat.to_dict("records"):
            r["brand_rgb"] = json.loads(r["brand_rgb"])
            r["pack_count"] = r.get("pack_count")
            render_image(r, settings.p("images", "sku_%s.png" % r["sku_id"].split("_")[1]))
    n_i = ev[ev["split"] == "graph"].groupby("oos_sku").size()
    summary = {
        "n_skus": int(len(cat)), "n_events": int(len(ev)), "cold_skus": int(cat["is_cold"].sum()),
        "cold_skus_with_zero_graph_switches": int((~cat.loc[cat["is_cold"], "sku_id"].isin(n_i.index)).sum()),
        "events_by_split": ev["split"].value_counts().to_dict(),
        "accept_rate": round(float(ev["cart_recovered"].mean()), 4), "click_rate": round(float(ev["clicked"].mean()), 4),
        "stock_status": inv["status"].value_counts().to_dict(),
        "leaf_counts": cat["leaf"].value_counts().to_dict(),
        "median_graph_N_warm": float(n_i.median()) if len(n_i) else 0.0,
        "seconds": round(time.time() - t, 1),
    }
    with open(settings.p("data", "data_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    jlog(log, "data_generated", **{k: v for k, v in summary.items() if k != "leaf_counts"})
    return summary


if __name__ == "__main__":
    print(json.dumps(generate_all(), indent=2))
