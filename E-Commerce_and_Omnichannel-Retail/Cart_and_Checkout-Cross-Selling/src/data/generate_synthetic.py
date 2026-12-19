"""Omnichannel synthetic data: catalog, product images, store inventory and 25k basket sessions."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.utils.device import get_logger
from src.utils.paths import DATA_DIR, IMG_DIR, ensure_dirs

log = get_logger("data")

STYLES = ["Minimalist", "Streetwear", "Smart Casual", "Boho", "Tech"]

# colour name -> (RGB, palette family)
COLORS: dict[str, tuple[tuple[int, int, int], str]] = {
    "Black": ((35, 35, 40), "neutral"), "White": ((240, 240, 236), "neutral"), "Grey": ((140, 142, 148), "neutral"),
    "Navy": ((28, 42, 92), "cool"), "Teal": ((24, 120, 124), "cool"), "Sky Blue": ((120, 178, 222), "cool"),
    "Olive": ((110, 120, 60), "earth"), "Tan": ((196, 160, 116), "earth"), "Brown": ((105, 70, 45), "earth"),
    "Terracotta": ((192, 98, 66), "warm"), "Mustard": ((214, 166, 40), "warm"), "Rust": ((160, 70, 30), "warm"),
    "Burgundy": ((110, 25, 48), "warm"), "Sage": ((150, 175, 140), "earth"), "Blush": ((232, 186, 184), "warm"),
    "Cobalt": ((30, 80, 200), "vivid"), "Emerald": ((20, 140, 80), "vivid"), "Coral": ((240, 100, 90), "vivid"),
}
FAMILIES = ["neutral", "cool", "earth", "warm", "vivid"]
FAMILY_COLORS = {f: [c for c, (_, fam) in COLORS.items() if fam == f] for f in FAMILIES}

# l1 -> l2 -> list of (l3, price_lo, price_hi, styles, multi_buy)
TAXONOMY: dict[str, dict[str, list[tuple[str, float, float, list[str], bool]]]] = {
    "Apparel": {
        "Outerwear": [("Blazer", 60, 180, ["Smart Casual", "Minimalist"], False),
                      ("Denim Jacket", 45, 110, ["Streetwear", "Boho"], False),
                      ("Trench Coat", 90, 220, ["Minimalist", "Smart Casual"], False)],
        "Tops": [("Oxford Shirt", 30, 80, ["Smart Casual", "Minimalist"], False),
                 ("Linen Shirt", 28, 70, ["Boho", "Minimalist"], False),
                 ("Graphic Tee", 15, 40, ["Streetwear"], True),
                 ("Knit Sweater", 35, 95, ["Minimalist", "Smart Casual", "Boho"], False)],
        "Bottoms": [("Chinos", 35, 85, ["Smart Casual", "Minimalist"], False),
                    ("Jeans", 40, 110, ["Streetwear", "Minimalist"], False),
                    ("Cargo Pants", 35, 90, ["Streetwear"], False),
                    ("Maxi Skirt", 30, 80, ["Boho"], False)],
        "Dresses": [("Maxi Dress", 45, 130, ["Boho", "Minimalist"], False),
                    ("Wrap Dress", 40, 120, ["Smart Casual", "Boho"], False)],
    },
    "Footwear": {
        "Dress Shoes": [("Loafers", 55, 160, ["Smart Casual", "Minimalist"], False),
                        ("Oxford Shoes", 70, 190, ["Smart Casual"], False)],
        "Casual Shoes": [("Sneakers", 45, 140, ["Streetwear", "Minimalist"], False),
                         ("Ankle Boots", 60, 170, ["Boho", "Streetwear"], False),
                         ("Sandals", 20, 70, ["Boho", "Minimalist"], False)],
    },
    "Accessories": {
        "Belts": [("Leather Belt", 18, 60, ["Smart Casual", "Minimalist"], False)],
        "Bags": [("Tote Bag", 25, 90, ["Boho", "Minimalist"], False),
                 ("Backpack", 30, 100, ["Streetwear", "Minimalist"], False)],
        "Jewelry": [("Pendant Necklace", 15, 70, ["Boho", "Minimalist"], False),
                    ("Bracelet", 12, 55, ["Boho", "Streetwear"], False)],
        "Eyewear": [("Sunglasses", 18, 90, ["Minimalist", "Streetwear", "Boho"], False)],
        "Scarves & Socks": [("Silk Scarf", 15, 55, ["Smart Casual", "Boho"], False),
                            ("Dress Socks", 8, 20, ["Smart Casual", "Minimalist"], True)],
    },
    "Home Decor": {
        "Kitchen": [("Espresso Machine", 90, 350, ["Minimalist", "Tech"], False),
                    ("Milk Frother", 15, 45, ["Minimalist", "Tech"], False),
                    ("Descaling Tablets", 6, 15, ["Minimalist"], True),
                    ("Coffee Beans", 9, 22, ["Minimalist"], True),
                    ("Mug Set", 14, 40, ["Minimalist", "Boho"], True)],
        "Living": [("Throw Pillow", 12, 40, ["Boho", "Minimalist"], True),
                   ("Throw Blanket", 20, 70, ["Boho", "Minimalist"], False),
                   ("Scented Candle", 10, 32, ["Boho", "Minimalist"], True),
                   ("Ceramic Vase", 15, 60, ["Boho", "Minimalist"], False)],
        "Lighting": [("Table Lamp", 25, 95, ["Minimalist", "Boho"], False),
                     ("Floor Lamp", 45, 160, ["Minimalist"], False),
                     ("Smart Bulb", 8, 25, ["Tech"], True)],
    },
    "Tech Gadgets": {
        "Computing": [("Laptop", 380, 950, ["Tech"], False), ("Laptop Sleeve", 18, 45, ["Tech", "Minimalist"], False),
                      ("Wireless Mouse", 15, 70, ["Tech"], False), ("Mechanical Keyboard", 40, 150, ["Tech"], False),
                      ("USB-C Hub", 20, 80, ["Tech"], False)],
        "Audio": [("Headphones", 50, 320, ["Tech"], False), ("Earbuds", 25, 200, ["Tech", "Streetwear"], False),
                  ("Headphone Case", 10, 30, ["Tech"], False), ("Bluetooth Speaker", 30, 180, ["Tech"], False)],
        "Mobile": [("Smartphone Case", 10, 40, ["Tech", "Streetwear", "Minimalist"], False),
                   ("Screen Protector", 8, 25, ["Tech"], True), ("Wall Charger", 12, 45, ["Tech"], False),
                   ("Power Bank", 20, 70, ["Tech"], False), ("USB Cable", 7, 20, ["Tech"], True)],
    },
}

MARGIN_RANGE = {"Apparel": (0.45, 0.65), "Footwear": (0.35, 0.55), "Accessories": (0.55, 0.75),
                "Home Decor": (0.35, 0.55), "Tech Gadgets": (0.12, 0.30)}
BRANDS = {"Apparel": ["Northwind", "Atelier Lane", "Urban Loom", "Marlowe & Co", "Sundown"],
          "Footwear": ["Stride", "Cobbler's Row", "Hearth Sole", "Trailhead"],
          "Accessories": ["Gilded Thread", "Oak & Ember", "Halcyon", "Mesa"],
          "Home Decor": ["Casa Nova", "Kiln & Kettle", "Hearthstone", "Brewline"],
          "Tech Gadgets": ["Voltix", "Pulsar", "Nimbus", "Corelink"]}

# (theme weight, style options, ordered chain of l3 categories)
THEMES: dict[str, tuple[float, list[str], list[str]]] = {
    "smart_casual": (1.3, ["Smart Casual"], ["Blazer", "Chinos", "Oxford Shirt", "Leather Belt", "Loafers", "Dress Socks", "Silk Scarf"]),
    "minimalist": (1.0, ["Minimalist"], ["Trench Coat", "Knit Sweater", "Chinos", "Sneakers", "Tote Bag", "Sunglasses", "Pendant Necklace"]),
    "streetwear": (1.0, ["Streetwear"], ["Graphic Tee", "Jeans", "Cargo Pants", "Sneakers", "Backpack", "Denim Jacket", "Bracelet", "Sunglasses"]),
    "boho": (1.1, ["Boho"], ["Maxi Dress", "Sandals", "Tote Bag", "Pendant Necklace", "Bracelet", "Sunglasses", "Denim Jacket", "Silk Scarf", "Maxi Skirt", "Linen Shirt", "Ankle Boots"]),
    "espresso": (1.0, ["Minimalist", "Tech"], ["Espresso Machine", "Milk Frother", "Descaling Tablets", "Coffee Beans", "Mug Set"]),
    "cozy_home": (1.0, ["Boho", "Minimalist"], ["Throw Blanket", "Throw Pillow", "Scented Candle", "Ceramic Vase", "Table Lamp"]),
    "lighting": (0.5, ["Minimalist", "Tech"], ["Floor Lamp", "Smart Bulb", "Table Lamp", "Throw Pillow"]),
    "laptop_setup": (1.2, ["Tech"], ["Laptop", "Laptop Sleeve", "Wireless Mouse", "USB-C Hub", "Mechanical Keyboard", "Headphones"]),
    "audio": (0.8, ["Tech"], ["Headphones", "Headphone Case", "Bluetooth Speaker", "Earbuds"]),
    "mobile": (1.0, ["Tech", "Streetwear", "Minimalist"], ["Smartphone Case", "Screen Protector", "Wall Charger", "USB Cable", "Power Bank", "Earbuds"]),
}

SHAPE_BY_L2 = {"Outerwear": "jacket", "Tops": "shirt", "Bottoms": "pants", "Dresses": "dress", "Dress Shoes": "shoe",
               "Casual Shoes": "shoe", "Belts": "belt", "Bags": "bag", "Jewelry": "ring", "Eyewear": "glasses",
               "Scarves & Socks": "scarf", "Kitchen": "mug", "Living": "vase", "Lighting": "lamp",
               "Computing": "device", "Audio": "headset", "Mobile": "phone"}


@dataclass
class SynthOutput:
    """Paths and frames produced by the generator."""
    catalog: pd.DataFrame
    inventory: pd.DataFrame
    sessions: pd.DataFrame


def _build_catalog(n_skus: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create the SKU table, allocating SKUs to l3 categories proportionally to a popularity weight."""
    leaves = [(l1, l2, *spec) for l1, l2s in TAXONOMY.items() for l2, specs in l2s.items() for spec in specs]
    w = np.array([1.0 + 0.5 * rng.random() for _ in leaves])
    counts = np.maximum(8, np.round(w / w.sum() * n_skus).astype(int))
    while counts.sum() > n_skus:
        counts[np.argmax(counts)] -= 1
    while counts.sum() < n_skus:
        counts[np.argmin(counts)] += 1
    rows: list[dict[str, Any]] = []
    sid = 0
    for (l1, l2, l3, lo, hi, styles, multi), cnt in zip(leaves, counts):
        for _ in range(int(cnt)):
            style = styles[rng.integers(len(styles))]
            color = list(COLORS)[rng.integers(len(COLORS))]
            brand = BRANDS[l1][rng.integers(len(BRANDS[l1]))]
            price = float(np.round(lo + (hi - lo) * rng.beta(1.6, 2.4), 2))
            mlo, mhi = MARGIN_RANGE[l1]
            sizes = ("XS,S,M,L,XL" if l1 == "Apparel" else "7,8,9,10,11,12" if l1 == "Footwear" else "One Size")
            rows.append({"sku_id": f"SKU_{sid:04d}", "title": f"{brand} {color} {l3}", "brand": brand,
                         "category_l1": l1, "category_l2": l2, "category_l3": l3, "color": color,
                         "color_family": COLORS[color][1], "style_tag": style, "price": price,
                         "margin_pct": float(np.round(mlo + (mhi - mlo) * rng.random(), 3)),
                         "size_options": sizes, "is_multi_buy": bool(multi),
                         "popularity": float(np.exp(rng.normal(0, 0.9))),
                         "group_id": int(rng.integers(0, 6)),
                         "image_path": str(IMG_DIR / f"SKU_{sid:04d}.png")})
            sid += 1
    return pd.DataFrame(rows)


def _draw_shape(d: ImageDraw.ImageDraw, shape: str, rgb: tuple[int, int, int], dark: tuple[int, int, int]) -> None:
    """Draw a simple category silhouette centred on the 224px canvas."""
    o = {"fill": rgb, "outline": dark, "width": 3}
    if shape == "shirt":
        d.polygon([(62, 60), (92, 52), (132, 52), (162, 60), (190, 92), (170, 108), (158, 96), (158, 170), (66, 170), (66, 96), (54, 108), (34, 92)], **o)
    elif shape == "jacket":
        d.polygon([(60, 58), (92, 50), (132, 50), (164, 58), (194, 100), (174, 118), (160, 100), (160, 176), (64, 176), (64, 100), (50, 118), (30, 100)], **o)
        d.line([(112, 50), (112, 176)], fill=dark, width=3)
    elif shape == "pants":
        d.polygon([(70, 48), (154, 48), (164, 176), (122, 176), (112, 96), (102, 176), (60, 176)], **o)
    elif shape == "dress":
        d.polygon([(90, 48), (134, 48), (128, 100), (176, 178), (48, 178), (96, 100)], **o)
    elif shape == "shoe":
        d.rounded_rectangle([40, 96, 184, 150], 22, **o)
        d.rectangle([40, 140, 184, 158], fill=dark)
        d.rectangle([40, 70, 100, 110], **o)
    elif shape == "belt":
        d.rounded_rectangle([24, 98, 200, 126], 6, **o)
        d.rectangle([96, 90, 128, 134], outline=dark, width=4)
    elif shape == "bag":
        d.rounded_rectangle([50, 86, 174, 176], 10, **o)
        d.arc([78, 44, 146, 120], 180, 360, fill=dark, width=5)
    elif shape == "ring":
        d.ellipse([62, 62, 162, 162], outline=rgb, width=14)
        d.ellipse([100, 54, 124, 78], fill=dark)
    elif shape == "glasses":
        d.ellipse([34, 84, 106, 144], **o)
        d.ellipse([118, 84, 190, 144], **o)
        d.line([(106, 108), (118, 108)], fill=dark, width=4)
    elif shape == "scarf":
        d.polygon([(60, 56), (164, 56), (176, 100), (130, 100), (140, 180), (96, 180), (96, 100), (48, 100)], **o)
    elif shape == "mug":
        d.rounded_rectangle([58, 70, 150, 168], 12, **o)
        d.arc([136, 90, 186, 144], 270, 90, fill=dark, width=8)
    elif shape == "vase":
        d.polygon([(92, 48), (132, 48), (126, 82), (166, 130), (146, 178), (78, 178), (58, 130), (98, 82)], **o)
    elif shape == "lamp":
        d.polygon([(70, 50), (154, 50), (176, 112), (48, 112)], **o)
        d.rectangle([106, 112, 118, 168], fill=dark)
        d.rounded_rectangle([76, 166, 148, 180], 5, fill=dark)
    elif shape == "device":
        d.rounded_rectangle([36, 56, 188, 142], 8, **o)
        d.rectangle([48, 66, 176, 130], fill=(18, 22, 30))
        d.polygon([(22, 146), (202, 146), (190, 164), (34, 164)], fill=dark)
    elif shape == "headset":
        d.arc([48, 44, 176, 172], 180, 360, fill=dark, width=10)
        d.rounded_rectangle([40, 100, 76, 160], 10, **o)
        d.rounded_rectangle([148, 100, 184, 160], 10, **o)
    else:  # phone
        d.rounded_rectangle([70, 40, 154, 184], 14, **o)
        d.rectangle([78, 58, 146, 160], fill=(18, 22, 30))


def render_image(row: pd.Series, path: Any, size: int = 224) -> None:
    """Render one 224x224 product card: tinted background + pattern, silhouette, palette swatch, style badge."""
    rgb, fam = COLORS[row["color"]]
    bg = tuple(int(0.15 * c + 0.85 * 245) for c in rgb)
    dark = tuple(int(c * 0.55) for c in rgb)
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    style = row["style_tag"]
    pat = tuple(int(0.25 * c + 0.75 * 245) for c in rgb)
    if style == "Streetwear":
        for x in range(-size, size, 18):
            d.line([(x, size), (x + size, 0)], fill=pat, width=5)
    elif style == "Smart Casual":
        for x in range(0, size, 14):
            d.line([(x, 0), (x, size)], fill=pat, width=1)
    elif style == "Boho":
        for x in range(10, size, 24):
            for y in range(10, size, 24):
                d.ellipse([x, y, x + 8, y + 8], fill=pat)
    elif style == "Tech":
        for y in range(12, size, 20):
            d.line([(0, y), (size, y)], fill=pat, width=1)
            d.line([(y, 0), (y, size)], fill=pat, width=1)
    _draw_shape(d, SHAPE_BY_L2[row["category_l2"]], rgb, dark)
    font = ImageFont.load_default(size=13)
    big = ImageFont.load_default(size=15)
    d.rectangle([0, 190, size, size], fill=(250, 250, 250))
    d.text((8, 193), str(row["category_l3"]), fill=(20, 20, 20), font=big)
    d.text((8, 209), f"${row['price']:.0f}", fill=(60, 60, 60), font=font)
    for i, c in enumerate(FAMILY_COLORS[fam][:4]):  # palette swatch
        d.rectangle([size - 76 + i * 16, 196, size - 62 + i * 16, 210], fill=COLORS[c][0], outline=(120, 120, 120))
    d.rounded_rectangle([size - 98, 8, size - 8, 30], 8, fill=dark)
    d.text((size - 92, 11), style[:12], fill=(255, 255, 255), font=font)
    im.save(path)


def _build_inventory(cat: pd.DataFrame, cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Stock per SKU across 5 stores (with realistic stock-outs) plus the online warehouse."""
    rows = []
    stores = cfg["data"]["stores"]
    pop = cat["popularity"].to_numpy()
    for i, sku in enumerate(cat["sku_id"]):
        for s in stores:
            stock = 0 if rng.random() < cfg["data"]["store_stockout_rate"] else int(rng.poisson(2 + 4 * pop[i] / pop.mean()) + 1)
            rows.append((sku, s, stock))
        rows.append((sku, cfg["data"]["warehouse"], 0 if rng.random() < 0.02 else int(rng.integers(20, 400))))
    return pd.DataFrame(rows, columns=["sku_id", "location_id", "stock"])


def _build_sessions(cat: pd.DataFrame, cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Sample sequential baskets with chained complements, style/colour/group affinity and free-shipping bridging."""
    n = cfg["data"]["n_baskets"]
    by_l3 = {l3: g.index.to_numpy() for l3, g in cat.groupby("category_l3")}
    price, pop = cat["price"].to_numpy(), cat["popularity"].to_numpy()
    style, fam, grp = cat["style_tag"].to_numpy(), cat["color_family"].to_numpy(), cat["group_id"].to_numpy()
    multi = dict(zip(cat["category_l3"], cat["is_multi_buy"]))
    theme_names = list(THEMES)
    tw = np.array([THEMES[t][0] for t in theme_names]); tw /= tw.sum()
    lens = np.array([2, 3, 4, 5, 6]); lw = np.array([0.22, 0.30, 0.24, 0.15, 0.09])
    start = pd.Timestamp(cfg["data"]["start_date"])
    ts = np.sort(rng.random(n)) * cfg["data"]["n_days"]
    thresholds = cfg["data"]["free_shipping_thresholds"]
    stores = cfg["data"]["stores"]
    top_pop = np.argsort(-pop)[:300]
    rows = []
    for b in range(n):
        tname = theme_names[rng.choice(len(theme_names), p=tw)]
        _, styles, chain = THEMES[tname]
        bstyle, bfam, bgrp = styles[rng.integers(len(styles))], FAMILIES[rng.integers(5)], int(rng.integers(0, 6))
        thr = float(thresholds[rng.integers(len(thresholds))])
        length = int(rng.choice(lens, p=lw))
        pos = 0 if rng.random() < 0.55 else int(rng.integers(0, min(3, len(chain))))
        items: list[int] = []
        total = 0.0
        used: set[str] = set()
        tries = 0
        while len(items) < length:
            if items and rng.random() < 0.10:  # popularity noise item from anywhere
                cand = np.array([int(rng.choice(top_pop))])
                l3 = cat.at[cand[0], "category_l3"]
            else:
                if items:
                    r = rng.random()
                    if r < 0.62:
                        pos += 1
                    elif r < 0.85:
                        pos += 2
                    else:
                        pos = int(rng.integers(len(chain)))
                    if pos >= len(chain):
                        pos = int(rng.integers(len(chain)))
                l3 = chain[pos]
                if l3 in used and not multi[l3]:
                    tries += 1
                    if tries > 20:
                        break
                    continue
                cand = by_l3[l3]
            w = pop[cand] * np.where(style[cand] == bstyle, 4.0, 1.0) * np.where(fam[cand] == bfam, 2.0, 1.0) \
                * np.where(grp[cand] == bgrp, 3.0, 1.0)
            if items:
                w = w / (1.0 + price[cand] / (total + 20.0))
                gap = thr - total
                if gap > 0 and rng.random() < 0.5:
                    w = w * np.where((price[cand] >= gap) & (price[cand] <= gap * 1.8), 3.0, 1.0)
            pick = int(rng.choice(cand, p=w / w.sum()))
            if pick in items:
                continue
            items.append(pick); used.add(l3); total += float(price[pick])
        if len(items) < 2:
            continue
        rets = [int(rng.random() < (0.14 if cat.at[i, "category_l1"] in ("Apparel", "Footwear") else 0.05)) for i in items]
        negs = [int(x) for x in rng.choice(top_pop, 3, replace=False) if x not in items]
        mode = "BOPIS" if rng.random() < 0.3 else "SHIP_TO_HOME"
        rows.append({"session_id": f"S{b:06d}", "ts": start + pd.to_timedelta(float(ts[b]), unit="D"), "user_id": int(rng.integers(0, 9000)),
                     "theme": tname, "channel": ["web", "app", "store_kiosk"][int(rng.integers(3))],
                     "store_id": stores[int(rng.integers(len(stores)))], "fulfillment_mode": mode,
                     "free_ship_threshold": thr, "items": [cat.at[i, "sku_id"] for i in items],
                     "returns": rets, "negatives": [cat.at[i, "sku_id"] for i in negs]})
    return pd.DataFrame(rows)


def generate(cfg: dict[str, Any], render_images: bool = True) -> SynthOutput:
    """Generate and persist all synthetic data (parquet + PNG product cards)."""
    ensure_dirs()
    rng = np.random.default_rng(cfg["seed"])
    cat = _build_catalog(cfg["data"]["n_skus"], rng)
    inv = _build_inventory(cat, cfg, rng)
    ses = _build_sessions(cat, cfg, rng)
    cat.to_parquet(DATA_DIR / "catalog.parquet", index=False)
    inv.to_parquet(DATA_DIR / "inventory.parquet", index=False)
    ses.to_parquet(DATA_DIR / "sessions.parquet", index=False)
    log.info("catalog=%d skus | inventory=%d rows | sessions=%d baskets (avg %.2f items)",
             len(cat), len(inv), len(ses), ses["items"].map(len).mean())
    if render_images:
        for _, row in cat.iterrows():
            render_image(row, row["image_path"], cfg["data"]["image_size"])
        log.info("rendered %d product images -> %s", len(cat), IMG_DIR)
    return SynthOutput(cat, inv, ses)


if __name__ == "__main__":
    from src.utils.paths import load_config
    generate(load_config())
