"""Synthetic fashion & lifestyle catalog with true zero-click cold-start SKUs.

Generative story (so content *can* predict affinity, but imperfectly):
  * every SKU has a latent style mixture (dominant style + a secondary one);
  * image palette/pattern/silhouette, text wording and price are noisy functions of it;
  * user-item affinity = style match + category preference + price fit;
  * warm interactions are sampled from that affinity; cold SKUs get none.
The latent affinity of cold SKUs is saved separately for offline Recall@K only.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from config import settings
from src.utils.logger import get_logger

log = get_logger("data")

STYLES = settings.STYLES
CATS = settings.CATEGORIES
S = len(STYLES)

# style -> palette (RGB), pattern, brands, vocabulary
PALETTES: Dict[str, List[Tuple[int, int, int]]] = {
    "Minimalist": [(236, 230, 220), (200, 196, 190), (120, 120, 122), (30, 30, 32), (245, 245, 245)],
    "Streetwear": [(220, 40, 45), (250, 205, 40), (60, 230, 120), (20, 20, 20), (255, 110, 30)],
    "Outdoor/Techwear": [(85, 100, 60), (40, 70, 50), (230, 120, 30), (35, 50, 80), (110, 100, 85)],
    "Classic Formal": [(25, 35, 70), (60, 60, 65), (120, 30, 45), (190, 150, 100), (235, 232, 225)],
    "Athleisure": [(20, 160, 170), (130, 60, 190), (245, 100, 150), (110, 120, 130), (80, 200, 120)],
}
PATTERNS = {"Minimalist": "solid", "Streetwear": "blocks", "Outdoor/Techwear": "camo",
            "Classic Formal": "pinstripe", "Athleisure": "sidestripe"}
BRANDS = {
    "Minimalist": ["Nord & Co", "Plain Theory", "Arden Studio"],
    "Streetwear": ["Kickline", "Voltage", "Blockhaus"],
    "Outdoor/Techwear": ["Summit Lab", "Ridgeline", "TrailForge"],
    "Classic Formal": ["Harlow & Pike", "Wexford", "Bellamy"],
    "Athleisure": ["Flexora", "PulseWear", "Stride+"],
}
STYLE_WORDS = {
    "Minimalist": ["clean-lined", "understated", "neutral", "essential", "refined"],
    "Streetwear": ["bold", "graphic", "oversized", "urban", "statement"],
    "Outdoor/Techwear": ["waterproof", "ripstop", "trail-ready", "technical", "durable"],
    "Classic Formal": ["tailored", "timeless", "polished", "heritage", "structured"],
    "Athleisure": ["stretch", "breathable", "performance", "moisture-wicking", "flexible"],
}
CAT_ITEMS = {
    "Tops": ["tee", "shirt", "knit sweater", "hoodie", "polo"],
    "Bottoms": ["trousers", "joggers", "shorts", "chinos", "cargo pants"],
    "Outerwear": ["jacket", "coat", "parka", "blazer", "windbreaker"],
    "Footwear": ["sneakers", "boots", "loafers", "trail shoes", "runners"],
    "Accessories": ["watch", "belt", "cap", "scarf", "sunglasses"],
    "Bags": ["backpack", "tote", "messenger bag", "duffel", "crossbody"],
}
CAT_BASE_PRICE = {"Tops": 45, "Bottoms": 70, "Outerwear": 160, "Footwear": 110, "Accessories": 40, "Bags": 90}
STYLE_PRICE_MULT = {"Minimalist": 1.1, "Streetwear": 1.0, "Outdoor/Techwear": 1.25,
                    "Classic Formal": 1.45, "Athleisure": 0.9}
SIZES = ["XS", "S", "M", "L", "XL"]
TOTAL_DAYS = 180


# ---------------------------------------------------------------- image rendering
def _jitter(c: Tuple[int, int, int], rng: np.random.Generator, amt: int = 18) -> Tuple[int, int, int]:
    return tuple(int(np.clip(v + rng.integers(-amt, amt + 1), 0, 255)) for v in c)  # type: ignore


def _silhouette(cat: str, rng: np.random.Generator) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """Return shapes as ('poly'|'ellipse'|'rect', coords) in 256x256 space."""
    j = lambda v: float(v + rng.integers(-6, 7))
    if cat == "Tops":
        return [("poly", [(j(70), j(60)), (j(105), j(50)), (j(151), j(50)), (j(186), j(60)), (j(220), j(110)),
                          (j(195), j(128)), (j(180), j(105)), (j(180), j(215)), (j(76), j(215)),
                          (j(76), j(105)), (j(61), j(128)), (j(36), j(110))])]
    if cat == "Bottoms":
        return [("poly", [(j(80), j(40)), (j(176), j(40)), (j(186), j(220)), (j(138), j(220)), (j(128), j(110)),
                          (j(118), j(220)), (j(70), j(220))])]
    if cat == "Outerwear":
        return [("poly", [(j(66), j(48)), (j(112), j(40)), (j(128), j(70)), (j(144), j(40)), (j(190), j(48)),
                          (j(226), j(130)), (j(204), j(145)), (j(192), j(120)), (j(196), j(230)),
                          (j(60), j(230)), (j(64), j(120)), (j(52), j(145)), (j(30), j(130))])]
    if cat == "Footwear":
        return [("poly", [(j(40), j(150)), (j(100), j(140)), (j(120), j(100)), (j(150), j(110)), (j(200), j(150)),
                          (j(228), j(165)), (j(228), j(195)), (j(40), j(195))])]
    if cat == "Accessories":
        return [("ellipse", [78, 78, 178, 178]), ("rect", [118, 30, 138, 78]), ("rect", [118, 178, 138, 226])]
    # Bags
    return [("rect", [60, 90, 196, 210]), ("ellipse", [90, 40, 166, 130])]


def render_product_image(style_mix: np.ndarray, category: str, seed: int, badge: bool = True) -> Image.Image:
    """Render a 256x256 studio image whose look follows the latent style mixture."""
    rng = np.random.default_rng(seed)
    order = np.argsort(-style_mix)
    style = STYLES[order[0]] if rng.random() < 0.85 else STYLES[order[1]]
    palette = PALETTES[style]
    base = _jitter(palette[rng.integers(len(palette))], rng)
    accent = _jitter(palette[rng.integers(len(palette))], rng, 25)

    # studio backdrop: soft vertical gradient
    yy = np.linspace(0, 1, 256)[:, None, None]
    top, bot = np.array([246, 246, 248]), np.array([218, 220, 226])
    bg = (top * (1 - yy) + bot * yy) * np.ones((256, 256, 3))
    img = Image.fromarray(bg.astype(np.uint8))
    d = ImageDraw.Draw(img)

    # shadow
    d.ellipse([50, 228, 206, 244], fill=(200, 202, 208))
    img = img.filter(ImageFilter.GaussianBlur(1.2))

    # garment mask
    mask = Image.new("L", (256, 256), 0)
    md = ImageDraw.Draw(mask)
    for kind, coords in _silhouette(category, rng):
        if kind == "poly":
            md.polygon(coords, fill=255)
        elif kind == "ellipse":
            md.ellipse(coords, fill=255)
        else:
            md.rectangle(coords, fill=255)

    # pattern layer
    layer = np.zeros((256, 256, 3), dtype=np.float32)
    layer[:] = base
    pat = PATTERNS[style]
    xs, ys = np.meshgrid(np.arange(256), np.arange(256))
    if pat == "pinstripe":
        layer[(xs % 14) < 2] = np.array(accent) * 0.5 + 100
    elif pat == "blocks":
        layer[(ys > 120) & (xs < 128)] = accent
        layer[(ys <= 120) & (xs >= 128)] = _jitter(palette[rng.integers(len(palette))], rng)
    elif pat == "camo":
        blobs = rng.random((8, 8))
        blobs = np.kron(blobs, np.ones((32, 32)))
        layer[blobs > 0.6] = accent
        layer[blobs < 0.25] = np.array(base) * 0.7
    elif pat == "sidestripe":
        layer[(xs > 100) & (xs < 118)] = accent
        layer[(xs > 138) & (xs < 156)] = accent
    # fabric texture
    layer += rng.normal(0, 4 if style == "Minimalist" else 7, layer.shape)
    # soft shading
    layer *= (0.88 + 0.12 * np.sin(xs / 256.0 * np.pi))[..., None]
    layer = np.clip(layer, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(layer), (0, 0), mask)

    # outline + badge
    d = ImageDraw.Draw(img)
    edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 40 else 0)
    img.paste(Image.new("RGB", (256, 256), (40, 40, 44)), (0, 0), edge)
    if badge:
        d.rectangle([6, 6, 6 + 7 * len(category) + 8, 22], fill=(30, 30, 34))
        d.text((10, 9), category.upper(), fill=(240, 240, 240))
    return img


# ---------------------------------------------------------------- tables
@dataclass
class CatalogData:
    users: pd.DataFrame
    catalog: pd.DataFrame
    interactions: pd.DataFrame
    ground_truth: pd.DataFrame
    cold_affinity: np.ndarray  # (n_users, n_cold) true affinity, columns follow catalog cold order


def _dirichlet_peaked(rng: np.random.Generator, n: int, peak: float = 6.0) -> np.ndarray:
    """Style mixtures with one dominant style (concentration on a random index)."""
    out = np.zeros((n, S))
    for i in range(n):
        alpha = np.full(S, 0.35)
        alpha[rng.integers(S)] = peak
        out[i] = rng.dirichlet(alpha)
    return out


def _make_users(rng: np.random.Generator) -> pd.DataFrame:
    n = settings.N_USERS
    aff = _dirichlet_peaked(rng, n, 5.0)
    cat_pref = rng.dirichlet(np.full(len(CATS), 2.0), size=n)
    df = pd.DataFrame({"user_id": np.arange(n)})
    for k, s in enumerate(STYLES):
        df[f"aff_{k}"] = aff[:, k]
    for k, c in enumerate(CATS):
        df[f"cat_{k}"] = cat_pref[:, k]
    df["price_sensitivity"] = rng.beta(2, 2, n)
    df["size_idx"] = rng.integers(0, len(SIZES), n)
    df["dominant_style"] = [STYLES[i] for i in aff.argmax(1)]
    return df


def _make_skus(rng: np.random.Generator, n: int, start_id: int, cold: bool) -> pd.DataFrame:
    mix = _dirichlet_peaked(rng, n, 7.0)
    dom = mix.argmax(1)
    cats = rng.integers(0, len(CATS), n)
    rows = []
    for i in range(n):
        style = STYLES[dom[i]]
        cat = CATS[cats[i]]
        brand = BRANDS[style][rng.integers(3)] if rng.random() < 0.8 else rng.choice(
            [b for v in BRANDS.values() for b in v])
        item = CAT_ITEMS[cat][rng.integers(5)]
        words = STYLE_WORDS[style]
        # text carries style only part of the time (sparse-text cold start)
        if rng.random() < 0.55:
            adj = words[rng.integers(len(words))]
            desc = f"A {adj} {item} from {brand}. Built for everyday wear with a {words[rng.integers(len(words))]} feel."
        else:
            adj = ["new", "classic", "everyday", "versatile"][rng.integers(4)]
            desc = f"A {adj} {item} from {brand}. Available in multiple sizes."
        title = f"{brand} {adj.title()} {item.title()}"
        price = float(np.clip(CAT_BASE_PRICE[cat] * STYLE_PRICE_MULT[style] * rng.lognormal(0, 0.25), 9, 600))
        age = int(rng.integers(0, 7)) if cold else int(rng.integers(30, 181))
        rows.append({
            "sku_id": start_id + i, "title": title, "brand": brand, "category": cat, "description": desc,
            "price": round(price, 2), "margin_pct": round(float(rng.uniform(0.25, 0.65)), 3),
            "inventory": int(rng.integers(20, 250)), "age_days": age,
            "publish_month": int((12 * (1 - age / 365.0)) % 12) + 1, "is_cold_start": cold,
            "pop_bias": float(rng.lognormal(0, 0.4)),
            **{f"latent_{k}": float(mix[i, k]) for k in range(S)},
            "image_path": f"images/sku_{start_id + i}.png",
        })
    return pd.DataFrame(rows)


def _true_affinity(users: pd.DataFrame, items: pd.DataFrame) -> np.ndarray:
    """(n_users, n_items) latent affinity = style + category + price fit."""
    ua = users[[f"aff_{k}" for k in range(S)]].to_numpy()
    ia = items[[f"latent_{k}" for k in range(S)]].to_numpy()
    style = 4.0 * ua @ ia.T
    uc = users[[f"cat_{k}" for k in range(len(CATS))]].to_numpy()
    cat_idx = items["category"].map({c: i for i, c in enumerate(CATS)}).to_numpy()
    catp = 1.2 * np.log(uc[:, cat_idx] * len(CATS) + 1e-3)
    rel_price = np.log(items["price"].to_numpy() / items["category"].map(CAT_BASE_PRICE).to_numpy())
    price = -1.5 * users["price_sensitivity"].to_numpy()[:, None] * np.maximum(rel_price, 0)[None, :]
    return style + catp + price


def _simulate_interactions(rng: np.random.Generator, users: pd.DataFrame, warm: pd.DataFrame) -> pd.DataFrame:
    score = _true_affinity(users, warm) + np.log(warm["pop_bias"].to_numpy())[None, :]
    logits = score * 1.0
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    n_views = 150
    mu, sd = float(score.mean()), float(score.std())
    pub_day = (TOTAL_DAYS - warm["age_days"].to_numpy())
    rows = []
    sku_ids = warm["sku_id"].to_numpy()
    for u in range(len(users)):
        items = rng.choice(len(warm), size=n_views, p=p[u])
        sc = score[u, items]
        p_click = 1 / (1 + np.exp(-(0.8 * sc - 2.0)))
        click = rng.random(n_views) < p_click
        zs = (sc - mu) / sd                      # conversion also depends on affinity (so pCVR is learnable)
        cart = click & (rng.random(n_views) < 1 / (1 + np.exp(-(1.0 * zs - 0.6))))
        purchase = cart & (rng.random(n_views) < 1 / (1 + np.exp(-(1.0 * zs - 0.2))))
        day = np.array([rng.integers(pub_day[i], TOTAL_DAYS) for i in items])
        rows.append(pd.DataFrame({"user_id": u, "sku_id": sku_ids[items], "day": day,
                                  "click": click.astype(np.int8), "cart": cart.astype(np.int8),
                                  "purchase": purchase.astype(np.int8)}))
    inter = pd.concat(rows, ignore_index=True).sort_values(["user_id", "day"]).reset_index(drop=True)
    return inter


def generate_catalog(force: bool = False) -> CatalogData:
    """Generate (or load) the full synthetic dataset under outputs/data/."""
    files = [settings.F_USERS, settings.F_CATALOG, settings.F_INTERACTIONS, settings.F_GROUND_TRUTH,
             settings.DATA_DIR / "cold_start_affinity.npy"]
    if not force and all(f.exists() for f in files):
        return load_catalog()

    settings.seed_everything()
    rng = np.random.default_rng(settings.SEED)
    log.info("Generating synthetic catalog: %d users, %d warm, %d cold SKUs",
             settings.N_USERS, settings.N_WARM_SKUS, settings.N_COLD_SKUS)
    users = _make_users(rng)
    warm = _make_skus(rng, settings.N_WARM_SKUS, 0, cold=False)
    cold = _make_skus(rng, settings.N_COLD_SKUS, settings.N_WARM_SKUS, cold=True)

    inter = _simulate_interactions(rng, users, warm)
    agg = inter.groupby("sku_id").agg(views=("click", "size"), clicks=("click", "sum"),
                                      add_to_carts=("cart", "sum"), purchases=("purchase", "sum"))
    warm = warm.merge(agg, left_on="sku_id", right_index=True, how="left").fillna(
        {"views": 0, "clicks": 0, "add_to_carts": 0, "purchases": 0})
    for c in ["views", "clicks", "add_to_carts", "purchases"]:
        cold[c] = 0
        warm[c] = warm[c].astype(int)
    catalog = pd.concat([warm, cold], ignore_index=True)

    # hard guarantee: cold SKUs have zero history anywhere
    assert catalog.loc[catalog.is_cold_start, ["views", "clicks", "add_to_carts", "purchases"]].to_numpy().sum() == 0
    assert not inter["sku_id"].isin(cold["sku_id"]).any()

    cold_aff = _true_affinity(users, cold)
    gt = cold[["sku_id", "category"] + [f"latent_{k}" for k in range(S)]].copy()
    gt["dominant_style"] = [STYLES[i] for i in cold[[f"latent_{k}" for k in range(S)]].to_numpy().argmax(1)]

    # product studio images
    for _, r in catalog.iterrows():
        mix = np.array([r[f"latent_{k}"] for k in range(S)])
        render_product_image(mix, r["category"], seed=settings.SEED * 1000 + int(r["sku_id"])).save(
            settings.DATA_DIR / r["image_path"])

    # drop latent columns from the public catalog of cold SKUs (kept only in ground truth)
    latent_cols = [f"latent_{k}" for k in range(S)]
    catalog["eval_style_label"] = [STYLES[i] for i in catalog[latent_cols].to_numpy().argmax(1)]
    catalog.loc[catalog.is_cold_start, latent_cols] = np.nan

    users.to_parquet(settings.F_USERS)
    catalog.to_parquet(settings.F_CATALOG)
    inter.to_parquet(settings.F_INTERACTIONS)
    gt.to_parquet(settings.F_GROUND_TRUTH)
    np.save(settings.DATA_DIR / "cold_start_affinity.npy", cold_aff.astype(np.float32))
    log.info("Catalog saved: %d catalog rows, %d interactions, %d images",
             len(catalog), len(inter), len(catalog))
    return CatalogData(users, catalog, inter, gt, cold_aff)


def load_catalog() -> CatalogData:
    return CatalogData(
        users=pd.read_parquet(settings.F_USERS),
        catalog=pd.read_parquet(settings.F_CATALOG),
        interactions=pd.read_parquet(settings.F_INTERACTIONS),
        ground_truth=pd.read_parquet(settings.F_GROUND_TRUTH),
        cold_affinity=np.load(settings.DATA_DIR / "cold_start_affinity.npy"),
    )


def user_feature_matrix(users: pd.DataFrame) -> np.ndarray:
    """(n_users, 5+6+1+5) numeric user profile features (style aff, cat pref, price sens, size one-hot)."""
    aff = users[[f"aff_{k}" for k in range(S)]].to_numpy()
    cat = users[[f"cat_{k}" for k in range(len(CATS))]].to_numpy()
    ps = users[["price_sensitivity"]].to_numpy()
    size = np.eye(len(SIZES))[users["size_idx"].to_numpy()]
    return np.hstack([aff, cat, ps, size]).astype(np.float32)


if __name__ == "__main__":
    generate_catalog(force=True)
