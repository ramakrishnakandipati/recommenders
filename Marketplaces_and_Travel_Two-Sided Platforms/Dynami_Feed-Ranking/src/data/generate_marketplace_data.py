"""Synthetic two-sided marketplace (lodging + local experience + delivery) with biased logged feeds.

Outputs (outputs/data/): users.parquet, listings.parquet, impressions.parquet, feature_stats.json,
data_meta.json and images/{listing_id}.png (listing cards for the VLM).
"""
from __future__ import annotations

import json
import logging
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from src.config import load_settings, out_dir
from src.data.feature_store import CATEGORIES, METRO_NAMES, FeatureStore, compute_pair_raw
from src.utils.device import seed_all
from src.utils.h3_geo import METROS, parent, to_cell

log = logging.getLogger("datagen")

CAT_PRICE = {  # (low, high) base price in USD
    "hotel": (90, 420), "boutique_stay": (120, 520), "experience": (25, 220),
    "restaurant": (15, 95), "cafe": (8, 38), "delivery_kitchen": (12, 65),
}
CAT_QTY = {"hotel": 2.2, "boutique_stay": 2.0, "experience": 2.0, "restaurant": 2.2, "cafe": 1.6, "delivery_kitchen": 1.8}
CAT_COLOR = {"hotel": (54, 98, 160), "boutique_stay": (140, 80, 130), "experience": (40, 140, 110),
             "restaurant": (190, 90, 60), "cafe": (150, 110, 70), "delivery_kitchen": (200, 150, 50)}
DESC_GOOD = ["renovated", "rooftop", "fresh", "ocean view", "award-winning chef", "spotless", "stylish"]
DESC_BAD = ["basic", "dated", "no-frills", "limited menu", "cozy-but-worn"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# ground-truth funnel (also used by the policy simulator as the outcome oracle)
# ---------------------------------------------------------------------------
def true_funnel(raw: Dict[str, np.ndarray], L: pd.DataFrame, l_idx: np.ndarray, user_repeat: np.ndarray) -> Dict[str, np.ndarray]:
    """True conditional probabilities. p_click is P(click | examined)."""
    q = L["quality"].to_numpy()[l_idx]
    cold = L["is_cold"].to_numpy()[l_idx].astype(float)
    distressed = ((L["hours_to_expiry"].to_numpy()[l_idx] < 48)).astype(float)
    crate = L["cancel_rate"].to_numpy()[l_idx]
    urgent = (raw["lead_days"] < 3).astype(float)
    rel = 0.5 + 1.4 * raw["m1"] + 0.6 * raw["m2"] + 2.4 * (q - 0.5) - 0.7 * raw["price_gap"] - 0.13 * raw["dist_km"] + 0.35 * distressed * urgent - 0.1 * cold
    p_click = sigmoid(rel)
    p_book = sigmoid(-0.7 + 1.6 * (q - 0.5) - 0.6 * (raw["surge"] - 1) - 0.8 * raw["price_gap"] + 0.4 * raw["tier_match"] + 0.5 * distressed * urgent)
    p_cancel = sigmoid(-2.2 + 16.0 * (crate - 0.08) + 0.25 * np.log1p(raw["lead_days"]) + 0.3 * (raw["surge"] - 1))
    p_repeat = sigmoid(-1.6 + 4.0 * (q - 0.5) + 4.0 * (user_repeat - 0.3) - 6.0 * (crate - 0.08))
    price = L["base_price"].to_numpy()[l_idx]
    qty = np.array([CAT_QTY[CATEGORIES[c]] for c in range(len(CATEGORIES))])[L["cat_idx"].to_numpy()[l_idx]]
    return {"rel_logit": rel, "p_click": p_click, "p_book": p_book, "p_cancel": p_cancel, "p_repeat": p_repeat, "gmv_mean": price * qty}


def exam_prob(slot: np.ndarray, alpha: float) -> np.ndarray:
    """Position examination propensity, slot is 1-based."""
    return (1.0 / np.asarray(slot, dtype=float)) ** alpha


# ---------------------------------------------------------------------------
def _make_users(rng: np.random.Generator, cfg) -> pd.DataFrame:
    n = cfg.data.n_users
    metro = rng.integers(0, 4, n)
    c = np.array([METROS[METRO_NAMES[m]] for m in metro])
    lat, lon = c[:, 0] + rng.normal(0, 0.035, n), c[:, 1] + rng.normal(0, 0.04, n)
    tier = rng.choice(3, n, p=[0.35, 0.45, 0.20])
    pref1 = rng.integers(0, len(CATEGORIES), n)
    pref2 = (pref1 + rng.integers(1, len(CATEGORIES), n)) % len(CATEGORIES)
    hist = np.exp(rng.normal(5.2 + 0.7 * tier, 0.8, n))
    return pd.DataFrame({
        "user_id": np.arange(n), "metro_idx": metro, "metro": [METRO_NAMES[m] for m in metro], "lat": lat, "lon": lon,
        "h3": [to_cell(a, b, cfg.data.h3_res) for a, b in zip(lat, lon)], "tier": tier, "tier_name": np.array(["budget", "mid", "luxury"])[tier],
        "pref1": pref1, "pref2": pref2, "hist_gmv": hist, "repeat_prop": np.clip(rng.beta(2, 4, n), 0.01, 0.99),
        "price_sens": np.clip(1.0 - 0.45 * tier + rng.normal(0, 0.15, n), 0, 1.5),
    })


def _make_listings(rng: np.random.Generator, cfg) -> pd.DataFrame:
    n = cfg.data.n_listings
    metro = rng.integers(0, 4, n)
    cat = rng.choice(len(CATEGORIES), n, p=[0.16, 0.12, 0.14, 0.24, 0.16, 0.18])
    c = np.array([METROS[METRO_NAMES[m]] for m in metro])
    lat, lon = c[:, 0] + rng.normal(0, 0.035, n), c[:, 1] + rng.normal(0, 0.04, n)
    price = np.array([np.exp(rng.uniform(np.log(CAT_PRICE[CATEGORIES[k]][0]), np.log(CAT_PRICE[CATEGORIES[k]][1]))) for k in cat])
    logp = np.log(price)
    z = np.zeros(n)
    for k in range(len(CATEGORIES)):
        m = cat == k
        z[m] = (logp[m] - logp[m].mean()) / (logp[m].std() + 1e-9)
    ptier = np.digitize(z, [-0.43, 0.43])
    is_cold = np.zeros(n, bool)
    is_cold[rng.choice(n, int(n * cfg.data.cold_start_frac), replace=False)] = True
    quality = np.clip(rng.beta(4, 3, n), 0.05, 0.98)
    hist_impr = np.where(is_cold, rng.integers(0, 40, n), rng.integers(300, 4000, n) * (0.6 + quality))
    stay = cat <= 2
    inventory = np.where(stay, rng.integers(1, 12, n), rng.integers(3, 21, n))
    distressed = rng.random(n) < 0.15
    hours = np.where(distressed, rng.uniform(2, 47, n), rng.uniform(48, 320, n))
    take = rng.uniform(0.10, 0.28, n)
    sub_frac = np.where(rng.random(n) < 0.35, rng.uniform(0.02, 0.12, n), 0.0)
    ful = np.where(stay, rng.uniform(8, 25, n), rng.uniform(2.5, 7.5, n)) + 0.03 * price
    cancel_rate = np.clip(rng.beta(2, 20, n) + 0.06 * (1 - quality), 0.01, 0.30)
    accept_rate = np.clip(1 - cancel_rate * 0.6 - rng.beta(1, 15, n), 0.5, 1)
    quota_w = np.where(is_cold, 1.6, 1.0) * rng.uniform(0.6, 1.4, n)  # cold-start sellers get a higher per-capita floor
    quota = quota_w / quota_w.sum()
    sponsored = rng.random(n) < 0.25
    bid = np.where(sponsored, rng.uniform(0.2, 2.5, n), 0.0)
    imgq = np.clip(quality + rng.normal(0, 0.1, n), 0, 1)  # observable proxy (what a VLM would see)
    desc = []
    for i in range(n):
        good = [w for w in DESC_GOOD if rng.random() < quality[i] * 0.5]
        bad = [w for w in DESC_BAD if rng.random() < (1 - quality[i]) * 0.4]
        desc.append(f"{CATEGORIES[cat[i]].replace('_', ' ')} in {METRO_NAMES[metro[i]]}: " + ", ".join(good + bad or ["standard"]))
    df = pd.DataFrame({
        "listing_id": np.arange(n), "metro_idx": metro, "metro": [METRO_NAMES[m] for m in metro], "lat": lat, "lon": lon,
        "h3": [to_cell(a, b, cfg.data.h3_res) for a, b in zip(lat, lon)],
        "cat_idx": cat, "category": [CATEGORIES[k] for k in cat], "base_price": price, "price_z": z, "price_tier": ptier,
        "take_rate": take, "sub_frac": sub_frac, "subsidy": sub_frac * price, "ful_frac": ful / price, "fulfillment_cost": ful,
        "inventory": inventory, "hours_to_expiry": hours, "accept_rate": accept_rate, "cancel_rate": cancel_rate,
        "target_quota": quota, "is_cold": is_cold, "hist_impressions": hist_impr.astype(float), "quality": quality, "img_quality": imgq,
        "load": rng.uniform(0, 0.6, n), "sponsored": sponsored, "bid": bid, "description": desc,
    })
    df["h3_sub"] = [parent(h, cfg.data.h3_subzone_res) for h in df["h3"]]
    df["image_path"] = [str(out_dir("data/images") / f"{i}.png") for i in range(n)]
    return df


def _draw_card(row: pd.Series, rng: np.random.Generator) -> Image.Image:
    base = np.array(CAT_COLOR[row["category"]], float)
    q = float(row["quality"])
    s = 256
    yy, xx = np.mgrid[0:s, 0:s]
    grad = (0.55 + 0.45 * (1 - yy / s))[..., None] * base * (0.6 + 0.5 * q)
    img = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cat = row["category"]
    if cat in ("hotel", "boutique_stay"):
        for r in range(4):
            for c in range(3):
                d.rectangle([60 + c * 50, 60 + r * 36, 90 + c * 50, 84 + r * 36], fill=(255, 235, 150) if rng.random() < q else (70, 70, 80))
    elif cat == "experience":
        d.polygon([(30, 200), (110, 70), (190, 200)], fill=(250, 250, 250)); d.ellipse([170, 40, 220, 90], fill=(255, 220, 90))
    else:
        d.ellipse([70, 70, 190, 190], fill=(245, 245, 240)); d.ellipse([95, 95, 165, 165], outline=(190, 60, 60), width=4)
    d.rectangle([0, 214, s, s], fill=(20, 20, 24))
    d.text((8, 220), f"${row['base_price']:.0f}  {cat}", fill=(255, 255, 255))
    d.text((8, 236), f"id {int(row['listing_id'])}  {row['metro']}", fill=(180, 180, 190))
    if row["is_cold"]:
        d.rectangle([s - 52, 6, s - 6, 24], fill=(30, 160, 90)); d.text((s - 48, 9), "NEW", fill=(255, 255, 255))
    a = np.asarray(img, float)
    a += rng.normal(0, (1 - q) * 28, a.shape)  # low quality -> noisy
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return img.filter(ImageFilter.GaussianBlur((1 - q) * 2.6))


def _make_impressions(rng: np.random.Generator, cfg, U: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    slots, n_sess = cfg.data.slots, cfg.data.n_impressions // cfg.data.slots
    pop = (np.log1p(L["hist_impressions"].to_numpy()) / 8.0) + 0.3 * L["quality"].to_numpy()
    by_metro = {m: L.index[L["metro_idx"] == m].to_numpy() for m in range(4)}
    rows = {k: [] for k in ("session_id", "u", "l", "hour", "lead", "wk", "day", "logscore")}
    for s in range(n_sess):
        u = int(rng.integers(0, len(U)))
        pool = by_metro[int(U["metro_idx"].iloc[u])]
        w = np.exp(pop[pool] * 1.5); w /= w.sum()
        l = rng.choice(pool, slots, replace=False, p=w)
        day = int(s * 60 / n_sess)
        rows["session_id"].append(np.full(slots, s)); rows["u"].append(np.full(slots, u)); rows["l"].append(l)
        rows["hour"].append(np.full(slots, float(rng.choice([8, 9, 12, 13, 17, 18, 19, 20, 21, 22]) + rng.random())))
        rows["lead"].append(np.full(slots, float(min(30, rng.exponential(7)))))
        rows["wk"].append(np.full(slots, float(day % 7 >= 5))); rows["day"].append(np.full(slots, day))
        rows["logscore"].append(np.zeros(slots))
    d = {k: np.concatenate(v) for k, v in rows.items()}
    raw = compute_pair_raw(U, L, d["u"], d["l"], d["hour"], d["lead"], d["wk"])
    t = true_funnel(raw, L, d["l"], U["repeat_prop"].to_numpy()[d["u"]])
    # biased logging policy: popularity-heavy + noisy relevance, sorted per session
    score = 0.45 * t["rel_logit"] + 1.6 * pop[d["l"]] + rng.normal(0, 0.8, len(d["l"]))
    slot = np.zeros(len(score), int)
    explore = rng.random(n_sess) < 0.30  # 30% of sessions are randomised-order exploration traffic (identifies position effect)
    for s in range(n_sess):
        sl = slice(s * slots, (s + 1) * slots)
        order = rng.permutation(slots) if explore[s] else np.argsort(-score[sl])
        slot[sl][order] = np.arange(1, slots + 1)
    exam = exam_prob(slot, cfg.data.exam_alpha)
    examined = rng.random(len(slot)) < exam
    click = examined & (rng.random(len(slot)) < t["p_click"])
    book = click & (rng.random(len(slot)) < t["p_book"])
    cancel = book & (rng.random(len(slot)) < t["p_cancel"])
    completed = book & ~cancel
    qty = 1 + rng.poisson(np.maximum(0.05, np.array([CAT_QTY[CATEGORIES[c]] for c in range(len(CATEGORIES))])[L["cat_idx"].to_numpy()[d["l"]]] - 1))
    gmv = np.where(book, L["base_price"].to_numpy()[d["l"]] * qty * np.exp(rng.normal(0, 0.1, len(slot))), 0.0)
    take, sub, ful = (L[c].to_numpy()[d["l"]] for c in ("take_rate", "subsidy", "fulfillment_cost"))
    nm = np.where(completed, gmv * take - sub - ful, np.where(cancel, -0.2 * ful, 0.0))
    repeat = completed & (rng.random(len(slot)) < t["p_repeat"])
    return pd.DataFrame({
        "session_id": d["session_id"], "day": d["day"], "user_id": d["u"], "listing_id": d["l"], "slot": slot, "exam_prop": exam,
        "hour": d["hour"], "lead_days": d["lead"], "weekend": d["wk"], "dist_km": raw["dist_km"], "eta_min": raw["eta"], "surge": raw["surge"],
        "click": click.astype(np.int8), "book": book.astype(np.int8), "cancel": cancel.astype(np.int8), "completed": completed.astype(np.int8),
        "gmv": gmv, "net_margin": nm, "repeat": repeat.astype(np.int8),
    })


def generate(force: bool = False) -> Dict[str, pd.DataFrame]:
    cfg = load_settings()
    seed_all(cfg.seed)
    d = out_dir("data")
    if not force and (d / "impressions.parquet").exists():
        log.info("data exists; skipping (force=True to regenerate)")
        return {k: pd.read_parquet(d / f"{k}.parquet") for k in ("users", "listings", "impressions")}
    rng = np.random.default_rng(cfg.seed)
    U, L = _make_users(rng, cfg), _make_listings(rng, cfg)
    for _, r in L.iterrows():
        _draw_card(r, rng).save(r["image_path"])
    I = _make_impressions(rng, cfg, U, L)
    fs = FeatureStore(U, L)
    fs.save_stats(d)
    U.to_parquet(d / "users.parquet"); L.to_parquet(d / "listings.parquet"); I.to_parquet(d / "impressions.parquet")
    meta = {
        "n_users": len(U), "n_listings": len(L), "n_impressions": len(I), "cold_start_listings": int(L["is_cold"].sum()),
        "distressed_listings": int((L["hours_to_expiry"] < 48).sum()),
        "ctr": float(I["click"].mean()), "cvr_given_click": float(I["book"].sum() / max(1, I["click"].sum())),
        "cancel_given_book": float(I["cancel"].sum() / max(1, I["book"].sum())), "repeat_given_completed": float(I["repeat"].sum() / max(1, I["completed"].sum())),
        "ctr_by_slot": I.groupby("slot")["click"].mean().round(4).to_dict(), "seed": cfg.seed,
    }
    (d / "data_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("generated %s", {k: v for k, v in meta.items() if k != "ctr_by_slot"})
    return {"users": U, "listings": L, "impressions": I}


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    generate(force="--force" in sys.argv)
