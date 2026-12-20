"""Synthetic e-commerce catalog + anonymous session simulator with exact logged propensities."""
from __future__ import annotations
import json
from typing import Dict, List
import numpy as np
import pandas as pd
from .config import get_config, setup_logging, logger

# category -> collection -> sub-categories  (8 x 3 x 2 = 48 sub-categories, 24 collections = bandit arms)
TAXONOMY = {
    "Apparel": {"Streetwear": ["Hoodies", "Sneaker Tees"], "Workwear": ["Blazers", "Dress Shirts"], "Athleisure": ["Leggings", "Track Jackets"]},
    "Footwear": {"Running": ["Road Shoes", "Trail Shoes"], "Casual": ["Canvas Sneakers", "Loafers"], "Boots": ["Chelsea Boots", "Hiking Boots"]},
    "Electronics": {"Audio": ["Earbuds", "Speakers"], "Wearables": ["Smartwatches", "Fitness Bands"], "Gaming": ["Controllers", "Headsets"]},
    "Home & Kitchen": {"Cookware": ["Skillets", "Knife Sets"], "Decor": ["Wall Art", "Candles"], "Storage": ["Organizers", "Shelving"]},
    "Beauty": {"Skincare": ["Serums", "Moisturizers"], "Makeup": ["Lipstick", "Palettes"], "Haircare": ["Shampoo", "Styling Tools"]},
    "Sports & Outdoors": {"Camping": ["Tents", "Sleeping Bags"], "Fitness": ["Dumbbells", "Yoga Mats"], "Cycling": ["Helmets", "Bike Lights"]},
    "Toys & Games": {"Puzzles": ["Jigsaws", "Brain Teasers"], "Building": ["Brick Sets", "Model Kits"], "Board Games": ["Strategy Games", "Party Games"]},
    "Books & Media": {"Fiction": ["Thrillers", "Sci-Fi"], "Learning": ["Cookbooks", "Self-Help"], "Kids Books": ["Picture Books", "Early Readers"]},
}
UTM_SOURCES = ["tiktok", "google", "instagram", "facebook", "email", "direct"]
UTM_CAMPAIGNS = ["spring_sale", "brand_search", "influencer_drop", "retarget", "organic"]
REFERRERS = ["tiktok.com", "google.com", "instagram.com", "facebook.com", "mail", "none"]
DEVICES = ["ios", "android", "windows", "macos"]
GEOS = ["us-west", "us-east", "us-south", "eu-west", "eu-east", "uk", "apac", "latam"]
CTX_DIM = len(UTM_SOURCES) + len(UTM_CAMPAIGNS) + len(REFERRERS) + len(DEVICES) + len(GEOS) + 2 + 1  # 32
ACTIONS = ["pad", "view", "dwell_10s", "quick_add", "filter_click"]
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}
OUTCOMES = ["immediate_bounce", "engaged_click", "add_to_cart", "first_session_purchase"]


def encode_context(ctx: Dict) -> np.ndarray:
    """Passive context -> fixed 32-d feature vector x_t (one-hots + cyclic hour + bias)."""
    x = np.zeros(CTX_DIM, dtype=np.float32)
    o = 0
    for vocab, key in [(UTM_SOURCES, "utm_source"), (UTM_CAMPAIGNS, "utm_campaign"), (REFERRERS, "referrer"),
                       (DEVICES, "device_os"), (GEOS, "geo_region")]:
        v = ctx.get(key) or ctx.get({"device_os": "device", "geo_region": "geo"}.get(key, key))
        if v in vocab:
            x[o + vocab.index(v)] = 1.0
        o += len(vocab)
    h = float(ctx.get("hour_of_day", ctx.get("hour", 12)) or 0)
    x[o] = np.sin(2 * np.pi * h / 24); x[o + 1] = np.cos(2 * np.pi * h / 24); x[o + 2] = 1.0
    return x


def item_structure():
    """Flat list of (category, collection, subcat) with collection (arm) ids."""
    rows, arm = [], 0
    for cat, cols in TAXONOMY.items():
        for col, subs in cols.items():
            for s in subs:
                rows.append((cat, col, s, arm))
            arm += 1
    return rows


def _intent_matrix(rng, n_cat):
    return rng.normal(0, 1.6, size=(CTX_DIM, n_cat)).astype(np.float32)


def generate_catalog(cfg=None):
    cfg = cfg or get_config()
    rng = np.random.default_rng(cfg.seed)
    n, d = cfg.data["n_items"], cfg.data["emb_dim"]
    struct = item_structure()
    cats = list(TAXONOMY.keys())
    cat_c = rng.normal(size=(len(cats), d)); col_c = rng.normal(size=(24, d)); sub_c = rng.normal(size=(len(struct), d))
    cat_margin = dict(zip(cats, rng.uniform(0.12, 0.45, len(cats))))
    rows, embs = [], []
    colors = ["black", "white", "navy", "olive", "red", "beige", "grey"]; mats = ["cotton", "leather", "steel", "plastic", "wool", "ceramic"]
    for i in range(n):
        si = i % len(struct)
        cat, col, sub, arm = struct[si]
        ci = cats.index(cat)
        e = 1.0 * cat_c[ci] + 1.0 * col_c[arm] + 1.3 * sub_c[si] + 0.7 * rng.normal(size=d)
        embs.append(e / np.linalg.norm(e))
        price = float(np.round(np.exp(rng.normal(3.6, 0.7)), 2))
        rows.append(dict(item_id=i + 1, name="%s #%d" % (sub, i), category=cat, collection=col, sub_category=sub, arm=arm,
                         price=price, margin=float(np.round(np.clip(cat_margin[cat] + rng.normal(0, 0.04), 0.05, 0.6), 3)),
                         attributes=json.dumps({"color": str(rng.choice(colors)), "material": str(rng.choice(mats)),
                                                "tier": str(rng.choice(["value", "mid", "premium"]))}),
                         popularity=float(rng.pareto(1.5) + 1), tags=json.dumps([])))
    return pd.DataFrame(rows), np.asarray(embs, dtype=np.float32)


def _softmax(z, t=1.0):
    z = z / t; z = z - z.max(); e = np.exp(z); return e / e.sum()


def generate_sessions(items: pd.DataFrame, cfg=None):
    cfg = cfg or get_config()
    rng = np.random.default_rng(cfg.seed + 1)
    rew = cfg.reward
    cats = list(TAXONOMY.keys()); K = 24
    W = _intent_matrix(np.random.default_rng(cfg.seed + 7), len(cats))        # true context -> category intent
    W_log = W + np.random.default_rng(cfg.seed + 8).normal(0, 1.0, W.shape)    # behaviour policy's imperfect belief
    by_sub = {s: g.item_id.values for s, g in items.groupby("sub_category")}
    by_cat = {c: g.item_id.values for c, g in items.groupby("category")}
    arm_cat = items.drop_duplicates("arm").set_index("arm")["category"].to_dict()
    arm_subs = items.groupby("arm")["sub_category"].agg(lambda s: sorted(set(s))).to_dict()
    sub_cat = items.drop_duplicates("sub_category").set_index("sub_category")["category"].to_dict()
    margin = items.set_index("item_id")["margin"].to_dict()
    all_ids = items.item_id.values
    arm_cat_idx = np.array([cats.index(arm_cat[a]) for a in range(K)])
    # hot sources: tiktok/instagram mobile browse impulsively
    rows = []
    for sid in range(cfg.data["n_sessions"]):
        ctx = dict(utm_source=str(rng.choice(UTM_SOURCES, p=[.22, .28, .16, .1, .1, .14])),
                   utm_campaign=str(rng.choice(UTM_CAMPAIGNS)), referrer=None, device_os=str(rng.choice(DEVICES, p=[.3, .35, .2, .15])),
                   geo_region=str(rng.choice(GEOS)), hour_of_day=int(rng.integers(0, 24)))
        ctx["referrer"] = REFERRERS[UTM_SOURCES.index(ctx["utm_source"])] if rng.random() < .85 else str(rng.choice(REFERRERS))
        x = encode_context(ctx)
        p_cat = _softmax(x @ W, 0.8)
        icat = cats[int(rng.choice(len(cats), p=p_cat))]
        isub = str(rng.choice([s for a in range(K) if arm_cat[a] == icat for s in arm_subs[a]]))
        # logging policy: softmax over arm scores from its (noisy) belief
        s_arm = np.array([ (x @ W_log)[arm_cat_idx[a]] for a in range(K)])
        pi = 0.55 * _softmax(s_arm, 1.0) + 0.45 / K   # exploratory behaviour policy -> full support for OPE
        arm = int(rng.choice(K, p=pi)); prop = float(pi[arm])
        full = isub in arm_subs[arm]; cat_m = arm_cat[arm] == icat
        mobile = ctx["device_os"] in ("ios", "android")
        p_click = 0.12 + 0.50 * full + 0.22 * (cat_m and not full) - 0.04 * mobile
        engaged = rng.random() < p_click
        events: List[List] = []
        outcome, mg = "immediate_bounce", 0.0
        if engaged:
            outcome = "engaged_click"
            n_ev = int(rng.integers(3, 9)); t = 0.0
            for j in range(n_ev):
                r = rng.random()
                pool = by_sub[isub] if r < .68 else (by_cat[icat] if r < .90 else all_ids)
                it = int(rng.choice(pool))
                a = rng.random()
                act = "view"
                if r < .68 and a < .35: act = "dwell_10s"
                if r < .68 and a > .87: act = "quick_add"
                if a > .96: act = "filter_click"
                t += float(rng.exponential(12.0))
                events.append([it, act, round(t, 1)])
            atc = [e for e in events if e[1] == "quick_add"]
            if atc or rng.random() < .05:
                outcome = "add_to_cart"
                if rng.random() < (0.28 if not mobile else 0.2):
                    outcome = "first_session_purchase"
                    mg = float(margin[(atc[0][0] if atc else events[0][0])])
        reward = {"immediate_bounce": rew["bounce"], "engaged_click": rew["engaged_click"], "add_to_cart": rew["add_to_cart"],
                  "first_session_purchase": rew["purchase_margin_mult"] * mg}[outcome]
        rows.append(dict(session_id="s%06d" % sid, ts=sid, **ctx, logged_arm=arm, propensity=prop, outcome=outcome,
                         bounce=int(outcome == "immediate_bounce"), purchase=int(outcome == "first_session_purchase"),
                         atc=int(outcome in ("add_to_cart", "first_session_purchase")), margin=mg, reward=float(reward),
                         intent_sub=isub, intent_cat=icat, events=json.dumps(events)))
    df = pd.DataFrame(rows)
    n = len(df); df["split"] = np.where(np.arange(n) < .7 * n, "train", np.where(np.arange(n) < .85 * n, "val", "test"))
    return df


def main():
    cfg = get_config(); setup_logging("data_generator.log")
    items, emb = generate_catalog(cfg)
    sess = generate_sessions(items, cfg)
    d = cfg.sub("data")
    items.to_parquet(d / "catalog.parquet"); np.save(d / "item_embeddings.npy", emb); sess.to_parquet(d / "sessions.parquet")
    summary = {"n_items": len(items), "n_sessions": len(sess), "bounce_rate": float(sess.bounce.mean()), "atc_rate": float(sess.atc.mean()),
               "cvr": float(sess.purchase.mean()), "mean_propensity": float(sess.propensity.mean())}
    (d / "data_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("data generated: %s" % summary)


if __name__ == "__main__":
    main()
