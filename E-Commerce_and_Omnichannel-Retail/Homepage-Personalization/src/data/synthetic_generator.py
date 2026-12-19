"""Synthetic omnichannel retail data: users, stores, SKUs, sessions and funnel events.

Labels are drawn from a latent preference model (long-term category/brand affinity,
real-time session intent, price fit, discount sensitivity) so models can learn real signal.
Cold-start SKUs (``is_new_arrival``) never appear in the training window.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np

log = logging.getLogger("omni.data")

CATEGORY_NAMES = ["Electronics", "Appliances", "Furniture", "Apparel", "Footwear", "Beauty",
                  "Grocery", "Toys", "Sports", "Books", "Home Decor", "Pet Supplies"]
DURABLE_CATEGORIES = (0, 1, 2)
SEGMENTS = ["power_shopper", "bargain_hunter", "omnichannel_bopis", "new_cold_start_user"]
N_REGIONS = 5
N_DAYS = 90


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Generate the full synthetic dataset as a dict of numpy arrays and metadata."""
    d = cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    nU, nI, nC, nB, nS, nE = (d["n_users"], d["n_items"], d["n_categories"], d["n_brands"],
                              d["n_stores"], d["n_events"])
    K, mm_dim = d["seq_len"], d["mm_dim"]

    # ------------------------------------------------------------------ stores
    store_region = rng.integers(0, N_REGIONS, nS)

    # ------------------------------------------------------------------ items
    item_cat = rng.integers(0, nC, nI)
    item_sub = item_cat * 4 + rng.integers(0, 4, nI)
    brand_home = np.arange(nB) % nC
    item_brand = np.empty(nI, dtype=np.int64)
    for i in range(nI):
        if rng.random() < 0.7:
            cands = np.where(brand_home == item_cat[i])[0]
            item_brand[i] = rng.choice(cands) if len(cands) else rng.integers(0, nB)
        else:
            item_brand[i] = rng.integers(0, nB)
    cat_price_mu = rng.uniform(2.5, 6.0, nC)
    cat_price_mu[list(DURABLE_CATEGORIES)] += 1.5
    price = np.exp(rng.normal(cat_price_mu[item_cat], 0.5)).round(2)
    # price tier within category (0 budget / 1 mid / 2 premium)
    item_tier = np.zeros(nI, dtype=np.int64)
    for c in range(nC):
        m = item_cat == c
        q = np.quantile(price[m], [1 / 3, 2 / 3])
        item_tier[m] = np.digitize(price[m], q)
    discount = np.clip(rng.beta(1.5, 6, nI), 0, 0.7).round(3)
    margin = np.clip(rng.normal(0.30, 0.10, nI) - 0.3 * discount, 0.03, 0.7).round(3)
    return_risk = np.clip(rng.beta(2, 12, nI) + np.isin(item_cat, [3, 4]) * 0.12, 0, 0.9).round(3)
    is_new = np.zeros(nI, dtype=bool)
    is_new[rng.choice(nI, int(nI * d["cold_start_item_frac"]), replace=False)] = True
    cat_cent = rng.normal(size=(nC, mm_dim))
    sub_off = rng.normal(size=(nC * 4, mm_dim)) * 0.5
    mm = cat_cent[item_cat] + sub_off[item_sub] + rng.normal(size=(nI, mm_dim)) * 0.6
    mm = (mm / np.linalg.norm(mm, axis=1, keepdims=True)).astype(np.float32)
    wh_stock = np.where(rng.random(nI) < 0.08, 0, rng.integers(1, 500, nI)).astype(np.int32)
    store_stock = np.where(rng.random((nS, nI)) < 0.35, rng.integers(1, 30, (nS, nI)), 0).astype(np.int16)
    ship_ok = rng.random((nI, N_REGIONS)) > 0.04
    ship_ok[np.isin(item_cat, [2]), :] &= rng.random((int((item_cat == 2).sum()), N_REGIONS)) > 0.25
    durable = np.isin(item_cat, DURABLE_CATEGORIES)
    pop = 1.0 / np.power(rng.permutation(nI) + 1.0, 0.8)

    # ------------------------------------------------------------------ users
    seg = rng.choice(4, nU, p=[0.25, 0.30, 0.30, 0.15])
    aff_true = rng.dirichlet(np.full(nC, 0.35), nU).astype(np.float32)
    brand_true = rng.dirichlet(np.full(nB, 0.15), nU).astype(np.float32)
    price_tier = np.where(seg == 1, rng.choice(3, nU, p=[0.6, 0.3, 0.1]),
                          rng.choice(3, nU, p=[0.2, 0.45, 0.35]))
    online_ratio = np.clip(np.where(seg == 2, rng.beta(2, 6, nU), rng.beta(5, 2, nU)), 0.02, 0.98)
    user_return_rate = np.clip(rng.beta(2, 14, nU), 0, 0.8)
    has_local_store = ((seg == 2) | (rng.random(nU) < 0.6)).astype(np.int64)
    user_store = rng.integers(0, nS, nU)
    user_device = rng.integers(0, 3, nU)
    cold_user = seg == 3
    aff_obs = np.where(cold_user[:, None], 1.0 / nC, aff_true).astype(np.float32)
    brand_obs = np.where(cold_user[:, None], 1.0 / nB, brand_true).astype(np.float32)
    activity = np.where(seg == 0, 3.0, np.where(seg == 3, 0.4, 1.0))

    # ------------------------------------------------------------------ events
    ts = np.sort(rng.uniform(0, N_DAYS, nE))
    train_end = int(nE * (1 - d["val_frac"] - d["test_frac"]))
    u = rng.choice(nU, nE, p=activity / activity.sum())
    cold_row = seg[u] == 3
    cum_a = np.cumsum(aff_true[u], axis=1)
    c1 = np.minimum((cum_a < rng.random((nE, 1))).sum(1), nC - 1)
    shift = rng.random(nE) < 0.4
    c2 = np.where(shift, (c1 + rng.integers(1, nC, nE)) % nC, c1)
    L = rng.integers(0, K + 1, nE)
    L = np.where(cold_row, rng.integers(0, 3, nE), L)

    cat_items = [np.where(item_cat == c)[0] for c in range(nC)]
    cum_warm, cum_all = [], []
    for c in range(nC):
        w = pop[cat_items[c]]
        cum_all.append(np.cumsum(w))
        cum_warm.append(np.cumsum(np.where(is_new[cat_items[c]], 0.0, w)))

    def sample_items(cats: np.ndarray, allow_cold: np.ndarray) -> np.ndarray:
        out = np.zeros(len(cats), dtype=np.int64)
        for c in range(nC):
            for cold_ok, cum in ((True, cum_all[c]), (False, cum_warm[c])):
                idx = np.where((cats == c) & (allow_cold == cold_ok))[0]
                if len(idx):
                    j = np.searchsorted(cum, rng.random(len(idx)) * cum[-1])
                    out[idx] = cat_items[c][np.minimum(j, len(cat_items[c]) - 1)]
        return out

    no_cold = np.zeros(nE, dtype=bool)
    hist = np.zeros((nE, K), dtype=np.int64)  # item+1, 0 = pad; left padded, newest last
    for pos in range(K):
        age = K - 1 - pos  # 0 = newest
        valid = age < L
        n_shift_part = np.where(shift, L // 2, 0)  # newest n_shift_part items are from c2
        cats = np.where(age < n_shift_part, c2, c1)
        hist[:, pos] = np.where(valid, sample_items(cats, no_cold) + 1, 0)

    r = rng.random(nE)
    rand_cat = rng.integers(0, nC, nE)
    u_cat = np.minimum((cum_a < rng.random((nE, 1))).sum(1), nC - 1)
    tgt_cat = np.where(r < 0.45, c2, np.where(r < 0.70, u_cat, rand_cat))
    allow_cold = np.arange(nE) >= train_end
    item = sample_items(tgt_cat, allow_cold)

    # contexts
    device = np.where(rng.random(nE) < 0.7, user_device[u], rng.integers(0, 3, nE))
    tod = rng.integers(0, 4, nE)
    chan = np.where(rng.random(nE) < online_ratio[u], rng.integers(0, 2, nE), 2)

    # latent click model
    affz = np.minimum(aff_true[u, item_cat[item]] * nC, 4.0)
    bz = np.minimum(brand_true[u, item_brand[item]] * nB, 4.0)
    intent_match = (item_cat[item] == c2).astype(np.float32)
    price_fit = -0.7 * np.abs(price_tier[u] - item_tier[item])
    disc_effect = 3.0 * discount[item] * np.where(seg[u] == 1, 1.6, 0.6)
    click_logit = -3.7 + 0.9 * affz + 0.35 * bz + 1.6 * intent_match + price_fit + disc_effect \
        + 0.15 * (pop[item] / pop.max()) * 4 + rng.normal(0, 0.4, nE)
    click = rng.random(nE) < _sigmoid(click_logit)
    atc_logit = -1.5 + 2.0 * discount[item] + 0.3 * affz + 0.4 * (seg[u] == 0) + rng.normal(0, 0.3, nE)
    atc = click & (rng.random(nE) < _sigmoid(atc_logit))
    stock_local = store_stock[user_store[u], item] > 0
    pur_logit = -0.7 + 1.5 * discount[item] + 0.4 * stock_local + 0.3 * (1 - online_ratio[u]) \
        + 0.3 * (seg[u] == 0) - 0.3 * price_tier[u] * (item_tier[item] > price_tier[u])
    purchase = atc & (rng.random(nE) < _sigmoid(pur_logit))
    rtn_logit = -3.0 + 5.0 * return_risk[item] + 4.0 * user_return_rate[u] + rng.normal(0, 0.3, nE)
    ret = purchase & (rng.random(nE) < _sigmoid(rtn_logit))
    rep_logit = -1.1 + 0.9 * click + 0.9 * purchase - 0.8 * ret + 0.5 * (seg[u] == 0) \
        + 0.4 * intent_match + 0.5 * affz / 4 + rng.normal(0, 0.3, nE)
    repeat7 = rng.random(nE) < _sigmoid(rep_logit)

    ev = dict(user=u, item=item, ts=ts, hist=hist, hist_len=L, device=device, tod=tod, chan=chan,
              click=click.astype(np.float32), atc=atc.astype(np.float32),
              purchase=purchase.astype(np.float32), ret=ret.astype(np.float32),
              repeat7=repeat7.astype(np.float32), intent_cat=c2)
    log.info("Events: %d | click %.3f atc %.3f purchase %.3f return|purchase %.3f repeat7 %.3f",
             nE, click.mean(), atc.mean(), purchase.mean(), ret.sum() / max(purchase.sum(), 1),
             repeat7.mean())

    n_val = int(nE * d["val_frac"])
    split = np.zeros(nE, dtype=np.int8)
    split[train_end:train_end + n_val] = 1
    split[train_end + n_val:] = 2

    return dict(
        cfg_dims=dict(n_users=nU, n_items=nI, n_cat=nC, n_brand=nB, n_store=nS, mm_dim=mm_dim, K=K,
                      n_sub=nC * 4, n_regions=N_REGIONS, n_days=N_DAYS),
        category_names=CATEGORY_NAMES, segment_names=SEGMENTS,
        store_region=store_region,
        item=dict(cat=item_cat, sub=item_sub, brand=item_brand, price=price, tier=item_tier,
                  discount=discount, margin=margin, return_risk=return_risk, is_new=is_new, mm=mm,
                  wh_stock=wh_stock, store_stock=store_stock, ship_ok=ship_ok, durable=durable, pop=pop),
        user=dict(seg=seg, aff=aff_obs, brand_aff=brand_obs, aff_true=aff_true, price_tier=price_tier,
                  online_ratio=online_ratio.astype(np.float32),
                  return_rate=user_return_rate.astype(np.float32), has_local_store=has_local_store,
                  store=user_store, device=user_device, region=store_region[user_store]),
        events=ev, split=split,
    )


def save_dataset(data: Dict[str, Any], path: Path) -> None:
    """Pickle the dataset to disk."""
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_dataset(path: Path) -> Dict[str, Any]:
    """Load a pickled dataset."""
    with open(path, "rb") as f:
        return pickle.load(f)
