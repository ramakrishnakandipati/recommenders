"""Synthetic B2B travel marketplace: accounts, catalog, bundle sessions and logged bandit data.

The generator PLANTS a known causal structure (heterogeneous treatment effects, price sensitivity,
cross-vertical synergies). True per-arm expected rewards are stored in ``oracle_*`` columns of the bandit
logs. They are used ONLY for validation (true policy value, regret, CATE correlation) and never as model
inputs.

Run:  python -m src.data.synthetic_generator
"""
from __future__ import annotations

import json
import math
import time
from typing import Dict

import numpy as np
import pandas as pd

from config.settings import (ARM_DISCOUNT, ARMS, FEATURES, HUB_LIST, HUBS, INDUSTRIES, MARGIN_FLOOR, POLICIES,
                             SIZES, get_settings)
from src.data import feature_store as fs
from src.data.pricing_rules import POLICY_CAPS, bundle_totals, margin_after_discount, max_discount, trip_value

ACT_CATS = ["city_tour", "fine_dining", "team_building", "conference_pass", "wellness", "airport_experience"]
CITY_PRICE = {"NYC": 1.3, "LON": 1.25, "SFO": 1.3, "SIN": 1.1, "DXB": 1.0, "PAR": 1.2, "TYO": 1.1, "CHI": 1.0}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _haversine(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------------------------------ accounts
def build_accounts(rng, n: int):
    size = rng.choice(3, n, p=[0.55, 0.33, 0.12])
    pol = np.array([rng.choice(3, p=p) for p in ([[0.2, 0.4, 0.4], [0.3, 0.5, 0.2], [0.5, 0.4, 0.1]][s] for s in size)])
    ind = rng.integers(0, len(INDUSTRIES), n)
    quarterly = np.exp(rng.normal(np.log(np.array([30e3, 150e3, 900e3]))[size], 0.5))
    rem_ratio = rng.beta(2.0, 2.5, n)
    a_true = np.clip(rng.beta(2, 3, n) + 0.05 * size, 0.02, 0.95)
    conv_true = np.clip(rng.beta(2, 4, n) + 0.04 * size, 0.02, 0.9)
    lam = np.array([2.0, 6.0, 18.0])[size] * np.exp(rng.normal(0, 0.6, n))
    sessions = rng.poisson(lam)
    obs_attach = np.where(sessions > 0, rng.binomial(sessions, a_true) / np.maximum(sessions, 1), 0.0)
    obs_conv = np.where(sessions > 0, rng.binomial(sessions, conv_true) / np.maximum(sessions, 1), 0.0)
    sparsity = np.exp(-sessions / 8.0)
    hist_ndr = np.clip(1.0 + 0.04 * size + rng.normal(0.0, 0.14, n), 0.6, 1.6)
    adopt_p = np.clip(0.12 + 0.18 * size + 0.5 * (a_true - 0.3), 0.02, 0.9)
    bits = (rng.random((n, 4)) < adopt_p[:, None]).astype(int)
    mask = (bits * (1 << np.arange(4))).sum(1)
    eps_ps = rng.normal(0, 0.45, n)
    acc = pd.DataFrame({
        "account_id": [f"ACC{i:05d}" for i in range(n)],
        "company_size": [SIZES[i] for i in size], "industry": [INDUSTRIES[i] for i in ind],
        "policy_tier": [POLICIES[i] for i in pol],
        "quarterly_budget_usd": quarterly.round(2), "remaining_budget_usd": (quarterly * rem_ratio).round(2),
        "historical_ndr": hist_ndr.round(4),
        "adopted_features": [[f for f, b in zip(FEATURES, row) if b] for row in bits],
        "adopted_mask": mask, "telemetry_sessions": sessions,
        "observed_attach_rate": obs_attach.round(4), "observed_conv_rate": obs_conv.round(4),
        "telemetry_sparsity_score": sparsity.round(4),
    })
    price_sens = sigmoid(1.0 * (pol == 0) - 0.6 * (pol == 2) + 1.5 * (1 - rem_ratio) - 0.35 * size + eps_ps - 0.3)
    oracle = pd.DataFrame({"account_id": acc.account_id, "a_true": a_true, "conv_true": conv_true,
                           "price_sens": price_sens})
    return acc, oracle


# ------------------------------------------------------------------------------------------ catalog
def _elig(price_key: float, pol_cap: str, values, cabin=None):
    out = {}
    for p, name in enumerate(["strict", "standard", "flex"]):
        cap = POLICY_CAPS[p]
        ok = values <= cap[pol_cap]
        if cabin is not None:
            ok = ok & (cabin <= cap["cabin"])
        out[f"elig_{name}"] = ok.astype(int)
    return out


def build_catalog(rng, n: int):
    nh = len(HUB_LIST)
    lat = np.array([HUBS[h][0] for h in HUB_LIST])
    lon = np.array([HUBS[h][1] for h in HUB_LIST])
    peak = np.array([fs.HUB_PEAK[h] for h in HUB_LIST])
    # hotels
    city = rng.integers(0, nh, n)
    star = rng.choice([2, 3, 4, 5], n, p=[0.15, 0.35, 0.35, 0.15])
    price = np.array([90, 90, 90, 140, 210, 350])[star] * np.array([CITY_PRICE[h] for h in HUB_LIST])[city] \
        * np.exp(rng.normal(0, 0.15, n))
    margin = rng.uniform(0.28, 0.40, n)
    hotels = pd.DataFrame({
        "item_id": [f"H{i:04d}" for i in range(n)], "city": [HUB_LIST[i] for i in city],
        "lat": lat[city] + rng.normal(0, 0.05, n), "lon": lon[city] + rng.normal(0, 0.05, n),
        "star": star, "rating": np.clip(rng.normal(3.6 + 0.2 * (star - 3), 0.4), 2.5, 5.0).round(2),
        "base_price": price.round(2), "supplier_net_rate": (price * (1 - margin)).round(2), "margin_pct": margin.round(4),
        "occupancy_per_room": rng.choice([1, 2, 2, 2, 3, 4], n), "rooms_available": rng.integers(3, 41, n),
        "min_stay_nights": rng.choice([1, 1, 1, 2, 3], n),
        "seasonal_demand_index": np.exp(rng.normal(0, 0.15, n)).round(3), "peak_month": peak[city],
        "preferred": rng.random(n) < 0.3, **_elig(0, "hotel", price),
    })
    hotels["vec"] = list(fs.hotel_vectors(city, star, (price - 200) / 120, rng.normal(size=(n, fs.EMB_DIM))))
    # flights: guarantee coverage of every ordered hub pair
    pairs = [(o, d) for o in range(nh) for d in range(nh) if o != d]
    sel = [p for p in pairs for _ in range(n // len(pairs))]
    sel += [pairs[i] for i in rng.integers(0, len(pairs), n - len(sel))]
    org = np.array([p[0] for p in sel])
    dst = np.array([p[1] for p in sel])
    dist = _haversine(lat[org], lon[org], lat[dst], lon[dst])
    cabin = rng.choice([0, 1, 2], n, p=[0.7, 0.2, 0.1])
    stops = rng.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1])
    fare = (120 + 0.09 * dist) * np.array([1.0, 1.7, 3.2])[cabin] * (1 - 0.05 * stops) * np.exp(rng.normal(0, 0.12, n))
    fm = rng.uniform(0.14, 0.24, n)
    flights = pd.DataFrame({
        "item_id": [f"F{i:04d}" for i in range(n)], "origin": [HUB_LIST[i] for i in org], "city": [HUB_LIST[i] for i in dst],
        "lat": lat[dst], "lon": lon[dst], "cabin": cabin, "stops": stops,
        "duration_hr": (dist / 800 + 1 + stops * 1.5).round(2), "depart_hour": rng.integers(5, 23, n),
        "base_price": fare.round(2), "supplier_net_rate": (fare * (1 - fm)).round(2), "margin_pct": fm.round(4),
        "seats_available": rng.integers(2, 61, n),
        "seasonal_demand_index": np.exp(rng.normal(0, 0.15, n)).round(3), "peak_month": peak[dst],
        "preferred": rng.random(n) < 0.3, **_elig(0, "fare", fare, cabin=cabin),
    })
    flights["vec"] = list(fs.flight_vectors(dst, cabin, (fare - 600) / 500, rng.normal(size=(n, fs.EMB_DIM))))
    # activities
    city = rng.integers(0, nh, n)
    cat = rng.integers(0, len(ACT_CATS), n)
    price = np.array([60, 130, 110, 190, 90, 70])[cat] * np.exp(rng.normal(0, 0.3, n)) * \
        np.array([CITY_PRICE[h] for h in HUB_LIST])[city] ** 0.5
    am = rng.uniform(0.35, 0.50, n)
    acts = pd.DataFrame({
        "item_id": [f"A{i:04d}" for i in range(n)], "city": [HUB_LIST[i] for i in city],
        "lat": lat[city] + rng.normal(0, 0.05, n), "lon": lon[city] + rng.normal(0, 0.05, n),
        "category": cat, "category_name": [ACT_CATS[i] for i in cat],
        "duration_hr": rng.choice([1, 2, 3, 4, 6, 8], n), "base_price": price.round(2),
        "supplier_net_rate": (price * (1 - am)).round(2), "margin_pct": am.round(4),
        "group_capacity": rng.integers(6, 81, n), "min_trip_days": np.where(cat == 2, 2, rng.choice([1, 1, 2], n)),
        "team_friendly": np.isin(cat, [2, 3, 1]).astype(int),
        "seasonal_demand_index": np.exp(rng.normal(0, 0.15, n)).round(3), "peak_month": peak[city],
        "preferred": rng.random(n) < 0.3, **_elig(0, "activity", price),
    })
    acts["vec"] = list(fs.activity_vectors(city, cat, (price - 100) / 60, rng.normal(size=(n, fs.EMB_DIM))))
    return hotels, flights, acts


# ------------------------------------------------------------------------------------------ helpers
def _sample_pool(rng, pools: Dict[int, np.ndarray], keys: np.ndarray) -> np.ndarray:
    out = np.empty(len(keys), dtype=int)
    for k, arr in pools.items():
        m = keys == k
        if m.any():
            out[m] = rng.choice(arr, size=int(m.sum()))
    return out


def _trip_context(rng, n: int):
    o = rng.integers(0, len(HUB_LIST), n)
    d = (o + rng.integers(1, len(HUB_LIST), n)) % len(HUB_LIST)
    duration = np.clip(rng.geometric(0.25, n), 1, 14)
    party = np.clip(rng.geometric(0.4, n), 1, 10)
    month = rng.integers(1, 13, n)
    dow = rng.integers(0, 7, n)
    lead = rng.integers(1, 91, n)
    return o, d, duration, party, month, dow, lead


# ------------------------------------------------------------------------------------------ sessions
def build_sessions(rng, acc, oracle, hotels, flights, acts, n: int) -> pd.DataFrame:
    aidx = rng.integers(0, len(acc), n)
    o, d, duration, party, month, dow, lead = _trip_context(rng, n)
    h_pools = {c: np.where(hotels.city.values == HUB_LIST[c])[0] for c in range(len(HUB_LIST))}
    a_pools = {c: np.where(acts.city.values == HUB_LIST[c])[0] for c in range(len(HUB_LIST))}
    f_pools = {}
    for oi in range(len(HUB_LIST)):
        for di in range(len(HUB_LIST)):
            if oi != di:
                f_pools[oi * 8 + di] = np.where((flights.origin.values == HUB_LIST[oi]) & (flights.city.values == HUB_LIST[di]))[0]
    hi = _sample_pool(rng, h_pools, d)
    ai = _sample_pool(rng, a_pools, d)
    fi = _sample_pool(rng, f_pools, o * 8 + d)
    disc = rng.choice([0.0, 0.08, 0.10, 0.12, 0.15], n, p=[0.4, 0.15, 0.15, 0.15, 0.15])
    size = acc.company_size.map({s: i for i, s in enumerate(SIZES)}).values[aidx]
    pol = acc.policy_tier.map({s: i for i, s in enumerate(POLICIES)}).values[aidx]
    remaining = acc.remaining_budget_usd.values[aidx]
    a_true = oracle.a_true.values[aidx]
    ps = oracle.price_sens.values[aidx]
    H, F, A = hotels.iloc[hi], flights.iloc[fi], acts.iloc[ai]
    retail, supplier = bundle_totals(H.base_price.values, H.supplier_net_rate.values, H.occupancy_per_room.values,
                                     F.base_price.values, F.supplier_net_rate.values, A.base_price.values,
                                     A.supplier_net_rate.values, duration, party)
    star, cabin = H.star.values, F.cabin.values
    tgt = np.array([3.0, 4.0, 4.5])[pol]
    elig_cols = np.array([["elig_strict", "elig_standard", "elig_flex"][p] for p in range(3)])
    el = lambda df: np.where(pol == 0, df.elig_strict.values, np.where(pol == 1, df.elig_standard.values, df.elig_flex.values))
    u = -1.0 + 2.0 * (a_true - 0.4) - 0.6 * np.abs(star - tgt)
    u -= 0.9 * ((1 - el(H)) + (1 - el(F)) + (1 - el(A)))
    u += 0.4 * (H.rating.values - 3.8) + 0.2 * H.preferred.values + 0.2 * F.preferred.values
    syn1 = np.where(((star >= 4) & (cabin >= 1)) | ((star <= 3) & (cabin == 0)), 0.5, -0.3)
    syn2 = 0.5 * A.team_friendly.values * (party >= 4) + 0.3 * ((A.duration_hr.values <= 3) & (duration <= 3))
    syn3 = -1.8 * np.maximum(0.0, retail / (remaining + 1.0) - 0.4)
    season = fs.season_index(d, month)
    u += syn1 + syn2 + syn3 + 0.3 * (season - 1.0) * 2 - 0.35 * (F.stops.values) + disc * 10.0 * ps
    p_book = sigmoid(u)
    booked = (rng.random(n) < p_book).astype(int)
    m_after = margin_after_discount(retail, supplier, disc) + rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "account_id": acc.account_id.values[aidx], "origin": [HUB_LIST[i] for i in o], "destination": [HUB_LIST[i] for i in d],
        "duration": duration, "party": party, "month": month, "dow": dow, "lead_days": lead,
        "hotel_id": H.item_id.values, "flight_id": F.item_id.values, "activity_id": A.item_id.values,
        "discount_pct": disc, "retail_total": retail.round(2), "booked": booked,
        "realized_margin_pct": m_after, "oracle_p_book": p_book,
    })


# ------------------------------------------------------------------------------------------ bandit logs
def build_bandit_logs(rng, acc, oracle, n: int, w) -> pd.DataFrame:
    s = get_settings()
    wt = np.sqrt(acc.telemetry_sessions.values + 1.0)
    aidx = rng.choice(len(acc), n, p=wt / wt.sum())
    o, d, duration, party, month, dow, lead = _trip_context(rng, n)
    size = acc.company_size.map({s_: i for i, s_ in enumerate(SIZES)}).values[aidx]
    pol = acc.policy_tier.map({s_: i for i, s_ in enumerate(POLICIES)}).values[aidx]
    hist = acc.historical_ndr.values[aidx]
    quarterly = acc.quarterly_budget_usd.values[aidx]
    rem_ratio = acc.remaining_budget_usd.values[aidx] / quarterly
    mask = acc.adopted_mask.values[aidx]
    n_adopt = sum(((mask >> j) & 1) for j in range(4))
    gap = (4 - n_adopt) / 4.0
    a_true = oracle.a_true.values[aidx]
    base_conv = oracle.conv_true.values[aidx]
    ps = oracle.price_sens.values[aidx]
    V = trip_value(duration, party)
    season = fs.season_index(d, month)
    m0 = np.clip(rng.normal(0.27, 0.03, n), 0.20, 0.34)

    # --- true conversion / adoption / NDR structure --------------------------------------
    base_logit = -1.9 + 2.0 * (base_conv - 0.25) * 2.2 + 0.25 * size - 0.04 * duration + 0.6 * (season - 1.0)
    lift = np.zeros((n, 4))
    lift[:, 1] = 0.35 + 0.35 * (party >= 4) + 0.25 * (duration >= 5) - 0.2 * (size == 0)
    lift[:, 2] = 3.2 * ps - 0.5
    lift[:, 3] = 0.15 + 0.3 * gap
    p = sigmoid(base_logit[:, None] + lift)
    disc = np.array([ARM_DISCOUNT[a] for a in range(4)])[None, :].repeat(n, 0)
    dmax = max_discount(np.ones(n), (1 - m0), MARGIN_FLOOR)
    disc = np.minimum(disc, dmax[:, None])
    marg_pct = np.where(disc > 0, 1.0 - (1 - m0)[:, None] / (1 - disc), m0[:, None])
    r_logit = -2.0 + 2.0 * (a_true - 0.4) + 0.8 * gap
    radd = np.zeros((n, 4))
    radd[:, 1], radd[:, 2], radd[:, 3] = 0.3 * (duration >= 5), 0.05, 0.9 * gap + 0.1
    q_cond = sigmoid(r_logit[:, None] + radd)
    q = p * q_cond
    risk = np.clip((1.25 - hist) / 0.5, 0.0, 1.6)
    sz = (0.8 + 0.2 * size)
    tau = np.zeros((n, 4))
    tau[:, 1] = sz * (0.05 * (risk - 0.3) + 0.01 * (party >= 4))
    tau[:, 2] = sz * (0.07 * (risk - 0.35) + 0.02 * ps - 0.02)
    tau[:, 3] = sz * (0.03 * (risk - 0.25) + 0.02 * gap)
    Em = p * V[:, None] * marg_pct
    mu = w[0] * Em / 100.0 + w[1] * q + w[2] * tau

    # --- logging policy (known propensities) -----------------------------------------------
    logits = np.stack([0.5 - 0.3 * size, 0.3 * size + 0.2 * (party >= 4), 0.4 * (pol == 0) + 0.3 * (1 - rem_ratio),
                       0.4 * gap], 1)
    e = np.exp(logits - logits.max(1, keepdims=True))
    sm = e / e.sum(1, keepdims=True)
    prop = 0.6 * sm + 0.4 * 0.25
    cum = prop.cumsum(1)
    arm = (rng.random(n)[:, None] > cum).sum(1).clip(0, 3)
    ar = np.arange(n)

    # --- realised outcomes -----------------------------------------------------------------
    conv = (rng.random(n) < p[ar, arm]).astype(int)
    net_margin = conv * V * marg_pct[ar, arm] * np.exp(rng.normal(0, 0.1, n))
    adopt = conv * (rng.random(n) < q_cond[ar, arm]).astype(int)
    ndr90 = hist + tau[ar, arm] + rng.normal(0, 0.06, n)
    reward = w[0] * net_margin / 100.0 + w[1] * adopt + w[2] * (ndr90 - hist)

    # --- oracle binary-treatment CATE (T = arm>0) under the logging mixture ---------------
    wt_t = prop[:, 1:] / prop[:, 1:].sum(1, keepdims=True)
    cate_ndr = (wt_t * tau[:, 1:]).sum(1)
    cate_adopt = (wt_t * (q[:, 1:] - q[:, [0]])).sum(1)
    df = pd.DataFrame({
        "event_id": np.arange(n), "account_id": acc.account_id.values[aidx],
        "origin": [HUB_LIST[i] for i in o], "destination": [HUB_LIST[i] for i in d],
        "duration": duration, "party": party, "month": month, "dow": dow, "lead_days": lead,
        "arm": arm, "arm_name": [ARMS[a] for a in arm], "propensity": prop[ar, arm],
        "converted": conv, "net_margin": net_margin.round(2), "feature_adopted": adopt,
        "ndr_90d": ndr90.round(4), "ndr_lift": (ndr90 - hist).round(4), "reward": reward,
        "trip_value": V, "margin_pct_realized": np.where(conv > 0, marg_pct[ar, arm], np.nan),
        "oracle_cate_ndr": cate_ndr, "oracle_cate_adopt": cate_adopt, "oracle_best_arm": mu.argmax(1),
    })
    for a in range(4):
        df[f"prop_{a}"] = prop[:, a]
        df[f"oracle_mu_{a}"] = mu[:, a]
    return df


# ------------------------------------------------------------------------------------------ main
def generate(seed: int | None = None, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    s = get_settings()
    rng = np.random.default_rng(s.seed if seed is None else seed)
    t0 = time.time()
    acc, oracle = build_accounts(rng, s.n_accounts)
    hotels, flights, acts = build_catalog(rng, s.n_items)
    sessions = build_sessions(rng, acc, oracle, hotels, flights, acts, s.n_sessions)
    logs = build_bandit_logs(rng, acc, oracle, s.n_logs, (s.w_margin, s.w_adopt, s.w_ndr))
    out = {"accounts": acc, "oracle_accounts": oracle, "hotels": hotels, "flights": flights, "activities": acts,
           "bundle_sessions": sessions, "bandit_logs": logs}
    for k, df in out.items():
        df.to_parquet(s.data_dir / f"{k}.parquet", index=False)
    if verbose:
        print(f"[generator] wrote {len(out)} parquet files to {s.data_dir} in {time.time() - t0:.1f}s")
        for k, df in out.items():
            print(f"  {k:<16}{len(df):>8} rows")
        print("  arm share (logged):", logs.arm.value_counts(normalize=True).sort_index().round(3).to_dict())
        print("  oracle best-arm share:", logs.oracle_best_arm.value_counts(normalize=True).sort_index().round(3).to_dict())
        print("  share oracle CATE(ndr)<=0 (sure things):", round(float((logs.oracle_cate_ndr <= 0).mean()), 3))
        print("  session booking rate:", round(float(sessions.booked.mean()), 3),
              "| conversion rate:", round(float(logs.converted.mean()), 3),
              "| min realised margin pct:", round(float(logs.margin_pct_realized.min()), 3))
    return out


if __name__ == "__main__":
    generate()
