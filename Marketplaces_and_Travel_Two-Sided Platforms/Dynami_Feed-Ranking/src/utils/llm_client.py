"""OpenAI-compatible client for a local qwen3-vl-30b-a3b-instruct server, with deterministic mock fallback."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from src.config import load_settings

log = logging.getLogger("llm")

WEIGHT_KEYS = ["w_ctr", "w_margin", "w_gmv", "w_repeat", "lambda_eta", "fairness_strength", "liquidity_boost", "diversity_lambda"]
WEIGHT_BOUNDS = {k: (0.0, 1.0) for k in WEIGHT_KEYS}


def normalize_base_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


def extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON from an LLM reply, tolerating code fences, prose and trailing commas."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("no JSON object in reply")
    body = re.sub(r",\s*([}\]])", r"\1", t[s : e + 1])
    return json.loads(body)


def clamp_weights(w: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, (lo, hi) in WEIGHT_BOUNDS.items():
        if k in w:
            try:
                out[k] = float(min(hi, max(lo, float(w[k]))))
            except (TypeError, ValueError):
                continue
    return out


def _b64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


class LLMClient:
    """Sync + async chat client. Falls back to mock mode if the endpoint is unreachable."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, force_mock: bool = False) -> None:
        cfg = load_settings()["llm"]
        self.base_url = normalize_base_url(base_url or cfg["base_url"])
        self.model = model or cfg["model"]
        self.timeout = float(cfg["timeout_s"])
        self.probe_timeout = float(cfg["probe_timeout_s"])
        self.force_mock = force_mock
        self._live: Optional[bool] = None
        self._probed_at = 0.0

    # ---- connectivity -------------------------------------------------
    def is_live(self, max_age_s: float = 30.0) -> bool:
        if self.force_mock:
            return False
        if self._live is not None and time.time() - self._probed_at < max_age_s:
            return self._live
        try:
            r = httpx.get(f"{self.base_url}/models", timeout=self.probe_timeout)
            ids = [m.get("id", "") for m in r.json().get("data", [])] if r.status_code == 200 else []
            self._live = r.status_code == 200
            self.available_models = ids
        except Exception:
            self._live = False
        self._probed_at = time.time()
        return self._live

    def status(self) -> Dict[str, Any]:
        live = self.is_live()
        return {"mode": "live" if live else "mock", "base_url": self.base_url, "model": self.model}

    # ---- chat ---------------------------------------------------------
    def _messages(self, system: str, user: str, images: Optional[List[str | Path]]) -> List[Dict[str, Any]]:
        content: Any = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(p)}"}} for p in images
            ]
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def _payload(self, system: str, user: str, images, temperature: float, max_tokens: int) -> Dict[str, Any]:
        return {"model": self.model, "messages": self._messages(system, user, images), "temperature": temperature, "max_tokens": max_tokens}

    def chat(self, system: str, user: str, images: Optional[List[str | Path]] = None, temperature: float = 0.2, max_tokens: int = 800) -> Optional[str]:
        """Returns the reply text, or None if the endpoint is unreachable/failed."""
        if not self.is_live():
            return None
        for attempt in range(2):
            try:
                r = httpx.post(f"{self.base_url}/chat/completions", json=self._payload(system, user, images, temperature, max_tokens), timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:
                log.warning("LLM call failed (attempt %d): %s", attempt + 1, e)
        self._live = False
        return None

    async def achat(self, system: str, user: str, images: Optional[List[str | Path]] = None, temperature: float = 0.2, max_tokens: int = 800) -> Optional[str]:
        if not await asyncio.to_thread(self.is_live):
            return None
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as c:
                r = await c.post(f"{self.base_url}/chat/completions", json=self._payload(system, user, images, temperature, max_tokens))
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            log.warning("async LLM call failed: %s", e)
            return None

    def chat_json(self, system: str, user: str, images=None, **kw) -> Optional[Dict[str, Any]]:
        txt = self.chat(system + "\nRespond with a single JSON object only.", user, images, **kw)
        if txt is None:
            return None
        try:
            return extract_json(txt)
        except Exception as e:
            log.warning("could not parse LLM JSON: %s", e)
            return None

    # ---- workflow 1: multimodal listing quality & cold-start tagging ---
    def analyze_listing(self, listing: Dict[str, Any], image_path: Optional[str | Path]) -> Dict[str, Any]:
        sys_p = "You are a marketplace listing-quality analyst. Inspect the listing card image and description."
        usr = (
            "Listing: " + json.dumps({k: listing.get(k) for k in ("category", "base_price", "metro", "description")}, default=str)
            + '\nReturn JSON: {"quality_score":0-1,"ambiance":[str],"visual_issues":[str],"price_tier":"budget|mid|luxury",'
            '"cold_start_prior":{"expected_ctr_lift":-0.5..0.5,"expected_cvr_lift":-0.5..0.5},"rationale":str}'
        )
        res = self.chat_json(sys_p, usr, [image_path] if image_path else None) if self.is_live() else None
        if res and "quality_score" in res:
            res["mode"] = "live"
            return res
        out = mock_listing_analysis(listing, image_path)
        out["mode"] = "mock"
        return out

    # ---- workflow 2: audit + policy translation -----------------------
    def audit_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        sys_p = "You are a feed-ranking auditor for a two-sided marketplace. Explain boosts/throttles using only the provided score decomposition."
        res = self.chat(sys_p, "Explain in 2-3 sentences why this listing is ranked where it is:\n" + json.dumps(item, default=str))
        if res:
            return {"explanation": res.strip(), "mode": "live", "drivers": mock_audit(item)["drivers"]}
        return mock_audit(item)

    def policy_from_text(self, goal: str, current: Dict[str, float]) -> Dict[str, Any]:
        sys_p = (
            "You translate marketplace PM goals into ranking utility weights. Keys (all in [0,1]): " + ", ".join(WEIGHT_KEYS)
            + ". Return JSON {\"weights\":{...},\"rationale\":str}. Only include keys you change."
        )
        res = self.chat_json(sys_p, f"Goal: {goal}\nCurrent weights: {json.dumps(current)}") if self.is_live() else None
        if res and isinstance(res.get("weights"), dict):
            w = clamp_weights(res["weights"])
            if w:
                return {"weights": {**current, **w}, "rationale": str(res.get("rationale", "")), "mode": "live"}
        return mock_policy(goal, current)


# ---------------------------------------------------------------------------
# deterministic mock backends
# ---------------------------------------------------------------------------
def mock_listing_analysis(listing: Dict[str, Any], image_path: Optional[str | Path]) -> Dict[str, Any]:
    """Rule-based quality from real image statistics (sharpness, colorfulness) + description."""
    sharp, color = 0.5, 0.5
    if image_path and Path(image_path).exists():
        from PIL import Image

        im = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        g = im.mean(axis=2)
        sharp = float(np.clip((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) * 8, 0, 1))
        color = float(np.clip(im.std(axis=2).mean() * 6, 0, 1))
    desc = str(listing.get("description", "")).lower()
    bonus = 0.05 * sum(w in desc for w in ("renovated", "rooftop", "fresh", "ocean", "chef", "award", "view"))
    q = float(np.clip(0.55 * sharp + 0.35 * color + bonus + 0.05, 0, 1))
    price = float(listing.get("base_price", 100) or 100)
    tier = "budget" if price < 60 else ("mid" if price < 180 else "luxury")
    amb = ["vibrant" if color > 0.5 else "muted", "crisp-photo" if sharp > 0.5 else "soft-photo", tier]
    issues = [] if q > 0.5 else ["low image sharpness" if sharp < 0.4 else "weak visual appeal"]
    return {
        "quality_score": round(q, 3), "ambiance": amb, "visual_issues": issues, "price_tier": tier,
        "cold_start_prior": {"expected_ctr_lift": round((q - 0.5) * 0.6, 3), "expected_cvr_lift": round((q - 0.5) * 0.4, 3)},
        "rationale": f"Heuristic: sharpness={sharp:.2f}, colorfulness={color:.2f}, description bonus={bonus:.2f}.",
    }


def mock_audit(item: Dict[str, Any]) -> Dict[str, Any]:
    d: List[str] = []
    fb, lb = float(item.get("fairness_bonus", 0) or 0), float(item.get("liquidity_bonus", 0) or 0)
    nm, pc = float(item.get("net_margin", 0) or 0), float(item.get("pCancel", 0) or 0)
    if lb > 0.01: d.append(f"distressed inventory (<48h) liquidity boost +{lb:.3f}")
    if fb > 0.01: d.append(f"seller-fairness pacing / cold-start boost +{fb:.3f}")
    if nm > 0 and item.get("take_rate", 0) and float(item["take_rate"]) > 0.2: d.append(f"high take rate ({float(item['take_rate']):.0%}) lifts net margin ${nm:.1f}")
    if pc > 0.15: d.append(f"high cancellation risk pCancel={pc:.2f} penalises expected margin")
    if item.get("is_ad"): d.append("sponsored slot (GSP auction, passed quality guardrail)")
    if not d: d.append("ranked on relevance (pCTR/pCVR) with no material marketplace adjustment")
    return {"explanation": f"Listing {item.get('listing_id')} at rank {item.get('rank')}: " + "; ".join(d) + ".", "drivers": d, "mode": "mock"}


def mock_policy(goal: str, cur: Dict[str, float]) -> Dict[str, Any]:
    g, w, why = goal.lower(), dict(cur), []

    def bump(k: str, dv: float, reason: str) -> None:
        w[k] = float(min(1.0, max(0.0, w.get(k, 0.0) + dv))); why.append(reason)

    if any(t in g for t in ("fill", "occupancy", "vacan", "perish", "distress", "last-minute", "empty")):
        bump("liquidity_boost", 0.35, "fill-rate goal -> raise liquidity boost")
    if any(t in g for t in ("margin", "profit", "revenue", "take rate")):
        bump("w_margin", 0.25, "margin goal -> raise w_margin")
    if any(t in g for t in ("gmv", "volume", "bookings", "sales")):
        bump("w_gmv", 0.25, "GMV goal -> raise w_gmv")
    if any(t in g for t in ("fair", "long-tail", "long tail", "new seller", "cold", "exposure", "small")):
        bump("fairness_strength", 0.35, "fairness/cold-start goal -> raise fairness_strength")
    if any(t in g for t in ("divers", "variety", "repetit")):
        bump("diversity_lambda", 0.3, "diversity goal -> raise diversity_lambda")
    if any(t in g for t in ("retention", "repeat", "loyal")):
        bump("w_repeat", 0.25, "retention goal -> raise w_repeat")
    if any(t in g for t in ("without hurting cancel", "cancellation", "cancel", "reliab", "friction", "eta")):
        bump("lambda_eta", 0.2, "protect cancellation/friction -> raise lambda_eta"); bump("w_ctr", 0.1, "keep relevance high to avoid cancels")
    if not why:
        why.append("no recognised intent; weights unchanged")
    return {"weights": w, "rationale": "; ".join(why), "mode": "mock"}
