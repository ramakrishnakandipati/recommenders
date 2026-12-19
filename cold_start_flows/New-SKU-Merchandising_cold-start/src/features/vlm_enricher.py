"""Local Qwen3-VL client (OpenAI-compatible) for zero-click enrichment and rationales.

If the endpoint is unreachable, a deterministic, image-derived fallback is used so the
pipeline and tests behave identically run-to-run. Every call is audited to
outputs/logs/vlm_enrichment.jsonl.
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import requests
from PIL import Image

from config import settings
from src.utils.logger import get_logger, log_vlm

log = get_logger("vlm")

ImageLike = Union[str, Path, Image.Image, bytes]
CACHE_FILE = settings.DATA_DIR / "vlm_enrichment_cache.json"

# reference palette colours per style, used by the deterministic fallback
_STYLE_COLORS = {
    "Minimalist": [(236, 230, 220), (200, 196, 190), (120, 120, 122), (30, 30, 32), (245, 245, 245)],
    "Streetwear": [(220, 40, 45), (250, 205, 40), (60, 230, 120), (20, 20, 20), (255, 110, 30)],
    "Outdoor/Techwear": [(85, 100, 60), (40, 70, 50), (230, 120, 30), (35, 50, 80), (110, 100, 85)],
    "Classic Formal": [(25, 35, 70), (60, 60, 65), (120, 30, 45), (190, 150, 100), (235, 232, 225)],
    "Athleisure": [(20, 160, 170), (130, 60, 190), (245, 100, 150), (110, 120, 130), (80, 200, 120)],
}
_STYLE_TAGS = {
    "Minimalist": ["minimalist", "neutral palette", "clean lines", "understated"],
    "Streetwear": ["streetwear", "bold color-block", "graphic", "urban"],
    "Outdoor/Techwear": ["techwear", "outdoor", "camo panels", "utility"],
    "Classic Formal": ["classic formal", "pinstripe", "tailored", "timeless"],
    "Athleisure": ["athleisure", "performance", "side stripe", "sporty"],
}
_STYLE_OCCASION = {"Minimalist": "everyday / office casual", "Streetwear": "weekend / nightlife",
                   "Outdoor/Techwear": "hiking / travel", "Classic Formal": "office / formal events",
                   "Athleisure": "gym / active commute"}
_STYLE_PERSONA = {"Minimalist": "design-conscious minimalist", "Streetwear": "trend-led urban shopper",
                  "Outdoor/Techwear": "adventure-ready technical shopper",
                  "Classic Formal": "polished professional", "Athleisure": "active, comfort-first shopper"}
_CAT_SILHOUETTE = {"Tops": "relaxed short-sleeve cut", "Bottoms": "straight-leg", "Outerwear": "structured longline",
                   "Footwear": "low-profile", "Accessories": "compact", "Bags": "boxy carry"}

ENRICH_PROMPT = (
    "You are a fashion merchandiser. Look at the product image and metadata and return ONLY a JSON object "
    'with keys: "style_tags" (list of 4-6 short tags), "occasion" (string), "silhouette" (string), '
    '"persona" (target shopper, string), "dominant_style" (one of: '
    + ", ".join(settings.STYLES) + "). No prose.\nMetadata: {meta}"
)


def _to_pil(img: ImageLike) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(img)).convert("RGB")
    return Image.open(img).convert("RGB")


def image_to_data_uri(img: ImageLike, size: int = 256) -> str:
    pil = _to_pil(img).resize((size, size))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def deterministic_enrichment(img: ImageLike, category: str = "") -> Dict[str, Any]:
    """Image-derived tags (no randomness): garment colour vs style palettes + stripe/block cues."""
    arr = np.asarray(_to_pil(img).resize((128, 128)), dtype=np.float32)
    mx, mn = arr.max(2), arr.min(2)
    bg = (mn > 195) & (mx - mn < 14)                      # studio backdrop (light, neutral)
    shadow = (mx - mn < 10) & (mx > 185)
    garment = ~(bg | shadow)
    if garment.sum() < 50:
        garment = np.ones_like(garment, dtype=bool)
    px = arr[garment]
    # quantise to coarse colours and take the three most common
    q = (px // 32 * 32 + 16).astype(np.int32)
    keys, counts = np.unique(q, axis=0, return_counts=True)
    top = keys[np.argsort(-counts)[:3]]
    weights = np.sort(counts)[::-1][:3] / counts.sum()
    scores = {}
    for style, cols in _STYLE_COLORS.items():
        ref = np.array(cols, dtype=np.float32)
        d = [np.linalg.norm(ref - c, axis=1).min() for c in top]
        scores[style] = float(np.dot(weights[:len(d)], d))
    # pattern cues
    gm = arr.mean(2)
    colvar = np.abs(np.diff(gm, axis=1)).mean(0)
    stripe = float((colvar > 12).mean())
    pat = "pinstripe" if stripe > 0.12 and stripe_regularity(gm) else ("block" if stripe > 0.02 else "solid")
    if pat == "pinstripe":
        scores["Classic Formal"] *= 0.8
    style = min(scores, key=scores.get)
    tags = list(_STYLE_TAGS[style])
    hue_name = _color_name(px.mean(0))
    tags.insert(0, hue_name)
    return {
        "style_tags": tags[:6],
        "occasion": _STYLE_OCCASION[style],
        "silhouette": _CAT_SILHOUETTE.get(category, "classic fit"),
        "persona": _STYLE_PERSONA[style],
        "dominant_style": style,
        "pattern": pat,
    }


def stripe_regularity(gm: np.ndarray) -> bool:
    prof = gm.mean(0) - gm.mean()
    spec = np.abs(np.fft.rfft(prof))[1:]
    return bool(spec.max() > 3.0 * (spec.mean() + 1e-6))


def _color_name(rgb: np.ndarray) -> str:
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(*(np.clip(rgb, 0, 255) / 255.0))
    if v < 0.22:
        return "black"
    if s < 0.12:
        return "white" if v > 0.85 else "grey"
    names = [(0.04, "red"), (0.11, "orange"), (0.18, "yellow"), (0.45, "green"), (0.52, "teal"),
             (0.70, "blue"), (0.80, "purple"), (0.93, "pink"), (1.01, "red")]
    return next(n for t, n in names if h < t)


def deterministic_rationale(sku: Dict[str, Any], user_style: Optional[str]) -> str:
    tags = ", ".join(sku.get("style_tags", [])[:3]) or "fresh details"
    title = sku.get("title", "this new arrival")
    if user_style:
        return (f"New arrival: {title} brings {tags} that lines up with your {user_style} taste, "
                f"so it is worth a first look before it sells out.")
    return f"New arrival: {title} features {tags} and is just landing in the catalog."


class VLMEnricher:
    """Client for qwen3-vl-30b-a3b-instruct behind an OpenAI-compatible server."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 timeout: Optional[float] = None, health_ttl: float = 15.0) -> None:
        self.base_url = (base_url or settings.VLM_BASE_URL).rstrip("/")
        self.model = model or settings.VLM_MODEL
        self.timeout = timeout or settings.VLM_TIMEOUT_S
        self._ttl = health_ttl
        self._health: Optional[bool] = None
        self._health_ts = 0.0
        self._lock = threading.Lock()
        self._client = None

    # ----- connectivity -----
    def available(self, force: bool = False) -> bool:
        """Cached reachability probe of GET /v1/models."""
        now = time.time()
        with self._lock:
            if not force and self._health is not None and now - self._health_ts < self._ttl:
                return self._health
        ok = False
        try:
            r = requests.get(f"{self.base_url}/v1/models", timeout=1.5)
            ok = r.status_code == 200
        except requests.RequestException:
            ok = False
        with self._lock:
            self._health, self._health_ts = ok, now
        return ok

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=f"{self.base_url}/v1", api_key="local", timeout=self.timeout)
        return self._client

    def _chat(self, content: List[Dict[str, Any]], max_tokens: int = 300) -> str:
        resp = self._get_client().chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": content}],
            temperature=0.2, max_tokens=max_tokens)
        return resp.choices[0].message.content or ""

    # ----- enrichment -----
    def enrich(self, image: ImageLike, metadata: Dict[str, Any], sku_id: Optional[int] = None) -> Dict[str, Any]:
        """Return {style_tags, occasion, silhouette, persona, dominant_style, source}."""
        t0 = time.perf_counter()
        err = None
        result: Optional[Dict[str, Any]] = None
        source = "fallback"
        if self.available():
            try:
                meta = json.dumps({k: metadata.get(k) for k in ("title", "brand", "category", "price", "description")})
                text = self._chat([
                    {"type": "text", "text": ENRICH_PROMPT.format(meta=meta)},
                    {"type": "image_url", "image_url": {"url": image_to_data_uri(image)}}])
                parsed = _extract_json(text)
                if parsed and isinstance(parsed.get("style_tags"), list):
                    parsed["style_tags"] = [str(t) for t in parsed["style_tags"]][:6]
                    if parsed.get("dominant_style") not in settings.STYLES:
                        parsed["dominant_style"] = deterministic_enrichment(image, metadata.get("category", ""))["dominant_style"]
                    result, source = parsed, "vlm"
                else:
                    err = "unparseable VLM output"
            except Exception as e:  # network/server errors must never break ingestion
                err = f"{type(e).__name__}: {e}"
                self._health, self._health_ts = False, time.time()
        if result is None:
            result = deterministic_enrichment(image, metadata.get("category", ""))
        result["source"] = source
        log_vlm({"task": "enrich", "sku_id": sku_id, "source": source, "model": self.model,
                 "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "error": err, "result": result})
        return result

    def enrich_many(self, items: Sequence[Dict[str, Any]], workers: int = 4,
                    use_cache: bool = True) -> Dict[int, Dict[str, Any]]:
        """items: dicts with sku_id, image_path (absolute) and metadata fields. Disk-cached."""
        cache: Dict[str, Any] = {}
        if use_cache and CACHE_FILE.exists():
            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        vlm_up = self.available()
        todo = []
        out: Dict[int, Dict[str, Any]] = {}
        for it in items:
            k = str(it["sku_id"])
            c = cache.get(k)
            if c is not None and (c.get("source") == "vlm" or not vlm_up):
                out[int(it["sku_id"])] = c
            else:
                todo.append(it)
        log.info("Enriching %d SKUs (%d cached) via %s", len(todo), len(out),
                 "qwen3-vl" if vlm_up else "deterministic fallback")
        w = workers if vlm_up else 1
        with ThreadPoolExecutor(max_workers=w) as ex:
            res = list(ex.map(lambda it: self.enrich(it["image_path"], it, sku_id=int(it["sku_id"])), todo))
        for it, r in zip(todo, res):
            out[int(it["sku_id"])] = r
            cache[str(it["sku_id"])] = r
        if use_cache:
            CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
        return out

    # ----- rationale -----
    def rationale(self, sku: Dict[str, Any], user_style: Optional[str], image: Optional[ImageLike] = None) -> Dict[str, str]:
        """Shopper-facing 'why this new arrival fits your style' (1-2 sentences)."""
        t0 = time.perf_counter()
        source, err, text_out = "fallback", None, ""
        if self.available():
            try:
                prompt = (f"In at most 2 short sentences, tell a shopper with a {user_style or 'broad'} style why this "
                          f"new arrival fits them. Product: {sku.get('title')} ({sku.get('category')}), tags: "
                          f"{', '.join(sku.get('style_tags', []))}. Friendly, no hype, no emojis.")
                content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
                if image is not None:
                    content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(image)}})
                text_out = self._chat(content, max_tokens=120).strip()
                source = "vlm" if text_out else "fallback"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                self._health, self._health_ts = False, time.time()
        if not text_out:
            text_out = deterministic_rationale(sku, user_style)
        log_vlm({"task": "rationale", "sku_id": sku.get("sku_id"), "source": source, "model": self.model,
                 "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "error": err, "result": text_out})
        return {"rationale": text_out, "source": source}
