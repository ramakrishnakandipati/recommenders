"""OpenAI-compatible client for the local qwen3-vl-30b-a3b-instruct server, with a deterministic fallback.

Every public method returns a dict carrying `source` ("vlm" or "fallback") so UI/API can label outputs honestly.
All calls (prompt, latency, fallback events) are logged to outputs/logs/vlm_inference.log.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from config.settings import settings
from src.data.feature_store import LEAF_VERTICAL
from src.utils.logging_utils import get_logger, jlog

log = get_logger("vlm", console=False)
LEAVES = list(LEAF_VERTICAL)
ATTR_KEYS = ["dietary_tags", "unit_size_oz", "pack_count", "size", "gender", "waterproof_rating", "wattage_min",
             "connector_type", "compatible_device", "capacity_oz", "material", "dimensions"]
COLOR_WORDS = ["black", "white", "navy", "red", "forest", "green", "sand", "grey", "gray", "teal", "blue"]
LEAF_KEYWORDS = {
    "milk": ["milk"], "coffee": ["coffee", "roast", "espresso"], "sparkling_water": ["sparkling", "seltzer", "fizz"],
    "trail_running_shoes": ["shoe", "sneaker", "trail runner"], "waterproof_jackets": ["jacket", "parka", "shell"],
    "usb_c_gan_charger": ["charger", "gan", "adapter"], "laptop_sleeve": ["sleeve", "laptop case"],
    "insulated_tumbler": ["tumbler", "insulated"], "air_fryer_liner": ["liner", "air fryer"],
}


def _strip(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.strip()


def _json_from(text: str) -> Optional[Dict[str, Any]]:
    text = _strip(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


def rule_extract(title: str, specs: str = "") -> Dict[str, Any]:
    """Deterministic keyword/regex facet extraction (the offline fallback)."""
    t = (title + " " + specs).lower()
    leaf = next((l for l, kws in LEAF_KEYWORDS.items() if any(k in t for k in kws)), None)
    f: Dict[str, Any] = {}
    m = re.search(r"(\d+(?:\.\d+)?)\s?(?:oz|ounce)", t)
    if m:
        v = float(m.group(1))
        f["capacity_oz" if leaf == "insulated_tumbler" else "unit_size_oz"] = v
    m = re.search(r"(\d+)\s?[- ]?(?:pack|ct|count)", t)
    if m:
        f["pack_count"] = int(m.group(1))
    m = re.search(r"(\d{2,3})\s?w\b", t)
    if m:
        f["wattage_min"] = int(m.group(1))
    tags = [tag for tag, kw in (("vegan", "vegan"), ("gluten_free", "gluten"), ("organic", "organic"),
                                ("lactose_free", "lactose")) if kw in t]
    if tags or leaf in ("milk", "coffee", "sparkling_water"):
        f["dietary_tags"] = "|".join(sorted(tags))
    m = re.search(r"\bsize\s*[:=]?\s*(xs|s|m|l|xl|xxl|\d{1,2})\b", t)
    if m:
        f["size"] = m.group(1).upper()
    for g in ("women", "men", "unisex"):
        if re.search(r"\b%s\b" % g, t):
            f["gender"] = g
            break
    if "usb-c" in t or "usb c" in t:
        f["connector_type"] = "2x USB-C" if "2x" in t else "USB-C + USB-A" if "usb-a" in t else "USB-C"
    for mat in ("stainless_steel", "stainless", "tritan", "ceramic", "silicone", "parchment", "neoprene", "felt", "leather"):
        if mat in t:
            f["material"] = {"stainless": "stainless_steel", "tritan": "tritan_plastic", "ceramic": "ceramic_coated"}.get(mat, mat)
            break
    m = re.search(r"(\d{1,2}\s?in\s?(?:round|square)|12x9\s?rectangle)", t)
    if m:
        f["dimensions"] = m.group(1).replace("  ", " ")
    m = re.search(r"macbook\s?(\d{2})|surface\s?(\d{2})|windows\s?(\d{2})", t)
    if m:
        f["compatible_device"] = m.group(0).title().replace("Macbook", "MacBook")
    color = next((c for c in COLOR_WORDS if c in t), None)
    return {"leaf": leaf, "color": color.title() if color else None, "facets": f}


def _num(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class QwenVLClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None,
                 timeout: Optional[float] = None, enabled: Optional[bool] = None) -> None:
        self.base_url = base_url or settings.local_llm_base_url
        self.model = model or settings.local_llm_model
        self.api_key = api_key or settings.local_llm_api_key
        self.timeout = timeout or settings.local_llm_timeout_s
        self.enabled = settings.use_vlm if enabled is None else enabled
        self._down_until = 0.0
        self._client: Any = None
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}

    # ------------------------------------------------------------ plumbing
    def _openai(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def _available(self) -> bool:
        return self.enabled and time.time() >= self._down_until

    def _mark_down(self, seconds: float = 30.0) -> None:
        self._down_until = time.time() + seconds

    def health(self) -> Dict[str, Any]:
        t = time.perf_counter()
        info: Dict[str, Any] = {"base_url": self.base_url, "model": self.model, "enabled": self.enabled}
        if not self.enabled:
            return {**info, "status": "disabled", "mode": "fallback"}
        try:
            import requests
            r = requests.get(self.base_url.rstrip("/") + "/models", timeout=3, headers={"Authorization": "Bearer " + self.api_key})
            ids = [m["id"] for m in r.json().get("data", [])]
            ok = self.model in ids
            if ok:
                self._down_until = 0.0
            return {**info, "status": "online" if ok else "model_not_loaded", "model_listed": ok,
                    "mode": "vlm" if ok else "fallback", "latency_ms": round((time.perf_counter() - t) * 1e3, 1)}
        except Exception as e:
            return {**info, "status": "offline", "mode": "fallback", "error": str(e)[:100]}

    def _chat(self, kind: str, prompt: str, image: Optional[Path] = None, max_tokens: int = 500) -> Optional[str]:
        """One chat completion; returns text or None (and logs) on any failure."""
        if not self._available():
            jlog(log, "vlm_skipped", kind=kind, reason="disabled_or_circuit_open")
            return None
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image is not None:
            b64 = base64.b64encode(Path(image).read_bytes()).decode()
            content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
        t = time.perf_counter()
        try:
            with self._lock:  # one request at a time: the 30B model shares the GPU with our own jobs
                r = self._openai().chat.completions.create(model=self.model, temperature=0.0, max_tokens=max_tokens,
                                                           messages=[{"role": "user", "content": content}])
            txt = _strip(r.choices[0].message.content or "")
            jlog(log, "vlm_call", kind=kind, model=self.model, latency_ms=round((time.perf_counter() - t) * 1e3, 1),
                 has_image=image is not None, prompt=prompt[:400], response=txt[:500])
            return txt
        except Exception as e:
            self._mark_down()
            jlog(log, "vlm_fallback", kind=kind, latency_ms=round((time.perf_counter() - t) * 1e3, 1), error=str(e)[:200])
            return None

    # ------------------------------------------------------------ cold-start facet extraction
    def extract_facets(self, image_path: Path, title: str, specs: str = "") -> Dict[str, Any]:
        t = time.perf_counter()
        prompt = (
            "You are a retail catalog analyst. Inspect the product image and title and return ONLY a JSON object:\n"
            '{"category": <one of %s>, "color": <string>, "silhouette": <short string>, "material_texture": <short string>,'
            ' "attributes": {<any of %s that you can determine, else omit>}}\n'
            "Rules: dietary_tags is a '|'-joined subset of vegan, gluten_free, organic, lactose_free ('' if none); "
            "numbers must be numeric; do not guess values that are neither visible nor in the title.\n"
            "Title: %s\nSpecs: %s" % (LEAVES, ATTR_KEYS, title, specs))
        raw = self._chat("facet_extraction", prompt, image_path, 450)
        parsed = _json_from(raw) if raw else None
        rule = rule_extract(title, specs)
        if parsed and parsed.get("category") in LEAVES:
            attrs = {k: v for k, v in (parsed.get("attributes") or {}).items() if k in ATTR_KEYS and v not in (None, "")}
            for k in ("unit_size_oz", "pack_count", "wattage_min", "capacity_oz", "waterproof_rating"):
                if k in attrs:
                    n = _num(attrs[k])
                    if n is None:
                        attrs.pop(k)
                    else:
                        attrs[k] = int(n) if k != "unit_size_oz" and k != "capacity_oz" else n
            if isinstance(attrs.get("dietary_tags"), list):
                attrs["dietary_tags"] = "|".join(sorted(attrs["dietary_tags"]))
            merged = {**attrs, **rule["facets"]}  # facets stated explicitly in the title/specs beat visual guesses
            return {"source": "vlm", "leaf": parsed["category"], "color": parsed.get("color") or rule["color"],
                    "silhouette": parsed.get("silhouette"), "material_texture": parsed.get("material_texture"),
                    "facets": merged, "raw": raw, "latency_ms": round((time.perf_counter() - t) * 1e3, 1)}
        return {"source": "fallback", "leaf": rule["leaf"], "color": rule["color"], "silhouette": None, "material_texture": None,
                "facets": rule["facets"], "raw": raw, "latency_ms": round((time.perf_counter() - t) * 1e3, 1)}

    # ------------------------------------------------------------ rationales
    @staticmethod
    def template_rationale(src: Dict[str, Any], cand: Dict[str, Any], diff: Dict[str, Any], badges: Sequence[str]) -> str:
        parts = [b for b in badges if not b.startswith(("In Stock", "Ships from", "Same Unit Price"))][:2]
        dp = diff["price_delta"]
        parts.append("$%.2f less" % abs(dp) if dp < 0 else "$%.2f more" % dp if dp > 0 else "Same price")
        parts.append(next((b for b in badges if b.startswith(("In Stock", "Ships from"))), "Available now"))
        return " • ".join(parts)

    @staticmethod
    def _facts(src: Dict[str, Any], cand: Dict[str, Any], diff: Dict[str, Any], badges: Sequence[str]) -> str:
        return json.dumps({"original": src["title"], "replacement": cand["title"], "badges": list(badges),
                           "price_difference_usd": diff["price_delta"], "unit_price_change_pct": diff["unit_price_pct"],
                           "stock": "%d units at %s" % (diff["stock_qty"], diff["node_label"])})

    @staticmethod
    def _grounded(text: str, facts: str) -> bool:
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        return all(n in facts or ("%.2f" % float(n)) in facts or n.rstrip("0").rstrip(".") in facts for n in nums)

    def rationales(self, src: Dict[str, Any], items: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
        """One batched text call for all shown substitutes. Each item: {rec, diff, badges}."""
        out = [{"text": self.template_rationale(src, it["rec"], it["diff"], it["badges"]), "source": "fallback"} for it in items]
        if not items:
            return out
        facts = [self._facts(src, it["rec"], it["diff"], it["badges"]) for it in items]
        key = hashlib.sha1("|".join(facts).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        prompt = ("Write one short shopper-facing reason (max 22 words) for each replacement, in the style "
                  "'Same 32 oz capacity & leak-proof lid • $4.00 less • In stock for pickup today'. Use ONLY facts in the JSON; "
                  "never invent numbers or fulfilment claims (do not say pickup/delivery unless a store is named). Return ONLY JSON: {\"1\": \"...\", \"2\": \"...\"}.\n" +
                  "\n".join("%d: %s" % (i + 1, f) for i, f in enumerate(facts)))
        raw = self._chat("rationale", prompt, None, 80 * len(items) + 60)
        parsed = _json_from(raw) if raw else None
        if parsed:
            for i, f in enumerate(facts):
                txt = str(parsed.get(str(i + 1), "")).strip()
                if txt and self._grounded(txt, f):
                    out[i] = {"text": txt, "source": "vlm"}
                elif txt:
                    jlog(log, "vlm_ungrounded_rejected", item=i + 1, text=txt[:200])
        if any(o["source"] == "vlm" for o in out):
            self._cache[key] = out
        return out


_default: Optional[QwenVLClient] = None


def get_client() -> QwenVLClient:
    global _default
    if _default is None:
        _default = QwenVLClient()
    return _default
