"""Local qwen3-vl-30b-a3b-instruct multimodal stylist (OpenAI-compatible) with deterministic offline fallback."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.device import get_logger
from src.utils.paths import CACHE_DIR

log = get_logger("vlm")

SYSTEM_PROMPT = (
    "You are a retail personal stylist and merchandising auditor. You see product images (cart items first, then "
    "recommended cross-sells) with their attributes. Reply with ONLY a JSON object: "
    '{"outfit_or_bundle_headline": str, "item_explanations": {"<sku_id>": "<one sentence why it complements the cart>"}, '
    '"visual_harmony_score": int 1-10}. Explanations must be shopper-facing, concise and reference cart items by name.')


class VLMStylist:
    """Generates styling rationale for a cart + recommendations; never raises on VLM failure."""

    def __init__(self, cfg: dict[str, Any], catalog: pd.DataFrame, cache_path: Path | None = None) -> None:
        self.cfg = cfg["vlm"]
        self.cat = catalog.set_index("sku_id")
        self.base_url = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
        self.model = os.getenv("LOCAL_LLM_MODEL", "qwen3-vl-30b-a3b-instruct")
        self.api_key = os.getenv("LOCAL_LLM_API_KEY", "not-needed")
        self.force_offline = os.getenv("VLM_FORCE_OFFLINE", "0") == "1"
        self.cache_path = cache_path or CACHE_DIR / "vlm_cache.json"
        self.mem: dict[str, dict[str, Any]] = {}
        self._disk: dict[str, dict[str, Any]] | None = None
        self._client: Any = None
        self._probe: tuple[float, bool] = (0.0, False)

    # ---- connectivity -------------------------------------------------------------------------------------------
    def is_available(self, max_age_s: float = 10.0) -> bool:
        """Cheap ``GET /models`` probe (cached for ``max_age_s`` seconds)."""
        if self.force_offline:
            return False
        if time.time() - self._probe[0] < max_age_s:
            return self._probe[1]
        try:
            r = requests.get(f"{self.base_url}/models", timeout=self.cfg["probe_timeout_s"],
                             headers={"Authorization": f"Bearer {self.api_key}"})
            ok = r.status_code == 200
        except requests.RequestException:
            ok = False
        self._probe = (time.time(), ok)
        return ok

    def status(self) -> dict[str, Any]:
        """Connectivity summary for ``/health``."""
        return {"base_url": self.base_url, "model": self.model, "forced_offline": self.force_offline,
                "reachable": self.is_available()}

    # ---- cache ---------------------------------------------------------------------------------------------------
    @staticmethod
    def cache_key(cart: list[str], recs: list[str]) -> str:
        raw = json.dumps([sorted(frozenset(cart)), list(recs)])
        return hashlib.sha1(raw.encode()).hexdigest()

    def _disk_cache(self) -> dict[str, dict[str, Any]]:
        if self._disk is None:
            try:
                self._disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._disk = {}
        return self._disk

    def _store(self, key: str, val: dict[str, Any]) -> None:
        self.mem[key] = val
        d = self._disk_cache()
        d[key] = val
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(d), encoding="utf-8")
        except OSError:
            pass

    # ---- generation ----------------------------------------------------------------------------------------------
    def style(self, cart: list[str], recs: list[str]) -> dict[str, Any]:
        """Return ``{headline, item_explanations, visual_harmony_score, source, latency_ms}`` (cached by cart/recs)."""
        t0 = time.time()
        key = self.cache_key(cart, recs)
        hit = None if self.force_offline else (self.mem.get(key) or self._disk_cache().get(key))  # forced-offline = deterministic template
        if hit:
            self.mem[key] = hit
            return {**hit, "source": "cache:" + hit["source"], "latency_ms": (time.time() - t0) * 1000}
        out: dict[str, Any] | None = None
        if self.is_available():
            try:
                out = self._call_vlm(cart, recs)
            except Exception as exc:  # network/JSON/model errors -> fallback
                log.warning("VLM call failed (%s); using fallback", exc)
        if out is None:
            out = self.fallback(cart, recs)
        else:
            self._store(key, out)
        out["latency_ms"] = (time.time() - t0) * 1000
        return out

    def _image_part(self, sku: str) -> dict[str, Any]:
        b64 = base64.b64encode(Path(self.cat.at[sku, "image_path"]).read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}

    def _describe(self, sku: str) -> str:
        r = self.cat.loc[sku]
        return (f"{sku}: {r['title']} | {r['category_l2']} > {r['category_l3']} | color {r['color']} | "
                f"style {r['style_tag']} | ${r['price']:.2f}")

    def _call_vlm(self, cart: list[str], recs: list[str]) -> dict[str, Any]:
        from openai import OpenAI
        if self._client is None:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.cfg["timeout_s"])
        cart_s, rec_s = cart[: self.cfg["max_cart_images"]], recs[: self.cfg["max_rec_images"]]
        content: list[dict[str, Any]] = [{"type": "text", "text": "CART ITEMS (images follow in this order):\n" +
                                          "\n".join(self._describe(s) for s in cart_s)}]
        content += [self._image_part(s) for s in cart_s]
        content.append({"type": "text", "text": "RECOMMENDED CROSS-SELLS (images follow in this order):\n" +
                        "\n".join(self._describe(s) for s in rec_s)})
        content += [self._image_part(s) for s in rec_s]
        content.append({"type": "text", "text": "Return the JSON now."})
        resp = self._client.chat.completions.create(
            model=self.model, temperature=0.2, max_tokens=700,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}])
        parsed = self.parse_json(resp.choices[0].message.content or "")
        expl = parsed.get("item_explanations", {})
        if isinstance(expl, list):  # tolerate list-of-objects output
            expl = {str(e.get("sku_id")): str(e.get("explanation", "")) for e in expl if isinstance(e, dict)}
        expl = {s: str(expl[s]) for s in rec_s if s in expl}
        if not expl:
            raise ValueError("VLM returned no usable item_explanations")
        score = int(max(1, min(10, round(float(parsed.get("visual_harmony_score", 7))))))
        return {"headline": str(parsed.get("outfit_or_bundle_headline", "Complete the Look")),
                "item_explanations": expl, "visual_harmony_score": score, "source": "vlm"}

    @staticmethod
    def parse_json(text: str) -> dict[str, Any]:
        """Extract the first JSON object from model output (strips code fences / <think> blocks)."""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError("no JSON object in VLM output")
        return json.loads(m.group(0))

    # ---- deterministic fallback ----------------------------------------------------------------------------------
    def fallback(self, cart: list[str], recs: list[str]) -> dict[str, Any]:
        """Rule-based templates: headline from dominant style, explanations from style/colour/category facts."""
        c = self.cat
        cart_rows = c.loc[cart]
        style = cart_rows["style_tag"].mode().iloc[0]
        anchor = cart_rows.iloc[0]
        palette = set(cart_rows["color_family"])
        l1 = cart_rows["category_l1"].mode().iloc[0]
        noun = {"Apparel": "Look", "Footwear": "Look", "Accessories": "Look", "Home Decor": "Space", "Tech Gadgets": "Setup"}[l1]
        expl, harmony = {}, []
        for s in recs:
            r = c.loc[s]
            same_style, same_pal = r["style_tag"] == style, r["color_family"] in palette
            harmony.append(5 + 3 * same_style + 2 * same_pal)
            bits = [f"its {r['style_tag']} style" + (" matches" if same_style else " adds contrast to")
                    + f" your {anchor['title']}"]
            bits.append(f"{r['color']} sits in the same {r['color_family']} palette" if same_pal
                        else f"{r['color']} adds a fresh accent")
            expl[s] = f"Pairs well with your {anchor['category_l3']}: {bits[0]}, and {bits[1]}."
        score = int(round(sum(harmony) / len(harmony))) if harmony else 5
        return {"headline": f"Complete Your {style} {noun}", "item_explanations": expl,
                "visual_harmony_score": max(1, min(10, score)), "source": "fallback"}
