"""Local qwen3-vl-30b-a3b-instruct client (OpenAI-compatible) with deterministic offline fallback."""
from __future__ import annotations
import json, re
from typing import Dict, List
from .config import get_config, logger

OCCASIONS = {"Apparel": ["everyday", "work", "weekend"], "Footwear": ["active", "casual", "outdoor"],
             "Electronics": ["commute", "gaming", "fitness"], "Home & Kitchen": ["hosting", "home refresh", "organization"],
             "Beauty": ["self-care", "going out", "routine"], "Sports & Outdoors": ["adventure", "workout", "weekend trip"],
             "Toys & Games": ["gifting", "family time", "hobby"], "Books & Media": ["learning", "relaxing", "gifting"]}


class LLMEnricher:
    def __init__(self, cfg=None):
        self.cfg = cfg or get_config(); c = self.cfg.llm
        self.model, self.base = c["model"], c["base_url"]; self.enabled = bool(c.get("enabled", True)); self._client = None
        self.last_used_llm = False

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base, api_key="lm-studio", timeout=self.cfg.llm.get("timeout_s", 20), max_retries=0)
        return self._client

    def is_online(self) -> bool:
        if not self.enabled: return False
        try:
            import requests
            r = requests.get(self.base.rstrip("/") + "/models", timeout=2)
            return r.ok and any(self.model in m.get("id", "") for m in r.json().get("data", []))
        except Exception:
            return False

    def _chat(self, system: str, user: str, max_tokens=400) -> str:
        r = self.client.chat.completions.create(model=self.model, temperature=0.2, max_tokens=max_tokens,
                                                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or ""

    # ---- cold-start enrichment -------------------------------------------------
    def enrich_item(self, name: str, description: str = "", category: str = "", price: float = 0.0) -> Dict:
        sys_p = ("You tag retail products. Reply with ONLY compact JSON: "
                 '{"intent_tags":[3-5 short shopper-intent phrases],"occasions":[1-3],"style":"one word","category_guess":"one of: '
                 + ", ".join(OCCASIONS) + '"}')
        usr = "Product: %s\nDescription: %s\nCategory hint: %s\nPrice: %s" % (name, description, category, price)
        if self.enabled:
            try:
                txt = self._chat(sys_p, usr, 250)
                m = re.search(r"\{.*\}", txt, re.S)
                d = json.loads(m.group(0)); d["source"] = "llm"; self.last_used_llm = True
                d.setdefault("intent_tags", []); d.setdefault("occasions", []); return d
            except Exception as e:
                logger.warning("LLM enrich failed (%s) -> fallback" % type(e).__name__)
        self.last_used_llm = False
        return self._fallback_tags(name, description, category)

    @staticmethod
    def _fallback_tags(name, description, category) -> Dict:
        words = [w for w in re.findall(r"[a-z]+", (name + " " + description).lower()) if len(w) > 3][:4]
        cat = category if category in OCCASIONS else "Apparel"
        return {"intent_tags": words or ["new arrival"], "occasions": OCCASIONS[cat][:2], "style": "modern",
                "category_guess": cat, "source": "fallback"}

    # ---- explanations ----------------------------------------------------------
    def explain(self, payload: Dict) -> Dict:
        """payload: stage, context, events (names), slate (names/subcats), n_explore, n_exploit, alpha."""
        fb = self._fallback_explain(payload)
        if not self.enabled: self.last_used_llm = False; return fb
        sys_p = ("You are a merchandising analyst. In 3 concise sentences explain, for a merchandiser, why this feed slate was assembled "
                 "for an anonymous visitor and how intent shifted. Mention exploration vs exploitation. No markdown.")
        try:
            txt = self._chat(sys_p, json.dumps(payload, default=str)[:3500], 220).strip()
            self.last_used_llm = True
            return {"explanation": txt, "source": "llm"}
        except Exception as e:
            logger.warning("LLM explain failed (%s) -> fallback" % type(e).__name__); self.last_used_llm = False
            return fb

    @staticmethod
    def _fallback_explain(p: Dict) -> Dict:
        ev = p.get("events", []); slate = p.get("slate", [])
        subs = ", ".join(dict.fromkeys(s.get("sub_category", "") for s in slate[:6]))
        if p.get("stage") == "zero_click_bandit":
            t = ("No behaviour yet, so the contextual bandit chose the slate from the arrival context (%s). It balances proven arms with "
                 "uncertain ones (%d explore / %d exploit, alpha=%.2f). Above the fold covers: %s." %
                 (json.dumps(p.get("context", {})), p.get("n_explore", 0), p.get("n_exploit", 0), p.get("alpha", 0), subs))
        else:
            t = ("After %d events the SASRec intent vector now drives retrieval, so the feed concentrates on the visitor's trajectory. "
                 "The bandit bonus has decayed to alpha=%.2f, leaving %d exploratory slots to test adjacent interests. Above the fold: %s." %
                 (len(ev), p.get("alpha", 0), p.get("n_explore", 0), subs))
        return {"explanation": t, "source": "fallback"}
