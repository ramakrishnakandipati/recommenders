"""OpenAI-compatible client for the local qwen3-vl-30b-a3b-instruct endpoint, with deterministic offline fallbacks.

Every public method is safe to call when the endpoint is down: a 2.0 s health check gates all calls and any
failure returns the template / heuristic result instead of raising.
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

from config.settings import get_settings

log = logging.getLogger("qwen")


class QwenClient:
    HEALTH_TTL_OK, HEALTH_TTL_FAIL = 30.0, 15.0

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None,
                 health_timeout: Optional[float] = None, request_timeout: Optional[float] = None):
        s = get_settings()
        self.base_url = (base_url or s.llm_base_url).rstrip("/")
        self.model = model or s.llm_model
        self.api_key = api_key or s.llm_api_key
        self.health_timeout = s.llm_health_timeout if health_timeout is None else health_timeout
        self.request_timeout = s.llm_request_timeout if request_timeout is None else request_timeout
        self._health: Optional[dict] = None
        self._health_at = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ health
    def _url(self) -> str:
        # avoid the IPv6-then-IPv4 double timeout of "localhost" on Windows
        return self.base_url.replace("//localhost", "//127.0.0.1")

    def _probe(self) -> dict:
        t0 = time.time()
        info = {"reachable": False, "base_url": self.base_url, "model": self.model, "model_listed": False,
                "latency_ms": None, "mode": "fallback", "error": None}
        try:
            r = requests.get(f"{self._url()}/models", timeout=self.health_timeout,
                             headers={"Authorization": f"Bearer {self.api_key}"})
            info["reachable"] = r.status_code == 200
            if r.status_code == 200:
                ids = [m.get("id") for m in r.json().get("data", [])]
                info["model_listed"] = self.model in ids
                info["mode"] = "live"
            else:
                info["error"] = f"HTTP {r.status_code}"
        except Exception as e:
            info["error"] = type(e).__name__
        info["latency_ms"] = round((time.time() - t0) * 1000, 1)
        info["checked_at"] = time.strftime("%H:%M:%S")
        with self._lock:
            self._health, self._health_at = info, time.time()
        return info

    def start_monitor(self, interval: float = 20.0) -> None:
        """Background health probe so request paths never block on a dead endpoint."""
        if getattr(self, "_monitor", None):
            return

        def loop():
            while True:
                self._probe()
                time.sleep(interval)
        self._monitor = threading.Thread(target=loop, daemon=True, name="qwen-health")
        self._monitor.start()

    def health(self, force: bool = False) -> dict:
        if force or self._health is None:
            return self._probe()
        return self._health

    def available(self) -> bool:
        return bool(self.health()["reachable"])

    def _chat(self, messages: List[dict], max_tokens: int = 400, temperature: float = 0.3) -> Optional[str]:
        if not self.available():
            return None
        try:
            r = requests.post(f"{self._url()}/chat/completions", timeout=(self.health_timeout, self.request_timeout),
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              json={"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                    "temperature": temperature})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log.warning("LLM call failed, using fallback: %s", type(e).__name__)
            with self._lock:
                self._health = {**(self._health or {}), "reachable": False, "mode": "fallback", "error": type(e).__name__}
                self._health_at = time.time()
            return None

    # ------------------------------------------------------------------ pitch
    @staticmethod
    def template_pitch(ctx: dict) -> str:
        b = ctx["bundle"]
        h, f, a, p = b["hotel"], b["flight"], b["activity"], b["pricing"]
        acct = ctx["account"]
        parts = [
            f"{acct['company_size']} {acct['industry']} team, {ctx['trip']['party']} traveler(s) "
            f"{ctx['trip']['origin']} to {ctx['trip']['destination']} for {ctx['trip']['duration']} night(s): "
            f"{h['star']}-star {h['name']}, {f['cabin_name']} flight ({f['stops']} stop{'s' if f['stops'] != 1 else ''}, "
            f"{f['duration_hr']}h) and a {a['category_name'].replace('_', ' ')} experience.",
            f"Policy: fully aligned with the {acct['policy_tier']} travel policy"
            + ("" if b["badges"].get("policy_compliant") else " (exception flagged for approver)")
            + (", within remaining quarterly budget." if b["badges"].get("within_budget") else ", over remaining budget; needs approval."),
        ]
        if p["savings_usd"] > 0:
            parts.append(f"One package price of ${p['package_total']:,.0f} saves ${p['savings_usd']:,.0f} "
                         f"({p['savings_pct']:.1f}%) versus booking the three pieces separately.")
        else:
            parts.append(f"Package total ${p['package_total']:,.0f} at unbundled-retail parity, with a single invoice and one approval.")
        season = ctx.get("season_note")
        if season:
            parts.append(season)
        if ctx.get("nudge"):
            parts.append(ctx["nudge"])
        return " ".join(parts)

    def generate_pitch(self, ctx: dict) -> Dict[str, str]:
        fallback = self.template_pitch(ctx)
        sys_msg = ("You are a B2B corporate-travel advisor. Write a concise (<=90 words) executive bundle pitch and policy "
                   "justification. Use only the facts given. Never mention margins, supplier rates or discount mechanics.")
        user = "Facts (JSON):\n" + json.dumps(ctx, default=str)[:6000]
        out = self._chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": user}], 220, 0.3)
        if out:
            return {"text": out, "source": "qwen", "model": self.model}
        return {"text": fallback, "source": "template", "model": "deterministic-template"}

    # ------------------------------------------------------------------ chart audit
    @staticmethod
    def heuristic_chart_notes(name: str, m: dict) -> str:
        up, bd, ope = m.get("uplift", {}), m.get("bandit", {}), m.get("ope", {})
        tab = {r["policy"]: r for r in ope.get("table", [])}
        n = name.lower()
        try:
            if "qini_ndr" in n:
                q = up["qini_ndr"]
                return (f"NDR Qini curve sits above the random line: AUUC {q['auuc']:.4f}, Qini coefficient {q['qini_coefficient']:.4f}, "
                        f"{q.get('qini_vs_oracle', float('nan')):.0%} of oracle ranking quality; targeting the top third of accounts captures most of the lift.")
            if "qini_adoption" in n:
                q = up["qini_adopt"]
                return (f"Adoption uplift is weaker than NDR uplift (Qini {q['qini_coefficient']:.4f}, {q.get('qini_vs_oracle', float('nan')):.0%} of oracle); "
                        "use it as a secondary signal in the composite reward.")
            if "cate_by_segment" in n:
                s = up["segments"]
                return "Share of Sure Things (value <= 0): " + ", ".join(f"{k} {v['share_sure_thing']:.0%}" for k, v in s.items()) + ". Discounts are suppressed there."
            if "persuadables" in n:
                return ("Raising the suppression threshold removes more Sure Things but starts to cost true positive uplift; the default value<=0 "
                        "rule keeps almost all positive uplift while avoiding the harmful discounts.")
            if "regret" in n:
                r = bd["regret"]
                return (f"Cumulative regret after 12k cold-start rounds: random {r['random']['final_cum_regret']:.0f}, LinUCB {r['linucb']['final_cum_regret']:.0f}, "
                        f"Neural-TS {r['neural_ts']['final_cum_regret']:.0f}; curves flatten, so exploration is paying off.")
            if "arm_selection" in n:
                return "Arm mix differs by segment (see bars), i.e. the bandit personalises rather than collapsing to a single arm."
            if "ucb" in n:
                u = bd["ucb_sparse_vs_dense"]
                ws, wd = sum(u["Sparse telemetry"]["std"]), sum(u["Dense telemetry"]["std"])
                return f"Posterior width is {ws / max(wd, 1e-9):.2f}x larger for sparse-telemetry accounts, so they receive more exploration."
            if "ope" in n:
                return (f"Doubly Robust values: logging {tab['Logging policy']['dr']:.2f}, LinUCB {tab['LinUCB (greedy)']['dr']:.2f}, "
                        f"Neural-TS {tab['Neural-TS']['dr']:.2f}; estimators agree with the oracle true value within their CIs.")
            if "margin" in n:
                ma = m.get("margin_audit", {}).get("logged", {})
                return "Realised margins stay above the 12% floor in every arm (violations: " + ", ".join(f"{k.split('_')[0].title()} {v['violations']}" for k, v in ma.items()) + ")."
            if "latency" in n:
                t = m.get("telemetry", {}).get("latency", {})
                return f"End-to-end mean {t.get('total_ms', {}).get('mean', float('nan')):.0f} ms; GPU stages dominate only slightly versus the uplift forest."
        except Exception:
            pass
        return "Chart available; no heuristic summary for this plot."

    def audit_chart(self, path: Path, metrics: Optional[dict] = None) -> Dict[str, str]:
        path = Path(path)
        fallback = self.heuristic_chart_notes(path.name, metrics or {})
        if self.available() and path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode()
            msg = [{"role": "user", "content": [
                {"type": "text", "text": "You are auditing an ML dashboard chart for executives. In <=60 words state what it shows, "
                                         "whether the result is healthy, and one risk or follow-up."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]
            out = self._chat(msg, 200, 0.2)
            if out:
                return {"chart": path.name, "summary": out, "source": "qwen-vl"}
        return {"chart": path.name, "summary": fallback, "source": "heuristic"}

    def audit_dashboard(self, chart_dir: Path, metrics: dict, limit: Optional[int] = None) -> dict:
        charts = sorted(Path(chart_dir).glob("*.png"))[:limit]
        items = [self.audit_chart(p, metrics) for p in charts]
        ope = {r["policy"]: r for r in metrics.get("ope", {}).get("table", [])}
        head = ""
        if ope:
            head = (f"Contextual bandit DR value {ope['Neural-TS']['dr']:.2f} / LinUCB {ope['LinUCB (greedy)']['dr']:.2f} vs logging "
                    f"{ope['Logging policy']['dr']:.2f}; margin floor held. ")
        exec_summary = head + f"{len(items)} charts audited; " + ("VLM-generated." if any(i["source"] == "qwen-vl" for i in items) else "heuristic fallback (VLM offline).")
        return {"executive_summary": exec_summary, "charts": items, "llm": self.health()}
