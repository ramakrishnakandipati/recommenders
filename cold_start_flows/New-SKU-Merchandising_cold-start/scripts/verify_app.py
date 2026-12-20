"""Live verification: HTTP endpoint checks, latency/throughput benchmarks, Playwright screenshots.

Usage: python scripts/verify_app.py [--api http://127.0.0.1:5000] [--ui http://127.0.0.1:8501] [--no-ui]
Writes outputs/metrics/latency_benchmarks.json and outputs/screenshots/*.png. Exit code 1 on any failed check.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import requests

from config import settings
from src.utils.logger import get_logger

log = get_logger("verify")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, fn: Callable[[], Any]) -> Any:
    t0 = time.perf_counter()
    try:
        out = fn()
        RESULTS.append({"check": name, "ok": True, "ms": round((time.perf_counter() - t0) * 1000, 1)})
        log.info("PASS  %s", name)
        return out
    except Exception as e:
        RESULTS.append({"check": name, "ok": False, "error": f"{type(e).__name__}: {e}"})
        log.error("FAIL  %s -> %s: %s", name, type(e).__name__, e)
        return None


def wait_for(url: str, timeout: float = 240) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def pct(xs: List[float], q: float) -> float:
    return float(np.percentile(xs, q))


def summarize(xs: List[float]) -> Dict[str, float]:
    return {"n": len(xs), "mean_ms": round(statistics.mean(xs), 2), "p50_ms": round(pct(xs, 50), 2),
            "p95_ms": round(pct(xs, 95), 2), "max_ms": round(max(xs), 2)}


def sample_image_b64(style: int, cat: str, seed: int) -> str:
    from src.data.synthetic_catalog import render_product_image
    mix = np.full(5, 0.02)
    mix[style] = 0.92
    buf = io.BytesIO()
    render_product_image(mix, cat, seed).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def timed(fn: Callable[[], requests.Response], n: int, warmup: int = 2) -> List[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = fn()
        assert r.status_code == 200, r.text[:200]
        out.append((time.perf_counter() - t0) * 1000)
    return out


def api_checks(api: str) -> Dict[str, Any]:
    S = requests.Session()
    bench: Dict[str, Any] = {}

    h = check("GET /health", lambda: S.get(f"{api}/health", timeout=30).json())
    check("health reports GPU, checkpoints, indices, VLM", lambda: (
        h["gpu"]["device"] and h["models"]["two_tower_best.pt"]["exists"] and h["models"]["mmoe_ranker_best.pt"]["exists"]
        and h["indices"]["warm"] == settings.N_WARM_SKUS and h["indices"]["cold_start"] >= settings.N_COLD_SKUS
        and "reachable" in h["vlm"]) or (_ for _ in ()).throw(AssertionError(h)))
    check("GET /apidocs", lambda: S.get(f"{api}/apidocs/", timeout=30).raise_for_status())

    def rec():
        r = S.post(f"{api}/api/v1/recommend", json={"user_id": 11, "k": 10}, timeout=60).json()
        assert len(r["items"]) == 10 and r["cold_in_slate"] >= 3
    check("POST /recommend (user)", rec)
    check("POST /recommend (anonymous)", lambda: S.post(f"{api}/api/v1/recommend", json={}, timeout=60).raise_for_status())
    check("POST /recommend + VLM rationale", lambda: S.post(
        f"{api}/api/v1/recommend", json={"user_id": 3, "include_rationale": True, "rationale_limit": 2}, timeout=180
    ).raise_for_status())
    check("POST /recommend validation -> 422", lambda: (S.post(f"{api}/api/v1/recommend", json={"k": 0}, timeout=30)
                                                       .status_code == 422) or (_ for _ in ()).throw(AssertionError("expected 422")))

    ingest_ms: List[Dict[str, float]] = []

    def ingest(i: int, enrich: bool):
        body = {"title": f"Verify Trail Jacket {int(time.time())}-{i}", "brand": "Summit Lab", "category": "Outerwear",
                "price": 189.0 + i, "margin_pct": 0.44, "inventory": 70, "enrich": enrich,
                "style_tags": ["techwear", "outdoor"], "image_base64": sample_image_b64(2, "Outerwear", 100 + i)}
        r = S.post(f"{api}/api/v1/ingest-sku", json=body, timeout=180)
        r.raise_for_status()
        return r.json()

    j = check("POST /ingest-sku (VLM enrichment on)", lambda: ingest(0, True))
    assert j is None or len(j["target_users"]) == 10
    check("POST /ingest-sku (multipart upload)", lambda: S.post(
        f"{api}/api/v1/ingest-sku", data={"title": "Multipart Runner Shoe", "category": "Footwear", "price": "99",
                                          "enrich": "false"},
        files={"image": ("x.png", base64.b64decode(sample_image_b64(4, "Footwear", 5)), "image/png")}, timeout=60
    ).raise_for_status())
    for i in range(1, 9):                              # hot-path benchmark, enrichment off (VLM measured separately)
        r = check(f"ingest hot-path #{i}", lambda i=i: ingest(i, False))
        if r:
            ingest_ms.append(r["latency_ms"])
    if ingest_ms:
        steady = ingest_ms[1:] if len(ingest_ms) > 1 else ingest_ms        # first call pays CUDA warm-up
        e2i = [x["embed_to_index"] for x in steady]
        bench["hot_ingest"] = {"embed_to_index_ms": summarize(e2i), "embed_gpu_ms": summarize([x["embed_gpu"] for x in steady]),
                               "index_insert_ms": summarize([x["index_insert"] for x in steady]),
                               "first_call_embed_to_index_ms": ingest_ms[0]["embed_to_index"],
                               "target_ms": 100, "meets_target_p95": pct(e2i, 95) < 100}
        check("hot ingest embed->index p95 < 100 ms", lambda: pct(e2i, 95) < 100 or (_ for _ in ()).throw(
            AssertionError(f"p95 {pct(e2i, 95):.1f} ms")))
    if j:
        bench["vlm_enrichment_ms"] = j["latency_ms"]["vlm_enrichment"]
        bench["vlm_source"] = j["vlm"]["source"]

    check("POST /simulate-traffic", lambda: S.post(f"{api}/api/v1/simulate-traffic",
                                                   json={"steps": 2000, "policy": "content_ucb", "reset": True},
                                                   timeout=120).json()["discovery_rate"])
    m = check("GET /metrics", lambda: S.get(f"{api}/api/v1/metrics", timeout=30).json())
    check("metrics lists artifacts", lambda: (len(m["plots"]) >= 4 and len(m["feature_visualizations"]) >= 3
                                              and "offline_metrics.json" in m["metrics"]) or (_ for _ in ()).throw(AssertionError("short")))

    def flows_check():
        cat = S.get(f"{api}/api/v1/flows", timeout=30).json()
        assert len(cat) == 6 and all(len(f["examples"]) >= 2 for f in cat), cat
        rep = S.post(f"{api}/api/v1/flows/run-all", timeout=600).json()
        assert rep["n_examples"] >= 12
        for f in rep["flows"]:
            for e in f["examples"]:
                assert len(e["stages"]) >= 4 and e["overall"] and e["checks"], (f["flow"], e["name"])
        bench["e2e_flows"] = {"examples": rep["n_examples"], "checks_passed": rep["checks_passed"], "checks_total": rep["checks_total"]}
    check("POST /flows/run-all (6 flows x 2 examples, stage + overall metrics)", flows_check)

    # ---- latency & throughput ----
    bench["health"] = summarize(timed(lambda: S.get(f"{api}/health", timeout=30), 20))
    bench["recommend"] = summarize(timed(lambda: S.post(f"{api}/api/v1/recommend", json={"user_id": 21}, timeout=60), 50))
    bench["recommend_anonymous"] = summarize(timed(lambda: S.post(f"{api}/api/v1/recommend", json={}, timeout=60), 30))
    bench["simulate_traffic_2000_sessions"] = summarize(timed(
        lambda: S.post(f"{api}/api/v1/simulate-traffic", json={"steps": 2000}, timeout=120), 5, warmup=1))
    n_req, workers = 200, 8
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        codes = list(ex.map(lambda u: requests.post(f"{api}/api/v1/recommend", json={"user_id": u % 2000}, timeout=60).status_code,
                            range(n_req)))
    el = time.perf_counter() - t0
    bench["recommend_throughput"] = {"requests": n_req, "concurrency": workers, "ok": int(sum(c == 200 for c in codes)),
                                     "req_per_s": round(n_req / el, 1), "wall_s": round(el, 2)}
    return bench


def ui_screenshots(ui: str, api: str) -> None:
    from playwright.sync_api import sync_playwright
    out = settings.SCREENSHOTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    names = ["tab1_live_feed", "tab2_onboarding_studio", "tab3_discovery_simulator", "tab4_visualizations_metrics",
             "tab5_architecture_logs_api"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1000})

        def shot(name: str, height: int = 2400) -> None:
            # Streamlit scrolls an inner container, so grow the viewport to capture the whole tab
            page.set_viewport_size({"width": 1600, "height": height})
            page.wait_for_timeout(2500)
            page.evaluate("""() => { window.scrollTo(0, 0);
                document.querySelectorAll('section.main, [data-testid="stAppViewContainer"], .main').forEach(e => e.scrollTop = 0); }""")
            page.wait_for_timeout(500)
            page.screenshot(path=str(out / f"{name}.png"))
            page.set_viewport_size({"width": 1600, "height": 1000})
            log.info("screenshot %s", name)

        def settle(extra_ms: int = 2500) -> None:
            try:
                page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=60000)
            except Exception:
                pass
            page.wait_for_timeout(extra_ms)

        def tab(i: int) -> None:
            page.locator('button[role="tab"]').nth(i).click()
            settle()

        def go():
            page.goto(ui, wait_until="networkidle", timeout=120000)
            page.wait_for_selector('button[role="tab"]', timeout=120000)
            settle(4000)

        check("Streamlit loads with 6 tabs", lambda: (go(), (page.locator('button[role="tab"]').count() == 6)
                                                      or (_ for _ in ()).throw(AssertionError("expected 6 tabs"))))
        # tab 1: feed + one VLM rationale
        def t1():
            tab(0)
            btn = page.get_by_role("button", name="Generate VLM Style Rationale").first
            btn.click()
            page.wait_for_selector("text=source:", timeout=120000)
            settle(1500)
            shot(names[0])
        check("tab 1 feed + rationale screenshot", t1)

        def t2():
            tab(1)
            page.locator('div[data-baseweb="select"]').first.click()
            page.get_by_text("Techwear storm shell jacket").first.click()
            settle()
            page.get_by_role("button", name="Onboard & Index SKU").click()
            page.wait_for_selector("text=is live in the cold-start index", timeout=180000)
            settle(2500)
            shot(names[1])
        check("tab 2 onboarding screenshot", t2)

        def t3():
            tab(2)
            page.get_by_role("button", name="Run full 14 days").click()
            page.wait_for_selector("text=Discovery rate", timeout=180000)
            settle(3000)
            shot(names[2])
        check("tab 3 simulator screenshot", t3)

        def t4():
            tab(3)
            settle(4000)
            shot(names[3], 6500)
        check("tab 4 visualizations screenshot", t4)

        def t5():
            tab(4)
            page.get_by_role("button", name="Send request").click()
            settle(3000)
            shot(names[4])
        check("tab 5 architecture/API screenshot", t5)

        def t6():
            tab(5)
            titles = {"onboarding": "1 · Zero-click SKU onboarding", "feed_known": "2 · Personalised feed (known shopper)",
                      "feed_anonymous": "3 · Anonymous / cold shopper", "bandit_graduation": "4 · Explore-exploit: discovery to graduation",
                      "guardrails_diversity": "5 · Guardrails & diversity", "vlm_rationale": "6 · VLM shopper rationale"}
            for fid, title in titles.items():
                page.get_by_text(title, exact=True).first.click()
                page.wait_for_selector("text=Overall metrics", timeout=180000)
                settle(3500)
                page.wait_for_selector(f"text=Stage 1", timeout=30000)
                shot(f"tab6_flow_{fid}", 3600)
            page.get_by_role("button", name="Run all flows (save scorecard)").click()
            page.wait_for_selector("text=Scorecard:", timeout=300000)
            settle(3000)
            shot("tab6_flows_scorecard", 3000)
        check("tab 6 end-to-end flows screenshots (6 flows + scorecard)", t6)

        def swagger():
            page.goto(f"{api}/apidocs/", wait_until="networkidle", timeout=60000)
            page.wait_for_selector(".swagger-ui .opblock", timeout=30000)
            page.locator(".opblock-summary").first.click()
            shot("swagger_apidocs", 1400)
        check("Swagger UI screenshot", swagger)
        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=f"http://{settings.API_HOST}:{settings.API_PORT}")
    ap.add_argument("--ui", default=f"http://{settings.API_HOST}:{settings.UI_PORT}")
    ap.add_argument("--no-ui", action="store_true")
    a = ap.parse_args()

    if not wait_for(f"{a.api}/health"):
        log.error("API did not become healthy at %s", a.api)
        sys.exit(2)
    if not a.no_ui:                                   # UI first so screenshots show the clean catalog
        if wait_for(a.ui):
            ui_screenshots(a.ui, a.api)
        else:
            RESULTS.append({"check": "Streamlit reachable", "ok": False, "error": "timeout"})
    bench = api_checks(a.api)
    passed = sum(r["ok"] for r in RESULTS)
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "api": a.api, "ui": None if a.no_ui else a.ui,
              "gpu": requests.get(f"{a.api}/health").json()["gpu"]["device"],
              "benchmarks": bench, "checks": RESULTS, "passed": passed, "total": len(RESULTS)}
    settings.F_LATENCY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("verify_app: %d/%d checks passed -> %s", passed, len(RESULTS), settings.F_LATENCY)
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
