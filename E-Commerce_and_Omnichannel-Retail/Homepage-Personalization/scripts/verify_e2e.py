"""Launch Flask + Streamlit, exercise the live API and capture headless Playwright screenshots.

Usage: python scripts/verify_e2e.py
Writes screenshots to outputs/screenshots/ and a report to outputs/metrics/e2e_verification.json.
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import requests  # noqa: E402

from src.utils.paths import PathManager, load_config  # noqa: E402

cfg = load_config()
pm = PathManager(cfg)
API = f"http://{cfg['api']['host']}:{cfg['api']['port']}"
UI = f"http://127.0.0.1:{cfg['ui']['port']}"
BUDGET = cfg["api"]["latency_budget_ms"]
report: Dict[str, Any] = {"checks": [], "screenshots": []}
procs: List[subprocess.Popen] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print a verification result."""
    report["checks"].append({"name": name, "passed": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""), flush=True)


def wait_for(url: str, timeout: float = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1.0)
    return False


def start(cmd: List[str], log_name: str) -> subprocess.Popen:
    logf = open(pm.log(log_name), "w")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
    procs.append(p)
    return p


def api_checks() -> Dict[str, Any]:
    """Exercise every endpoint, all personas, session click flows and latency."""
    h = requests.get(f"{API}/health").json()
    check("GET /health", h["status"] == "ok", f"device={h['device']} index={h['faiss_index']['size']} backend={h['faiss_index']['backend']}")
    presets = requests.get(f"{API}/api/v1/users/presets").json()["presets"]
    check("GET /users/presets returns 4 personas", len(presets) == 4)
    lat_pipe, lat_http = [], []
    sample: Dict[str, Any] = {}
    for p in presets:
        for k in range(30):
            t = time.perf_counter()
            r = requests.post(f"{API}/api/v1/homepage/recommend", json={"preset_id": p["preset_id"]})
            lat_http.append((time.perf_counter() - t) * 1e3)
            j = r.json()
            lat_pipe.append(j["latency_ms"]["total"])
        ids = [i["item_id"] for c in j["carousels"] for i in c["items"]]
        check(f"recommend[{p['preset_id']}] 4 carousels, deduplicated",
              r.status_code == 200 and len(j["carousels"]) == 4 and len(ids) == len(set(ids)),
              f"displayed={len(ids)} funnel={j['funnel']}")
        sample[p["preset_id"]] = j
    p50, p95, p99 = (float(np.percentile(lat_pipe, q)) for q in (50, 95, 99))
    check(f"inference latency < {BUDGET} ms (p50/p95/p99)", p99 < BUDGET,
          f"pipeline {p50:.1f}/{p95:.1f}/{p99:.1f} ms; HTTP round-trip p50 {np.percentile(lat_http, 50):.1f} ms")
    report["latency"] = {"pipeline_ms": {"p50": p50, "p95": p95, "p99": p99},
                         "http_roundtrip_ms": {"p50": float(np.percentile(lat_http, 50)),
                                               "p95": float(np.percentile(lat_http, 95))}, "n": len(lat_pipe)}

    # real-time session flow: a shopper clicks into a new category; the page must adapt
    from src.data.synthetic_generator import load_dataset
    data = load_dataset(pm.model("synthetic_dataset.pkl"))
    cat_arr, pop, warm = data["item"]["cat"], data["item"]["pop"], ~data["item"]["is_new"]
    names = data["category_names"]
    sid = f"verify-{int(time.time())}"
    base = requests.post(f"{API}/api/v1/homepage/recommend", json={"preset_id": "loyalist", "session_id": sid}).json()
    on_page = {i["category"] for c in base["carousels"] for i in c["items"]}
    skip = on_page | set(next(p for p in presets if p["preset_id"] == "loyalist")["top_categories"])
    click_cat = next(c for c in range(len(names)) if names[c] not in skip)
    clicks = [int(i) for i in np.argsort(-(pop * (cat_arr == click_cat) * warm))[:6]]
    for i in clicks:
        r = requests.post(f"{API}/api/v1/session/event", json={"session_id": sid, "preset_id": "loyalist", "item_id": i, "event_type": "click"})
    click_cat = names[click_cat]
    check("POST /session/event accepts clicks", r.status_code == 200 and r.json()["session_items"][-1] == clicks[-1])
    after = requests.post(f"{API}/api/v1/homepage/recommend", json={"preset_id": "loyalist", "session_id": sid}).json()
    page_share = lambda o, idx=None: np.mean([i["category"] == click_cat for k, c in enumerate(o["carousels"])  # noqa: E731
                                              if idx is None or k == idx for i in c["items"]])
    check(f"real-time clicks in '{click_cat}' adapt the homepage", page_share(after) > page_share(base),
          f"homepage share {page_share(base):.0%} -> {page_share(after):.0%}; Continue carousel "
          f"{page_share(base, 0):.0%} -> {page_share(after, 0):.0%}; Top Picks {page_share(base, 1):.0%} -> {page_share(after, 1):.0%}")
    check("session recommend latency after clicks < budget", after["latency_ms"]["total"] < BUDGET,
          f"{after['latency_ms']['total']:.1f} ms")
    m = requests.get(f"{API}/api/v1/metrics")
    check("GET /metrics serves saved evaluation", m.status_code == 200 and "offline_eval_summary" in m.json())
    check("invalid payload -> 400", requests.post(f"{API}/api/v1/homepage/recommend", json={}).status_code == 400)
    sw = requests.get(f"{API}/apidocs/")
    check("Swagger UI served at /apidocs", sw.status_code == 200)
    return after


def render_json_page(title: str, payload: Dict[str, Any]) -> str:
    body = html.escape(json.dumps(payload, indent=2))
    return f"""<html><body style="margin:0;background:#0f172a;color:#e2e8f0;font:13px/1.45 Consolas,monospace">
<div style="padding:14px 22px;background:#1e293b;border-bottom:1px solid #334155;font:600 15px system-ui">{html.escape(title)}</div>
<pre style="padding:18px 22px;margin:0;white-space:pre-wrap">{body}</pre></body></html>"""


def screenshots(rec: Dict[str, Any]) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True)
        ctx = br.new_context(viewport={"width": 1600, "height": 2300})
        page = ctx.new_page()
        shots = {}

        def snap(name: str, full: bool = True) -> None:
            path = pm.screenshot(name)
            page.screenshot(path=str(path), full_page=full)
            shots[name] = path.stat().st_size
            report["screenshots"].append(name)
            print("saved", path, flush=True)

        # Swagger UI with the recommend operation expanded
        page.goto(f"{API}/apidocs/", wait_until="networkidle")
        page.wait_for_selector(".opblock", timeout=60000)
        try:
            page.locator(".opblock-post", has_text="/api/v1/homepage/recommend").first.click()
            page.wait_for_timeout(600)
        except Exception:
            pass
        snap("swagger_ui.png")

        # API JSON response (rendered from the live response of POST /homepage/recommend)
        compact = dict(rec)
        compact["carousels"] = [{**c, "items": c["items"][:2]} for c in rec["carousels"]]
        compact["expert_gates"] = {k: [round(x, 3) for x in v] for k, v in rec["expert_gates"].items()}
        page.set_content(render_json_page(
            f"POST /api/v1/homepage/recommend -> 200 OK  ({rec['latency_ms']['total']:.1f} ms pipeline; first 2 items per carousel shown)",
            compact))
        snap("api_recommend_response.png")

        # Streamlit tabs
        page.goto(UI, wait_until="domcontentloaded")
        page.wait_for_selector("text=Live session", timeout=240000)
        page.wait_for_timeout(2500)
        page.get_by_role("button", name="Click", exact=True).nth(2).click()  # simulate a real-time click
        page.wait_for_timeout(3000)
        page.wait_for_selector("text=Live session")
        snap("streamlit_tab1_simulator.png")
        page.get_by_role("tab", name=re.compile("End-to-End")).click()
        page.wait_for_selector("text=Overall system metrics", timeout=120000)
        flow_shots = [("Flow 1 - Long-term loyalist", "streamlit_tab2_flow1_loyalist.png", "text=Homepage load"),
                      ("Flow 2 - Real-time session shift", "streamlit_tab2_flow2_session_shift.png", "text=Shifts intent"),
                      ("Flow 3 - Omnichannel BOPIS shopper", "streamlit_tab2_flow3_bopis.png", "text=BOPIS only (pick up today)"),
                      ("Flow 4 - Cold-start visitor", "streamlit_tab2_flow4_cold_start.png", "text=First visit")]
        for label, fname, marker in flow_shots:
            page.get_by_text(label, exact=True).first.click()
            page.wait_for_selector(marker, timeout=60000)
            page.wait_for_timeout(3500)
            snap(fname)
        tabs = [("Funnel", "streamlit_tab3_explainability.png", "text=Candidate funnel"),
                ("Cold-Start", "streamlit_tab4_coldstart_lab.png", "text=Cold-start new-arrival surfacing"),
                ("Evaluation", "streamlit_tab5_metrics_gallery.png", "text=Training & evaluation plots")]
        for label, fname, marker in tabs:
            page.get_by_role("tab", name=re.compile(label)).click()
            page.wait_for_selector(marker, timeout=120000)
            page.wait_for_timeout(3500)
            snap(fname)
        err = page.locator("[data-testid='stException']").count()
        check("Streamlit renders without exceptions", err == 0, f"{err} exception blocks")
        br.close()
    check("10 Streamlit/API screenshots captured", len(shots) == 10 and all(v > 10000 for v in shots.values()), str(shots))


def main() -> int:
    try:
        start([sys.executable, "-m", "src.api.app"], "flask_server.log")
        check("Flask API started", wait_for(f"{API}/health"))
        start([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(cfg["ui"]["port"]),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"], "streamlit_server.log")
        check("Streamlit started", wait_for(f"{UI}/_stcore/health"))
        rec = api_checks()
        screenshots(rec)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
    ok = all(c["passed"] for c in report["checks"])
    report["all_passed"] = ok
    pm.metric("e2e_verification.json").write_text(json.dumps(report, indent=2))
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
