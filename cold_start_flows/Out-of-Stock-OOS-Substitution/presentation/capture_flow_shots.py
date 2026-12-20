"""Capture Streamlit Tab 6 (End-to-End Flows) for each of the five flows -> presentation/assets/flowN_{overview,ex1,ex2}.png.

Starts its own Flask + Streamlit (ports 5000/8501 must be free), clicks 'Explain with Qwen3-VL' on both examples
(real VLM if LM Studio is up, labelled rule fallback otherwise) and stops only the processes it started.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "assets"
FLOWS = ["warm_high", "warm_blend", "cold_start", "stock_pressure", "facet_conflict"]


def wait_http(url: str, secs: int = 120) -> None:
    t = time.time()
    while time.time() - t < secs:
        try:
            if requests.get(url, timeout=2).status_code < 500:
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError("not ready: " + url)


def kill_tree(p: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def main() -> int:
    for port in (5000, 8501):
        try:
            requests.get("http://127.0.0.1:%d/" % port, timeout=1)
            print("port %d already in use - stop it first" % port); return 1
        except Exception:
            pass
    OUT.mkdir(exist_ok=True)
    procs = []
    try:
        procs.append(subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        wait_http("http://127.0.0.1:5000/health")
        procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", "8501", "--server.headless", "true",
                                       "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        wait_http("http://127.0.0.1:8501/")
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            page = b.new_page(viewport={"width": 1500, "height": 1000})
            page.set_default_timeout(90_000)
            page.goto("http://127.0.0.1:8501/", wait_until="domcontentloaded")
            page.wait_for_selector('button[role="tab"]')
            page.wait_for_timeout(3000)
            page.locator('button[role="tab"]').nth(5).click()
            page.wait_for_timeout(1500)
            for i, fk in enumerate(FLOWS, 1):
                page.set_viewport_size({"width": 1500, "height": 1000})
                page.locator('div[data-baseweb="select"]:visible').first.click()
                page.get_by_role("option", name=re.compile("Flow %d" % i)).first.click()
                page.wait_for_selector("h3:has-text('Flow %d')" % i)
                page.wait_for_selector("h4:has-text('Example 2')")
                page.wait_for_timeout(1500)
                for n in range(2):
                    page.get_by_role("button", name="Explain with Qwen3-VL").nth(n).click()
                    page.wait_for_function("(k) => (document.body.innerText.match(/API round-trip/g) || []).length >= k", arg=n + 1, timeout=120_000)
                page.wait_for_function("() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)")
                h = page.evaluate("() => { const s = document.querySelector('section.main'); return s ? s.scrollHeight : document.body.scrollHeight; }")
                page.set_viewport_size({"width": 1500, "height": int(min(h + 60, 16000))})
                page.wait_for_timeout(1500)
                page.evaluate("() => { const s = document.querySelector('section.main'); if (s) s.scrollTo(0, 0); }")
                full = OUT / ("_full_flow%d.png" % i)
                page.screenshot(path=str(full))
                y = {k: page.locator(sel).first.bounding_box()["y"] for k, sel in
                     (("flow", "h3:has-text('Flow %d')" % i), ("ex1", "h4:has-text('Example 1')"), ("ex2", "h4:has-text('Example 2')"))}
                im = Image.open(full)
                x0, x1 = 340, 1490
                im.crop((x0, int(y["flow"]) - 6, x1, int(y["ex1"]) - 24)).save(OUT / ("flow%d_overview.png" % i))
                im.crop((x0, int(y["ex1"]) - 10, x1, int(y["ex2"]) - 30)).save(OUT / ("flow%d_ex1.png" % i))
                im.crop((x0, int(y["ex2"]) - 10, x1, min(im.height, int(y["ex2"]) + 2300))).save(OUT / ("flow%d_ex2.png" % i))
                full.unlink()
                print("captured flow", i, {k: int(v) for k, v in y.items()})
            b.close()
    finally:
        for p in procs:
            kill_tree(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
