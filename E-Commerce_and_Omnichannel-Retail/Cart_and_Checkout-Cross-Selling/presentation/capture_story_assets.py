"""Capture per-flow, per-example Streamlit clips (cart + stage cards, final carousel) used as story images in the deck."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "assets"
PORT = 8513
FLOWS = [("Free-shipping bridge", "f1"), ("BOPIS store parity", "f2"), ("Substitute suppression", "f3"), ("Complete the Look", "f4")]

env = {**os.environ, "VLM_FORCE_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(PORT), "--server.headless", "true",
                         "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(180):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(1)
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        page = br.new_context(viewport={"width": 1600, "height": 3400}, device_scale_factor=1.25).new_page()
        page.goto(f"http://127.0.0.1:{PORT}")
        page.wait_for_selector("text=Omnichannel Cart Cross-Sell Workbench", timeout=180000)
        page.get_by_role("tab", name="End-to-End Flows").first.click()

        def settle(s: float = 2.5) -> None:
            page.wait_for_timeout(int(s * 1000))
            page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120000)

        def y_of(text: str) -> float:
            return page.get_by_text(text, exact=True).locator("visible=true").first.bounding_box()["y"]

        def y_of_pop() -> float:  # label text varies with the carts count
            return page.get_by_text("Population for this flow", exact=False).locator("visible=true").first.bounding_box()["y"]

        settle(4)
        y0, y1 = y_of("Overall scorecard (all test carts, live pipeline)"), y_of_pop()
        page.screenshot(path=str(OUT / "scorecard.png"), clip={"x": 60, "y": y0 - 20, "width": 1480, "height": y1 - y0 - 10})
        for flow, tag in FLOWS:
            page.locator("[data-testid=stRadio] label:visible", has_text=flow).first.click(); settle(3)
            yp = y_of_pop()
            page.screenshot(path=str(OUT / f"{tag}_population.png"), clip={"x": 60, "y": yp - 10, "width": 1480, "height": 600})
            for ex in (1, 2):
                page.get_by_role("tab", name=f"Example {ex}").first.click(); settle(2)
                ty = page.get_by_role("tab", name=f"Example {ex}").first.bounding_box()["y"]
                yc = y_of("Final carousel")
                page.screenshot(path=str(OUT / f"{tag}_ex{ex}_stages.png"), clip={"x": 60, "y": ty - 8, "width": 1480, "height": yc - ty - 4})
                page.screenshot(path=str(OUT / f"{tag}_ex{ex}_carousel.png"), clip={"x": 60, "y": yc - 8, "width": 1480, "height": 620})
                print("captured", tag, ex)
        br.close()
finally:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
