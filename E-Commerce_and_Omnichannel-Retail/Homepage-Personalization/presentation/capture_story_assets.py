"""Capture per-flow Streamlit element screenshots used as story images in the deck."""
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "assets"
PORT = 8512
FLOWS = [("Flow 1 - Long-term loyalist", "f1", "text=Homepage load"),
         ("Flow 2 - Real-time session shift", "f2", "text=Shifts intent"),
         ("Flow 3 - Omnichannel BOPIS shopper", "f3", "text=Step 2: BOPIS only (pick up today)"),
         ("Flow 4 - Cold-start visitor", "f4", "text=Step 1: First visit")]

proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(PORT),
                         "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(180):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/_stcore/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(1)
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True)
        page = br.new_context(viewport={"width": 1600, "height": 2300}, device_scale_factor=1.25).new_page()
        page.goto(f"http://127.0.0.1:{PORT}", wait_until="domcontentloaded")
        page.wait_for_selector("text=Live session", timeout=240000)
        page.get_by_role("tab").filter(has_text="End-to-End").click()
        page.wait_for_selector("text=Overall system metrics", timeout=120000)
        for label, fid, marker in FLOWS:
            page.get_by_text(label, exact=True).first.click()
            page.wait_for_selector(marker, timeout=60000)
            page.wait_for_timeout(3500)
            head = page.get_by_text("End-to-end flows: every stage, with metrics").first.bounding_box()
            tabs = page.locator('[role="tablist"]:visible').last.bounding_box()
            page.screenshot(path=str(OUT / f"{fid}_summary.png"), full_page=True,
                            clip={"x": 330, "y": head["y"] - 10, "width": 1240, "height": tabs["y"] - head["y"] - 5})
            exps = page.locator('[data-testid="stExpander"]:visible')
            for i in range(exps.count()):
                exps.nth(i).screenshot(path=str(OUT / f"{fid}_step{i + 1}.png"))
            print(fid, "steps:", exps.count(), flush=True)
        br.close()
finally:
    proc.terminate()
    proc.wait(timeout=20)
