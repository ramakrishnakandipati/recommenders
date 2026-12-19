"""Capture Streamlit screenshots (Playwright/Chromium) of every tab into outputs/screenshots/.

Usage: python scripts/capture_screenshots.py [--port 8512]
Starts its own headless Streamlit (VLM forced offline so the live tab is deterministic) and stops only that process.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "screenshots"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8512)
    ap.add_argument("--live-vlm", action="store_true", help="leave the VLM enabled for the live-cart shot")
    args = ap.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "VLM_FORCE_OFFLINE": "0" if args.live_vlm else "1", "PYTHONIOENCODING": "utf-8"}
    log = open(ROOT / "outputs" / "logs" / "streamlit_shots.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.headless", "true",
                             "--server.port", str(args.port), "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(120):
            try:
                if requests.get(url + "/_stcore/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        with sync_playwright() as pw:
            br = pw.chromium.launch()
            page = br.new_page(viewport={"width": 1600, "height": 1000})
            page.goto(url)
            page.wait_for_selector("text=Omnichannel Cart Cross-Sell Workbench", timeout=180000)

            def settle(extra: float = 2.5) -> None:
                page.wait_for_timeout(int(extra * 1000))
                page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120000)

            def shot(name: str, height: int = 2400) -> None:
                page.set_viewport_size({"width": 1600, "height": height})
                settle(1.5)
                page.screenshot(path=str(SHOTS / f"{name}.png"))
                print("saved", name)

            def open_tab(label: str) -> None:
                page.get_by_role("tab", name=label).first.click()
                settle()

            settle(4)
            shot("01_live_cart_checkout", 1900)
            page.get_by_role("button", name="BOPIS Store #102").first.click(); settle(5)
            shot("02_live_cart_bopis_scenario", 1900)
            open_tab("End-to-End Flows")
            shot("03_flows_overview_free_shipping", 3300)
            for i, (flow, ex) in enumerate([("BOPIS store parity", 0), ("Substitute suppression", 0), ("Substitute suppression", 1),
                                            ("Complete the Look", 0)]):
                page.locator("[data-testid=stRadio] label:visible", has_text=flow).first.click(); settle(3)
                page.get_by_role("tab", name=f"Example {ex + 1}").first.click(); settle(2)
                shot(f"0{4 + i}_flow_{flow.split()[0].lower()}_example{ex + 1}", 3600)
            open_tab("Rules & Guardrail X-Ray"); shot("08_rules_guardrail_xray", 1900)
            open_tab("Model & Graph Explorer"); shot("09_model_graph_explorer", 2700)
            open_tab("Evaluation & GPU Telemetry"); shot("10_evaluation_gpu_telemetry", 2700)
            br.close()
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
