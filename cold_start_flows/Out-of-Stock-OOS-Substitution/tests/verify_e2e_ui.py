"""Playwright visual verification: captures Swagger UI and all 6 Streamlit tabs into outputs/screenshots/.

Usage: python tests/verify_e2e_ui.py   (API + Streamlit must already be running; run_e2e.sh starts them)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Callable, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playwright.sync_api import Page, TimeoutError as PWTimeout, sync_playwright  # noqa: E402

from config.settings import settings  # noqa: E402

API = os.environ.get("API_URL", "http://127.0.0.1:%d" % settings.api_port)
UI = os.environ.get("UI_URL", "http://127.0.0.1:%d" % settings.ui_port)
OUT = settings.dirs["screenshots"]
FAILS: List[str] = []


def fit_and_shoot(page: Page, name: str, max_h: int = 7000) -> None:
    """Streamlit scrolls inside its own container: grow the viewport to the content height, then screenshot."""
    page.wait_for_timeout(600)
    h = page.evaluate("""() => { const s = document.querySelector('section.main') || document.querySelector('[data-testid=stAppViewContainer]');
                               return s ? s.scrollHeight : document.body.scrollHeight; }""")
    page.set_viewport_size({"width": 1500, "height": int(min(max(h + 40, 900), max_h))})
    page.wait_for_timeout(900)
    page.evaluate("() => { const s = document.querySelector('section.main'); if (s) s.scrollTo(0, 0); window.scrollTo(0, 0); }")
    page.wait_for_timeout(300)
    path = OUT / name
    page.screenshot(path=str(path))
    if not path.exists() or path.stat().st_size < 20_000:
        FAILS.append("%s too small / missing" % name)
    print("captured %-38s %6.0f KB" % (name, path.stat().st_size / 1024))
    page.set_viewport_size({"width": 1500, "height": 1000})


def no_exception(page: Page, label: str) -> None:
    n = page.locator('[data-testid="stException"], .stException').count()
    if n:
        FAILS.append("%s: %d Streamlit exception block(s)" % (label, n))
        print("!! exception on", label, page.locator('[data-testid="stException"], .stException').first.inner_text()[:400])


def wait_text(page: Page, text: str, timeout: int = 90_000) -> bool:
    try:
        page.get_by_text(text, exact=False).first.wait_for(state="visible", timeout=timeout)
        return True
    except PWTimeout:
        FAILS.append("timeout waiting for text: %r" % text)
        return False


def wait_images(page: Page) -> None:
    page.wait_for_function("() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)", timeout=30_000)


def open_tab(page: Page, idx: int) -> None:
    page.locator('button[role="tab"]').nth(idx).click()
    page.wait_for_timeout(1200)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 1000})

        # ---------------- Swagger UI
        page.goto(API + "/apidocs/", wait_until="networkidle")
        page.wait_for_selector(".swagger-ui .opblock", timeout=30_000)
        for op in ("/api/v1/substitute", "/api/v1/cold-start/enrich"):
            page.locator('.opblock-summary-path[data-path="%s"]' % op).first.click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "swagger_api_docs.png"), full_page=True)
        print("captured swagger_api_docs.png")

        # ---------------- Streamlit
        page.goto(UI, wait_until="domcontentloaded")
        page.wait_for_selector('button[role="tab"]', timeout=90_000)
        page.set_default_timeout(60_000)

        # Tab 1: shopper PDP (auto-runs a search incl. Qwen rationales)
        wait_text(page, "Recommended in-stock replacements", 120_000)
        wait_text(page, "Cart Recovery Rate")
        try:
            page.get_by_role("button", name="Replace in Cart").first.click()
            wait_text(page, "Cart recovered with", 30_000)
        except PWTimeout:
            FAILS.append("could not click Replace in Cart")
        wait_images(page)
        no_exception(page, "tab1")
        fit_and_shoot(page, "tab1_shopper_pdp_recovery.png")

        # Tab 2: alpha tuner
        open_tab(page, 1)
        wait_text(page, "Filtered-out candidates audit")
        wait_images(page)
        no_exception(page, "tab2")
        fit_and_shoot(page, "tab2_hybrid_alpha_tuner.png")

        # Tab 3: cold-start VLM inspector (button triggers VLM + CLIP + index)
        open_tab(page, 2)
        page.get_by_role("button", name=re.compile("Inspect with Qwen3-VL")).first.click()
        wait_text(page, "Immediate cold-start recommendations", 180_000)
        wait_images(page)
        no_exception(page, "tab3")
        fit_and_shoot(page, "tab3_cold_start_vlm_inspector.png")

        # Tab 4: evaluation gallery
        open_tab(page, 3)
        wait_text(page, "Slice metrics")
        page.wait_for_timeout(2500)
        wait_images(page)
        no_exception(page, "tab4")
        fit_and_shoot(page, "tab4_offline_eval_diagnostics.png", max_h=9000)

        # Tab 5: telemetry + live API tester (send a substitute request)
        open_tab(page, 4)
        wait_text(page, "Live API payload tester")
        try:
            page.get_by_text("GET /health", exact=True).first.click()
            page.get_by_text("POST /api/v1/substitute", exact=True).first.click()
            page.wait_for_timeout(800)
        except PWTimeout:
            print("endpoint selector not changed; sending default request")
        page.get_by_role("button", name="Send request").first.click()
        wait_text(page, "in ", 30_000)
        page.wait_for_timeout(1500)
        no_exception(page, "tab5")
        fit_and_shoot(page, "tab5_system_telemetry_api.png")

        # Tab 6: end-to-end flows (cold-start flow selected; ask Qwen to explain example 1)
        open_tab(page, 5)
        wait_text(page, "End-to-end flows")
        try:
            page.locator('div[data-baseweb="select"]:visible').first.click()
            page.get_by_role("option", name=re.compile("Flow 3")).first.click()
            page.wait_for_timeout(2500)
            wait_text(page, "Example 2")
            page.get_by_role("button", name="Explain with Qwen3-VL").first.click()
            wait_text(page, "API round-trip", 120_000)
        except PWTimeout:
            FAILS.append("tab6 flow selection / Qwen explain did not complete")
        wait_images(page)
        page.wait_for_timeout(1500)
        no_exception(page, "tab6")
        fit_and_shoot(page, "tab6_end_to_end_flows.png", max_h=12000)
        browser.close()

    if FAILS:
        print("\nUI VERIFICATION FAILED:\n - " + "\n - ".join(FAILS))
        return 1
    print("\nUI verification passed: 7 screenshots written to", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
