"""Headless Playwright verification of the 5 Streamlit tabs + full-page screenshots into outputs/screenshots/."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings, out_dir  # noqa: E402

UI = os.getenv("UI_URL", f"http://127.0.0.1:{load_settings().ui.port}")
# (tab label, sub-tab label or None, heading expected, screenshot file, expected texts)
TABS = [
    ("1 · Live Feed Simulator", None, "Live Two-Sided Feed Simulator", "tab1_live_feed_simulator.png", ["Unconstrained Relevance Feed", "Constrained Marketplace Feed"]),
    ("2 · Trade-off & Pareto", None, "Marketplace Trade-off & Pareto Frontier", "tab2_pareto_tradeoff.png", ["Policy comparison"]),
    ("3 · Model Diagnostics & GPU", None, "Multi-Objective Model Diagnostics & GPU Telemetry", "tab3_model_diagnostics_gpu.png", ["Live CUDA telemetry"]),
    ("4 · Liquidity & Fairness", None, "Supply Liquidity & Seller Fairness Inspector", "tab4_liquidity_fairness.png", ["Distressed inventory"]),
    ("5 · VLM Co-Pilot", None, "Qwen3-VL Multimodal Merchandising Co-Pilot", "tab5_vlm_copilot.png", ["Natural-language objective"]),
    ("6 · End-to-End Flows", "Overview", "End-to-End Flows", "tab6_flows_overview.png", ["Overall scorecard", "Worked flows (2 examples each)"]),
    ("6 · End-to-End Flows", "Flow 1", "Flow 1 · Last-minute stay with distressed inventory", "tab6_flow1_distressed_stay.png", ["Metrics at each stage", "Overall expected outcomes"]),
    ("6 · End-to-End Flows", "Flow 2", "Flow 2 · Cold-start seller discovery (Lagrangian fairness)", "tab6_flow2_cold_start.png", ["Metrics at each stage", "Overall expected outcomes"]),
    ("6 · End-to-End Flows", "Flow 3", "Flow 3 · Margin vs cancellation-risk trade-off", "tab6_flow3_margin_cancel.png", ["Metrics at each stage", "Overall expected outcomes"]),
    ("6 · End-to-End Flows", "Flow 4", "Flow 4 · Dinner-time delivery with sponsored slots (GSP + diversity)", "tab6_flow4_dinner_ads.png", ["Metrics at each stage", "Overall expected outcomes"]),
]


def settle(page, timeout: int = 90_000) -> None:
    """Wait until Streamlit is idle (no running status widget, no skeleton)."""
    page.wait_for_timeout(600)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]') && !document.querySelector('[data-testid=\"stSkeleton\"]')", timeout=timeout)
    page.wait_for_timeout(1200)


def main() -> int:
    shots = out_dir("screenshots")
    failures: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1700, "height": 1000})
        page.goto(UI, wait_until="networkidle", timeout=120_000)
        page.wait_for_selector('[data-testid="stApp"]', timeout=60_000)
        settle(page)
        for tab_label, sub_label, heading, fname, expect in TABS:
            key = f"{tab_label} / {sub_label}" if sub_label else tab_label
            page.get_by_role("tab", name=tab_label, exact=True).click()
            settle(page)
            if sub_label:
                page.get_by_role("tab", name=sub_label).first.click()
                settle(page)
            try:
                page.get_by_role("heading", name=heading).first.wait_for(timeout=30_000)
            except Exception:
                failures.append(f"{key}: heading '{heading}' not found")
            exc = page.locator('[data-testid="stException"]').count()
            if exc:
                failures.append(f"{key}: {exc} Streamlit exception(s): {page.locator('[data-testid=\"stException\"]').first.inner_text()[:300]}")
            alerts = [t for t in page.locator('[data-testid="stAlert"]').all_inner_texts() if ("API" in t and ("unreachable" in t or "->" in t)) or "flow unavailable" in t]
            if alerts:
                failures.append(f"{key}: error banner: {alerts[0][:200]}")
            body = page.locator("body").inner_text()
            for e in expect:
                if e not in body:
                    failures.append(f"{key}: expected text '{e}' missing")
            # grow the viewport to the page's scroll height so the full-page capture is not clipped by Streamlit's inner scroller
            h = page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); return m ? m.scrollHeight : document.body.scrollHeight; }")
            page.set_viewport_size({"width": 1700, "height": int(min(max(h + 80, 900), 15000))})
            page.wait_for_timeout(1200)
            page.screenshot(path=str(shots / fname), full_page=True)
            page.set_viewport_size({"width": 1700, "height": 1000})
            print(f"[{'FAIL' if any(f.startswith(key) for f in failures) else 'ok'}] {key} -> {shots / fname}")
        browser.close()
    if failures:
        print("\nUI VERIFICATION FAILED:\n  " + "\n  ".join(failures))
        return 1
    print(f"\nAll 6 tabs (10 views) rendered without errors. Screenshots: {shots}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
