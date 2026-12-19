"""Headless Playwright E2E: click through all 6 Streamlit tabs, run a live recommendation + feedback loop, capture screenshots.

Requires the Flask API and Streamlit UI to be running (run_e2e.sh starts both).
"""
from __future__ import annotations

import os
import re

import pytest
import requests
from playwright.sync_api import sync_playwright

from config.settings import get_settings

S = get_settings()
UI = os.getenv("UI_URL", f"http://localhost:{S.streamlit_port}")
API = os.getenv("API_URL", f"http://localhost:{S.flask_port}")
SHOTS = S.shot_dir
WAIT = 90_000


def snap(page, path):
    """Screenshot only after Streamlit has finished re-running (stale elements are rendered faded while it runs)."""
    page.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=WAIT)
    page.wait_for_timeout(1200)
    page.screenshot(path=str(path), full_page=True)


def test_streamlit_command_center_end_to_end():
    for url in (f"{API}/health", f"{UI}/healthz"):
        try:
            assert requests.get(url, timeout=5).status_code == 200
        except Exception as e:
            pytest.fail(f"{url} not reachable ({e}); start servers via run_e2e.sh")
    SHOTS.mkdir(parents=True, exist_ok=True)
    before = requests.get(f"{API}/health", timeout=10).json()["models"]["bandit_online_updates"]
    console_errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 3600})
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.goto(UI, wait_until="networkidle")
        page.get_by_text("Live B2B Bundle Concierge").first.wait_for(timeout=WAIT)
        tabs = page.locator('button[role="tab"]')
        assert tabs.count() == 6, f"expected 6 tabs, found {tabs.count()}"

        # ---- Tab 1: live recommendation + feedback loop
        page.get_by_role("button", name="Assemble bundles").click()
        page.get_by_text("Top-3 contextual bundles").wait_for(timeout=WAIT)
        page.get_by_text("Executive justification").wait_for(timeout=WAIT)
        assert page.get_by_text("Package total (opaque)").count() >= 3
        snap(page, SHOTS / "tab1_bundle_concierge.png")
        page.get_by_role("button", name="Send feedback to bandit").click()
        page.get_by_text(re.compile(r"Bandit updated")).wait_for(timeout=WAIT)
        assert page.locator('[data-testid="stException"]').count() == 0, "Streamlit exception on tab 1"
        snap(page, SHOTS / "tab1_feedback_update.png")

        # ---- Tab 2..5
        checks = [("tab2_causal_uplift.png", "Causal Uplift & NDR Optimisation", "Persuadables vs Sure Things"),
                  ("tab3_bandit_lab.png", "Contextual Bandit & Sparse Telemetry Lab", "Exploration width"),
                  ("tab4_ope_margin.png", "Off-Policy Evaluation & Margin Guardrails", "Margin-floor audit"),
                  ("tab5_vlm_telemetry.png", "VLM Chart Diagnostics & System Telemetry", "Multimodal chart audit")]
        for i, (shot, heading, marker) in enumerate(checks, start=1):
            tabs.nth(i).click()
            page.get_by_text(heading).first.wait_for(timeout=WAIT)
            page.get_by_text(marker).first.wait_for(timeout=WAIT)
            if i == 3:                                   # live margin audit log must now contain our recommendation
                page.get_by_text("Live margin audit log").wait_for(timeout=WAIT)
            if i == 4:
                page.get_by_role("button", name="Run full chart audit").click()
                page.get_by_text(re.compile(r"chart\(s\) audited")).first.wait_for(timeout=WAIT)
            page.wait_for_timeout(1500)
            assert page.locator('[data-testid="stException"]').count() == 0, f"Streamlit exception on tab {i + 1}"
            snap(page, SHOTS / shot)
        # ---- Tab 6: end-to-end flows, one screenshot per flow
        page.set_viewport_size({"width": 1500, "height": 7600})          # flows tab is long; avoid clipped full-page shots
        tabs.nth(5).click()
        page.get_by_text("End-to-End Flows: scenarios").first.wait_for(timeout=WAIT)
        page.get_by_text("Overall scorecard", exact=True).wait_for(timeout=WAIT)
        flow_titles = [("cold_start", "Cold-start SMB with sparse telemetry", "A small account with almost no booking history"),
                       ("persuadable", "Persuadable mid-market / enterprise: opaque saver", "A data-rich account whose NDR"),
                       ("sure_thing", "Sure Thing: discount suppression", "An account that would renew and expand anyway"),
                       ("guardrails", "Guardrail stress: strict policy, thin budget, long trip", "A Strict-policy account with little budget"),
                       ("learning", "Online learning loop: feedback moves the posterior", "The same recommendation is followed")]
        for key, title, marker in flow_titles:
            page.get_by_text(title, exact=True).first.click()
            page.get_by_text(marker).first.wait_for(timeout=WAIT)      # new flow actually rendered (not the previous one)
            page.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=WAIT)
            page.get_by_text("Stage-by-stage metrics").wait_for(timeout=WAIT)
            page.get_by_text("Stage 3b · Contextual bandit (NBA arm)").first.wait_for(timeout=WAIT)
            if key == "learning":
                page.get_by_text("Posterior trajectory of the chosen arm").wait_for(timeout=WAIT)
            page.get_by_text("All flows at a glance").wait_for(timeout=WAIT)
            page.wait_for_timeout(1500)
            assert page.locator('[data-testid="stException"]').count() == 0, f"Streamlit exception on flow {key}"
            assert page.get_by_text("❌ FAIL").count() == 0, f"flow check failed in {key}"
            snap(page, SHOTS / f"tab6_flow_{key}.png")
        assert not page.get_by_text(re.compile(r"Traceback|StreamlitAPIException")).count()
        browser.close()
    after = requests.get(f"{API}/health", timeout=10).json()["models"]["bandit_online_updates"]
    assert after == before + 1, "feedback click must update the live GPU bandit"
    shots = sorted(p.name for p in SHOTS.glob("*.png"))
    assert len(shots) >= 11, shots
    assert not console_errors, console_errors
