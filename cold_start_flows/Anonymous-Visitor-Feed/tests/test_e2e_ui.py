"""Playwright E2E: launches Flask API + Streamlit, runs an anonymous session, screenshots 5 tabs + Swagger UI."""
import os, subprocess, sys, time
from pathlib import Path
import pytest, requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import get_config

cfg = get_config()
API = "http://%s:%d" % (cfg.api["host"], cfg.api["port"]); UI = "http://127.0.0.1:%d" % cfg.ui["port"]
SHOTS = cfg.sub("screenshots")


def _wait(url, timeout=150):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200: return
        except Exception: time.sleep(1.5)
    raise RuntimeError("timeout waiting for " + url)


@pytest.fixture(scope="module")
def servers():
    env = dict(os.environ, PYTHONIOENCODING="utf-8"); logs = cfg.sub("logs")
    api = subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], cwd=ROOT, env=env, stdout=open(logs / "e2e_api.out", "w"), stderr=subprocess.STDOUT)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"), "--server.port", str(cfg.ui["port"]),
                           "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=open(logs / "e2e_ui.out", "w"), stderr=subprocess.STDOUT)
    try:
        _wait(API + "/health"); _wait(UI + "/healthz" if False else UI)
        yield
    finally:
        for p in (ui, api):
            p.terminate()
            try: p.wait(10)
            except Exception: p.kill()


def test_api_session_flow(servers):
    ctx = dict(utm_source="tiktok", referrer="tiktok.com", device="ios", geo="us-west", hour=21)
    r = requests.post(API + "/api/v1/feed/recommend", json=dict(session_id="e2e", context=ctx)).json()
    assert r["stage"] == "zero_click_bandit"
    first = r["items"][0]["item_id"]
    f = requests.post(API + "/api/v1/feed/feedback", json=dict(session_id="e2e", item_id=first, action="click")).json(); assert f["reward"] == 0.1
    requests.post(API + "/api/v1/feed/feedback", json=dict(session_id="e2e", item_id=first, action="add_to_cart"))
    f = requests.post(API + "/api/v1/feed/feedback", json=dict(session_id="e2e", item_id=first, action="purchase", margin=0.4)).json(); assert abs(f["reward"] - 0.8) < 1e-6
    r2 = requests.post(API + "/api/v1/feed/recommend", json=dict(session_id="e2e", context=ctx)).json()
    assert r2["stage"] == "hybrid_sasrec_bandit" and r2["latency_ms"]["total"] < 50


def test_ui_flow_and_screenshots(servers):
    from playwright.sync_api import sync_playwright, expect
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1500, "height": 1000}); pg.set_default_timeout(60000)
        pg.goto(API + "/apidocs/"); pg.wait_for_selector(".opblock", state="attached"); pg.wait_for_timeout(1500); pg.screenshot(path=str(SHOTS / "00_swagger_ui.png"), full_page=True)
        pg.goto(UI); pg.wait_for_selector("text=Live anonymous visitor simulator"); pg.wait_for_timeout(1500)
        expect(pg.get_by_text("zero_click_bandit").first).to_be_visible()
        pg.screenshot(path=str(SHOTS / "01_tab1_t0_cold_start_feed.png"), full_page=True)
        # click -> dwell -> add -> buy : feed must hand off to the hybrid stage
        pg.get_by_role("button", name="Click", exact=True).first.click(); pg.wait_for_selector("text=hybrid_sasrec_bandit"); pg.wait_for_timeout(800)
        pg.get_by_role("button", name="Dwell", exact=True).nth(1).click(); pg.wait_for_timeout(2500)
        pg.get_by_role("button", name="Add", exact=True).nth(2).click(); pg.wait_for_timeout(2500)
        pg.get_by_role("button", name="Buy", exact=True).nth(0).click(); pg.wait_for_selector("text=shaped reward"); pg.wait_for_timeout(1500)
        pg.get_by_role("button", name="Explain intent with qwen3-vl-30b-a3b-instruct").click(); pg.wait_for_selector("text=/\\[(llm|fallback)\\]/", timeout=90000); pg.wait_for_timeout(800)
        pg.screenshot(path=str(SHOTS / "02_tab1_after_interactions_intent_lock_in.png"), full_page=True)
        tabs = pg.get_by_role("tab")
        tabs.nth(1).click(); pg.wait_for_selector("text=Exploration decay schedule"); pg.wait_for_timeout(1500)
        pg.get_by_role("button", name="Run online simulation").click(); pg.wait_for_selector("text=cumulative shaped reward", timeout=120000); pg.wait_for_timeout(1500)
        pg.screenshot(path=str(SHOTS / "03_tab2_explore_exploit_lab.png"), full_page=True)
        tabs.nth(2).click(); pg.get_by_role("button", name="Ingest SKU").click(); pg.wait_for_selector("text=Probe sessions", timeout=150000); pg.wait_for_timeout(1500)
        pg.screenshot(path=str(SHOTS / "04_tab3_cold_start_ingestion.png"), full_page=True)
        tabs.nth(3).click(); pg.wait_for_selector("text=Off-policy evaluation"); pg.wait_for_timeout(2500)
        pg.screenshot(path=str(SHOTS / "05_tab4_ope_kpi.png"), full_page=True)
        tabs.nth(4).click(); pg.wait_for_selector("text=Artifacts browser"); pg.wait_for_timeout(2000)
        pg.screenshot(path=str(SHOTS / "06_tab5_telemetry_artifacts.png"), full_page=True)
        pg.set_viewport_size({"width": 1500, "height": 2300})
        tabs.nth(5).click(); pg.wait_for_selector("text=End-to-end flows"); pg.get_by_role("button", name="Run all flows live now").click()
        pg.wait_for_selector("text=Overall metrics (all journeys)", timeout=240000); pg.wait_for_timeout(2500)
        pg.screenshot(path=str(SHOTS / "07_tab6_flows_overview.png"), full_page=True)
        for n, name in enumerate(["F1", "F2", "F3", "F4", "F5"], 1):
            pg.get_by_text(name + " \u00b7", exact=False).first.click(); pg.wait_for_selector("text=Flow aggregate"); pg.wait_for_timeout(2500)
            pg.screenshot(path=str(SHOTS / ("%02d_tab6_flow_%s.png" % (7 + n, name.lower()))), full_page=True)
        b.close()
    shots = sorted(SHOTS.glob("*.png")); assert len(shots) >= 13 and all(s.stat().st_size > 20000 for s in shots)
