"""End-to-end verification: pytest -> Flask API (SHIP_TO_HOME + BOPIS, VLM fallback + live) -> Streamlit boot.

Usage: python verify_app.py [--skip-pytest] [--skip-streamlit]
Only processes started by this script are stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import LOG_DIR, ensure_dirs, load_env  # noqa: E402

load_env()
ensure_dirs()
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def wait_http(url: str, timeout: float, proc: subprocess.Popen) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1.0)
    return False


def start(cmd: list[str], env_extra: dict[str, str], log: Path) -> subprocess.Popen:
    env = {**os.environ, **env_extra, "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


def exercise_api(base: str, expect_vlm: str) -> None:
    """Hit the API; ``expect_vlm`` is 'fallback' or 'live'."""
    h = requests.get(f"{base}/health", timeout=30).json()
    check(f"/health ({expect_vlm})", h.get("status") == "ok" and "cuda_available" in h and h["faiss_index_count"] >= 2,
          f"gpu={h.get('device_name')} vram={h.get('vram_gb')}GB vlm_reachable={h['vlm']['reachable']}")
    ship = requests.post(f"{base}/api/v1/recommend/cart", timeout=30, json={
        "cart_skus": ["SKU_0012", "SKU_0045"], "fulfillment_mode": "SHIP_TO_HOME", "free_shipping_threshold": 75.0, "top_k": 6}).json()
    check("recommend SHIP_TO_HOME", 0 < len(ship["recommendations"]) <= 6 and ship["latency_ms"]["total_ms"] > 0,
          f"{len(ship['recommendations'])} recs, {ship['latency_ms']}")
    bop = requests.post(f"{base}/api/v1/recommend/cart", timeout=30, json={
        "cart_skus": ["SKU_0012", "SKU_0045"], "fulfillment_mode": "BOPIS", "store_id": "STORE_102",
        "free_shipping_threshold": 75.0, "top_k": 6}).json()
    check("recommend BOPIS (all in stock at STORE_102)", all(r["store_stock"] > 0 for r in bop["recommendations"]),
          f"{len(bop['recommendations'])} recs, {len(bop['audit_log'])} audited drops")
    styled = requests.post(f"{base}/api/v1/recommend/cart", timeout=240, json={
        "cart_skus": ["SKU_0012"], "use_vlm_stylist": True, "top_k": 4}).json()
    src = styled["styling"]["source"]
    ok = (src.endswith("fallback") if expect_vlm == "fallback" else src.endswith("vlm")) and all(r["vlm_styling_rationale"] for r in styled["recommendations"])
    check(f"VLM stylist source ({expect_vlm})", ok, f"source={src} headline={styled['styling']['headline']!r} vlm_ms={styled['latency_ms']['vlm_ms']}")
    ex = requests.post(f"{base}/api/v1/recommend/explain-vlm", timeout=240, json={"cart_skus": ["SKU_0012"], "candidate_sku": "SKU_0100"}).json()
    check("explain-vlm endpoint", 1 <= ex["visual_harmony_score"] <= 10 and bool(ex["explanation"]), f"source={ex['source']}")
    check("/api/v1/metrics", "HitRate@10" in requests.get(f"{base}/api/v1/metrics", timeout=30).json()["headline_full_hybrid"])
    check("/api/v1/catalog", requests.get(f"{base}/api/v1/catalog?category_l3=Blazer&limit=3&store_id=STORE_101", timeout=30).json()["count"] > 0)
    check("/apidocs", requests.get(f"{base}/apidocs/", timeout=30).status_code == 200)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--skip-streamlit", action="store_true")
    ap.add_argument("--port", type=int, default=5057)
    args = ap.parse_args()

    if not args.skip_pytest:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT)
        check("pytest", r.returncode == 0)

    # 1) API with the VLM forced offline -> deterministic fallback
    base = f"http://127.0.0.1:{args.port}"
    p = start([sys.executable, "-m", "src.api.app"], {"API_PORT": str(args.port), "VLM_FORCE_OFFLINE": "1"}, LOG_DIR / "api_offline.log")
    try:
        up = wait_http(f"{base}/health", 180, p)
        check("Flask boots (VLM offline)", up)
        if up:
            exercise_api(base, "fallback")
    finally:
        stop(p)

    # 2) API against the real local VLM (if reachable)
    probe = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/") + "/models"
    try:
        live = requests.get(probe, timeout=3).status_code == 200
    except requests.RequestException:
        live = False
    if live:
        p = start([sys.executable, "-m", "src.api.app"], {"API_PORT": str(args.port), "VLM_FORCE_OFFLINE": "0"}, LOG_DIR / "api_live.log")
        try:
            up = wait_http(f"{base}/health", 180, p)
            check("Flask boots (VLM live)", up)
            if up:
                exercise_api(base, "live")
        finally:
            stop(p)
    else:
        print(f"[SKIP] live VLM not reachable at {probe}; fallback path verified only")

    # 3) Streamlit headless boot
    if not args.skip_streamlit:
        sp = args.port + 1
        p = start([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.headless", "true",
                   "--server.port", str(sp), "--browser.gatherUsageStats", "false"], {"VLM_FORCE_OFFLINE": "1"}, LOG_DIR / "streamlit.log")
        try:
            up = wait_http(f"http://127.0.0.1:{sp}/_stcore/health", 120, p)
            check("Streamlit boots", up)
            if up:
                try:
                    from streamlit.testing.v1 import AppTest
                    at = AppTest.from_file(str(ROOT / "src/ui/streamlit_app.py"), default_timeout=180).run()
                    check("Streamlit script runs without exceptions", not at.exception and len(at.tabs) >= 5,
                          f"exceptions={[e.value for e in at.exception]}")
                except Exception as exc:
                    check("Streamlit AppTest", False, repr(exc))
        finally:
            stop(p)

    fails = [r for r in RESULTS if not r[1]]
    (LOG_DIR / "verify_results.json").write_text(json.dumps([{"check": n, "pass": ok, "detail": d} for n, ok, d in RESULTS], indent=2))
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
