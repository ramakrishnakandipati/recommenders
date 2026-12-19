#!/usr/bin/env bash
# End-to-end: install -> pipeline -> pytest -> live API + Streamlit -> verify_app -> manifest -> cleanup.
# Works in Git Bash / Linux / macOS. Flags: FRESH=1 (wipe outputs/ first), SKIP_INSTALL=1, SKIP_PIPELINE=1
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
API_PORT="${API_PORT:-5000}"; UI_PORT="${UI_PORT:-8501}"
export API_PORT UI_PORT PYTHONUNBUFFERED=1 USE_TF=0
export API_URL="http://127.0.0.1:${API_PORT}"
PIDS=()
SNAP=outputs/.pre_verify
restore_state() {
  # live verification hot-ingests test SKUs; put the persisted indices back to the pipeline's state
  if [ -d "$SNAP" ] && [ "${KEEP_VERIFY_STATE:-0}" != "1" ]; then
    cp -f "$SNAP"/*.index "$SNAP"/sku_id_map.json outputs/indices/
    rm -f outputs/data/ingested_skus.json
    for f in outputs/data/images/sku_*.png; do
      n="${f##*sku_}"; n="${n%.png}"; [ "$n" -ge 1500 ] 2>/dev/null && rm -f "$f"
    done
    rm -rf "$SNAP"
    echo "restored pre-verification index state"
  fi
}
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    [ -n "${pid}" ] && kill "${pid}" 2>/dev/null && echo "stopped background server pid ${pid}" || true
  done
  sleep 1
  restore_state
}
trap cleanup EXIT

echo "== 1/5 dependencies =="
if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  "$PY" -m pip install -q -r requirements.txt || true
  # faiss-gpu only exists on Linux wheels; keep faiss-cpu otherwise
  if [ "$(uname -s)" = "Linux" ]; then "$PY" -m pip install -q faiss-gpu 2>/dev/null || echo "faiss-gpu unavailable -> faiss-cpu"; fi
  "$PY" -m playwright install chromium >/dev/null 2>&1 || echo "playwright browser install skipped/failed"
fi
"$PY" - <<'EOF' || echo "WARNING: dependency import check failed (continuing; later steps surface real errors)"
import torch, faiss, open_clip, sentence_transformers   # heavy ML imports first (order matters on some conda envs)
import flask, flasgger, streamlit, playwright
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(cpu fallback)")
print("faiss GPU API:", hasattr(faiss, "StandardGpuResources"))
EOF

if [ "${FRESH:-0}" = "1" ]; then echo "wiping outputs/"; rm -rf outputs; fi

echo "== 2/5 pipeline =="
if [ "${SKIP_PIPELINE:-0}" != "1" ]; then "$PY" scripts/run_pipeline.py; fi

echo "== 3/5 pytest =="
"$PY" -m pytest tests/ -q

echo "== 4/5 start Flask:${API_PORT} + Streamlit:${UI_PORT} =="
mkdir -p "$SNAP" && cp outputs/indices/*.index outputs/indices/sku_id_map.json "$SNAP"/
"$PY" src/api/app.py > outputs/logs/flask_server.log 2>&1 & PIDS+=($!)
"$PY" -m streamlit run src/ui/streamlit_app.py --server.port "${UI_PORT}" --server.headless true \
      --browser.gatherUsageStats false > outputs/logs/streamlit_server.log 2>&1 & PIDS+=($!)

echo "== 5/5 verify_app (HTTP checks, latency benchmarks, Playwright screenshots) =="
"$PY" scripts/verify_app.py --api "http://127.0.0.1:${API_PORT}" --ui "http://127.0.0.1:${UI_PORT}"

for pid in "${PIDS[@]:-}"; do kill "${pid}" 2>/dev/null && echo "stopped background server pid ${pid}" || true; done
PIDS=(); sleep 1; restore_state

echo "== manifest of outputs/ =="
"$PY" - <<'EOF'
from pathlib import Path
root = Path("outputs")
total = 0
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    files = [p for p in sorted(d.rglob("*")) if p.is_file()]
    imgs = [p for p in files if p.parent.name == "images"]
    print(f"\n{d.name}/  ({len(files)} files)")
    for p in files:
        if p in imgs:
            continue
        print(f"  {p.relative_to(d)}  {p.stat().st_size/1024:.1f} KB"); total += p.stat().st_size
    if imgs:
        print(f"  images/  {len(imgs)} product images")
print(f"\nTotal (excluding images): {total/2**20:.1f} MB")
EOF
echo "E2E OK"
