#!/usr/bin/env bash
# One-command lifecycle: install -> data -> train -> unit tests -> servers -> Playwright E2E -> clean shutdown.
# Env knobs: PYTHON (default python), SKIP_INSTALL=1, REQUIRE_CUDA=1, FLASK_PORT, STREAMLIT_PORT
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
FLASK_PORT="${FLASK_PORT:-5000}"
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"
export PYTHONWARNINGS="ignore"
export PYTHONIOENCODING="utf-8"
export FLASK_PORT STREAMLIT_PORT
export API_URL="http://localhost:${FLASK_PORT}"
mkdir -p outputs/logs outputs/models outputs/charts outputs/screenshots data
PIDS=()

banner() { printf '\n\033[1;36m==== %s ====\033[0m\n' "$*"; }

stop_pid() {
  local pid="$1"
  kill "$pid" 2>/dev/null || true
  if [ -r "/proc/$pid/winpid" ]; then taskkill //F //T //PID "$(cat /proc/$pid/winpid)" >/dev/null 2>&1 || true; fi
}
cleanup() {
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && stop_pid "$pid"; done
  PIDS=()
}
trap cleanup EXIT INT TERM

wait_http() {  # url, label, timeout_s
  "$PY" - "$1" "$2" "$3" <<'EOF'
import sys, time, requests
url, label, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.time()
while time.time() - t0 < timeout:
    try:
        if requests.get(url, timeout=3).status_code == 200:
            print(f"{label} is up ({time.time()-t0:.1f}s)"); sys.exit(0)
    except Exception:
        pass
    time.sleep(1)
print(f"{label} did not come up within {timeout}s"); sys.exit(1)
EOF
}

port_free() {
  "$PY" - "$1" <<'EOF'
import socket, sys
s = socket.socket(); s.settimeout(1)
sys.exit(1 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 0)
EOF
}

banner "1/6 Install dependencies + verify CUDA"
if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  "$PY" -m pip install -q -r requirements.txt
  "$PY" -m playwright install chromium >/dev/null
fi
"$PY" - <<'EOF'
import torch, xgboost, sys
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | xgboost {xgboost.__version__}")
if torch.cuda.is_available():
    print("CUDA available:", torch.cuda.get_device_name(0), "| CUDA", torch.version.cuda)
else:
    print("WARNING: CUDA not available -> every stage runs on the CPU fallback")
    import os
    if os.environ.get("REQUIRE_CUDA") == "1":
        sys.exit("REQUIRE_CUDA=1 but CUDA is unavailable")
EOF

banner "2/6 Generate synthetic B2B marketplace data"
"$PY" -m src.data.synthetic_generator

banner "3/6 Train Stage 1 (XGB-GPU), Stage 2 (DCNv2), Stage 3a (Causal Forest), Stage 3b (GPU bandit), OPE + charts"
"$PY" -m src.models.train_all

banner "4/6 Pytest: pipeline (tensor shapes, margin guardrails, OPE math, Flask endpoints)"
"$PY" -m pytest tests/test_pipeline.py -q -p no:cacheprovider

banner "5/6 Launch Flask API (:${FLASK_PORT}) and Streamlit UI (:${STREAMLIT_PORT})"
port_free "$FLASK_PORT" || { echo "port $FLASK_PORT busy"; exit 1; }
port_free "$STREAMLIT_PORT" || { echo "port $STREAMLIT_PORT busy"; exit 1; }
"$PY" -m src.api.app > outputs/logs/flask.log 2>&1 &
PIDS+=("$!")
wait_http "http://localhost:${FLASK_PORT}/health" "Flask API" 120
"$PY" -m streamlit run src/ui/streamlit_app.py --server.port "$STREAMLIT_PORT" --server.headless true \
  --browser.gatherUsageStats false --server.fileWatcherType none > outputs/logs/streamlit.log 2>&1 &
PIDS+=("$!")
wait_http "http://localhost:${STREAMLIT_PORT}/healthz" "Streamlit UI" 120
curl -s -o /dev/null -w "Swagger UI /apidocs/ -> HTTP %{http_code}\n" "http://localhost:${FLASK_PORT}/apidocs/" || true

banner "6/6 Playwright E2E: click through all 6 tabs and 5 flows, live recommendation + feedback loop, screenshots"
"$PY" -m pytest tests/test_e2e_playwright.py -q -p no:cacheprovider
echo "Screenshots:"; ls outputs/screenshots

banner "Shutting down background servers"
cleanup
echo
echo "E2E COMPLETE. Artifacts: outputs/models, outputs/metrics.json, outputs/charts, outputs/screenshots"
