#!/usr/bin/env bash
# End-to-end: env check -> pipeline (data, GPU models, eval) -> pytest -> Flask + Streamlit -> Playwright -> artifact audit -> cleanup.
# Works in Git Bash / Linux / macOS.  Flags: FRESH=1 (wipe outputs/ first), SKIP_INSTALL=1 (default: no pip), SKIP_PIPELINE=1,
#                                           INSTALL=1 (pip install -r requirements.txt + playwright chromium), USE_VLM=0 (force fallback)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
API_PORT="${API_PORT:-5000}"; UI_PORT="${UI_PORT:-8501}"
export API_PORT UI_PORT PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 USE_TF=0
export API_URL="http://127.0.0.1:${API_PORT}" UI_URL="http://127.0.0.1:${UI_PORT}"
PIDS=(); PORTS=()

port_free() { "$PY" - "$1" <<'PYEOF'
import socket, sys
s = socket.socket(); s.settimeout(0.5)
sys.exit(1 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 0)
PYEOF
}
kill_tree() {  # only ever called for processes/ports this script started
  local pid="$1"
  kill "$pid" 2>/dev/null || true
  if command -v taskkill >/dev/null 2>&1; then taskkill //PID "$pid" //T //F >/dev/null 2>&1 || true; fi
}
kill_port() {  # Windows: native python children are not always reachable through MSYS pids -> find the listener on OUR port
  if command -v netstat >/dev/null 2>&1 && command -v taskkill >/dev/null 2>&1; then
    for p in $(netstat -ano 2>/dev/null | grep -E "[:.]$1 .*LISTENING" | awk '{print $NF}' | sort -u); do
      taskkill //PID "$p" //T //F >/dev/null 2>&1 && echo "stopped listener pid $p on port $1" || true
    done
  fi
}
cleanup() {
  for pid in "${PIDS[@]:-}"; do [ -n "${pid}" ] && kill_tree "$pid"; done
  for port in "${PORTS[@]:-}"; do [ -n "${port}" ] && kill_port "$port"; done
  echo "background servers stopped"
}
trap cleanup EXIT

wait_http() {  # url, label, timeout_s
  local i=0
  until curl -fs -m 3 "$1" >/dev/null 2>&1; do
    i=$((i+1)); [ "$i" -gt "$3" ] && { echo "ERROR: $2 did not become ready ($1)"; tail -20 "outputs/logs/${2}_server.log" 2>/dev/null || true; exit 1; }
    sleep 1
  done
  echo "$2 ready after ${i}s"
}

echo "== 1/6 outputs hierarchy + Python/CUDA environment =="
[ "${FRESH:-0}" = "1" ] && { echo "wiping outputs/"; rm -rf outputs; }
if [ "${INSTALL:-0}" = "1" ]; then
  "$PY" -m pip install -q -r requirements.txt || true
  "$PY" -m playwright install chromium >/dev/null 2>&1 || echo "playwright browser install skipped/failed"
fi
"$PY" - <<'PYEOF'
import sys
from config.settings import settings          # creates every outputs/ subdirectory
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU fallback)")
missing = [k for k, p in settings.dirs.items() if not p.is_dir()]
assert not missing, missing
print("outputs/ dirs:", ", ".join(sorted(p.name for p in settings.dirs.values())))
PYEOF
for p in "$API_PORT" "$UI_PORT"; do port_free "$p" || { echo "ERROR: port $p already in use - stop that process or set API_PORT/UI_PORT"; exit 1; }; done

echo "== 2/6 pipeline: data -> GPU graph/CLIP+FAISS/XGBoost -> evaluation + latency =="
if [ "${SKIP_PIPELINE:-0}" != "1" ]; then "$PY" scripts/run_pipeline.py; fi

echo "== 3/6 pytest =="
"$PY" -m pytest tests/test_pipeline.py

echo "== 4/6 start Flask:${API_PORT} + Streamlit:${UI_PORT} =="
mkdir -p outputs/logs
PORTS+=("$API_PORT" "$UI_PORT")
"$PY" -m src.api.app > outputs/logs/flask_server.log 2>&1 & PIDS+=($!)
wait_http "${API_URL}/health" flask 120
"$PY" -m streamlit run src/ui/streamlit_app.py --server.port "${UI_PORT}" --server.headless true \
      --browser.gatherUsageStats false > outputs/logs/streamlit_server.log 2>&1 & PIDS+=($!)
wait_http "${UI_URL}/" streamlit 120

echo "== 5/6 Playwright visual verification =="
"$PY" tests/verify_e2e_ui.py

echo "== 6/6 artifact audit (every expected file non-empty & valid) =="
CHECK_SCREENSHOTS=1 "$PY" -m pytest tests/test_pipeline.py -k "artifacts or screenshots"
"$PY" - <<'PYEOF'
import sys
from src.utils.artifacts import verify, EXPECTED
problems = verify()
n = sum(len(v) for v in EXPECTED.values())
if problems:
    print("ARTIFACT PROBLEMS:\n - " + "\n - ".join(problems)); sys.exit(1)
print("all %d expected artifacts + 1500 product images present, non-empty and valid" % n)
PYEOF
echo "== run_e2e.sh PASSED =="
