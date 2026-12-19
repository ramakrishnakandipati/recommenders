#!/usr/bin/env bash
# End-to-end lifecycle: install -> verify CUDA/FAISS -> data -> train -> pytest -> servers -> Playwright -> cleanup.
# Works on Linux/WSL and Git Bash (Windows). Override: PYTHON=/path/to/python3.11+  TORCH_INDEX=https://download.pytorch.org/whl/cu124
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"
OUT="$ROOT/outputs"
mkdir -p "$OUT"/{data/images,models,plots,reports,screenshots,logs}
API_PORT="${API_PORT:-5000}"; UI_PORT="${UI_PORT:-8501}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
export API_PORT UI_PORT PYTHONWARNINGS=ignore PYTHONIOENCODING=utf-8
API_PID=""; UI_PID=""
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# ---- helpers ---------------------------------------------------------------
port_pid() {  # PID listening on $1 (empty if none)
  if command -v netstat >/dev/null 2>&1 && [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]]; then
    netstat -ano | grep -E ":$1 .*LISTENING" | awk '{print $5}' | head -n 1
  elif command -v lsof >/dev/null 2>&1; then lsof -ti tcp:"$1" -sTCP:LISTEN | head -n 1
  else ss -ltnp 2>/dev/null | grep ":$1 " | sed -E 's/.*pid=([0-9]+).*/\1/' | head -n 1; fi
}
kill_tree() {
  local pid="$1"; [[ -z "$pid" ]] && return 0
  if command -v taskkill >/dev/null 2>&1; then taskkill //F //T //PID "$pid" >/dev/null 2>&1 || true; else kill "$pid" 2>/dev/null || true; fi
}
cleanup() {
  step "Shutting down background servers"
  # only processes this script started (ports were verified free before launch)
  for p in "$API_PORT" "$UI_PORT"; do kill_tree "$(port_pid "$p")"; done
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  [[ -n "$UI_PID" ]] && kill "$UI_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---- 1. environment ----------------------------------------------------------
step "1/6 Python environment + dependencies"
pick_python() {
  for c in "${PYTHON:-}" python3.12 python3.11 python3 python; do
    [[ -n "$c" ]] && command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info>=(3,11) else 1)' 2>/dev/null && { echo "$c"; return; }
  done
  if command -v py >/dev/null 2>&1; then for v in 3.12 3.11; do py -"$v" -c 'import sys' 2>/dev/null && { echo "py -$v"; return; }; done; fi
  echo "ERROR: need Python >= 3.11" >&2; exit 1
}
if [[ ! -d .venv ]]; then $(pick_python) -m venv .venv; fi
if [[ -x .venv/Scripts/python.exe || -x .venv/Scripts/python ]]; then PY=".venv/Scripts/python"; else PY=".venv/bin/python"; fi
$PY -m pip install -q --upgrade pip
$PY -m pip install -q -r requirements.txt
HAS_NVIDIA=0; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && HAS_NVIDIA=1
if ! $PY -c 'import torch,sys; sys.exit(0 if (torch.cuda.is_available() or not '"$HAS_NVIDIA"') else 1)' 2>/dev/null; then
  echo "Installing CUDA build of PyTorch from $TORCH_INDEX"
  $PY -m pip install -q torch --index-url "$TORCH_INDEX" --force-reinstall --no-deps
  $PY -m pip install -q -r requirements.txt
fi
if [[ "$HAS_NVIDIA" == 1 && "$(uname -s)" == "Linux" ]] && ! $PY -c 'import faiss,sys; sys.exit(0 if hasattr(faiss,"StandardGpuResources") else 1)' 2>/dev/null; then
  echo "Trying faiss-gpu-cu12 (falls back to faiss-cpu)"; $PY -m pip uninstall -q -y faiss-cpu || true
  $PY -m pip install -q faiss-gpu-cu12 || $PY -m pip install -q faiss-cpu
fi
$PY -m playwright install chromium >/dev/null

step "Verifying PyTorch CUDA + FAISS-GPU"
$PY - <<'PYEOF' | tee "$OUT/logs/env_check.log"
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0); print("device:", p.name, f"| VRAM {p.total_memory/2**30:.1f} GiB | bf16:", torch.cuda.is_bf16_supported())
try:
    import faiss
    gpu = hasattr(faiss, "StandardGpuResources")
    print("faiss", faiss.__version__, "| GPU support:", gpu, "->", "faiss-gpu backend" if gpu and torch.cuda.is_available() else "faiss-cpu backend (automatic fallback)")
except Exception as e:
    print("faiss unavailable (", e, ") -> torch exact-IP backend")
from src.utils.llm_client import LLMClient
print("LLM:", LLMClient().status())
PYEOF

# ---- 2. data -----------------------------------------------------------------
step "2/6 Generating synthetic marketplace + listing images -> outputs/data/"
$PY -m src.data.generate_marketplace_data --force 2>&1 | tee "$OUT/logs/generate.log" | tail -n 3

# ---- 3. training --------------------------------------------------------------
step "3/6 Training two-tower + FAISS index + PLE ranker; building reports -> outputs/models, outputs/plots"
$PY -m src.models.train 2>&1 | grep -v -i "faiss.loader\|swigfaiss" | tee "$OUT/logs/train.log" | tail -n 8

# ---- 4. tests -----------------------------------------------------------------
step "4/6 pytest tests/test_pipeline.py"
$PY -m pytest tests/test_pipeline.py -q 2>&1 | tee "$OUT/logs/pytest.log" | tail -n 8

# ---- 5. servers + UI verification ----------------------------------------------
step "5/6 Launching Flask API (:$API_PORT) and Streamlit UI (:$UI_PORT)"
for p in "$API_PORT" "$UI_PORT"; do
  if [[ -n "$(port_pid "$p")" ]]; then echo "ERROR: port $p already in use; free it or set API_PORT/UI_PORT" >&2; exit 1; fi
done
$PY -m src.api.app > "$OUT/logs/api_stdout.log" 2>&1 & API_PID=$!
API_URL="http://127.0.0.1:$API_PORT" $PY -m streamlit run src/ui/streamlit_app.py --server.port "$UI_PORT" --server.headless true --browser.gatherUsageStats false > "$OUT/logs/streamlit_stdout.log" 2>&1 & UI_PID=$!
wait_http() {  # url, seconds
  $PY - "$1" "$2" <<'PYEOF'
import sys, time, urllib.request
url, deadline = sys.argv[1], time.time() + float(sys.argv[2])
while time.time() < deadline:
    try:
        urllib.request.urlopen(url, timeout=3); sys.exit(0)
    except Exception:
        time.sleep(1)
print("timeout waiting for", url); sys.exit(1)
PYEOF
}
wait_http "http://127.0.0.1:$API_PORT/health" 120
wait_http "http://127.0.0.1:$UI_PORT/_stcore/health" 120
echo "API + UI healthy"

step "Playwright: verifying all Streamlit tabs (6 tabs, 10 views)"
UI_URL="http://127.0.0.1:$UI_PORT" API_URL="http://127.0.0.1:$API_PORT" $PY tests/verify_ui_playwright.py 2>&1 | tee "$OUT/logs/playwright.log"

# ---- 6. summary --------------------------------------------------------------
step "6/6 Artifact summary"
$PY - <<'PYEOF'
import json
from pathlib import Path
out = Path("outputs")
m = json.loads((out / "models/metrics.json").read_text())
print(f"device: {m['device']}  | retrieval backend: {m['retrieval']['latency']['backend']}  p95: {m['retrieval']['latency']['p95_ms']:.2f} ms")
print("AUC  pCTR {:.3f} | pCVR {:.3f} | pCancel {:.3f} | pRepeat {:.3f} | GMV R2(log) {:.3f}".format(m["ctr"]["auc_observed"], m["cvr"]["auc"], m["cancel"]["auc"], m["repeat"]["auc"], m["gmv"]["r2_log"]))
print("Policy comparison (500 sessions):")
for k, v in m.get("policy_comparison", {}).items():
    print(f"  {k:15s} GMV ${v['gmv']:>9,.0f}  margin ${v['net_margin']:>8,.0f}  cancel {v['cancel_rate']:.3f}  fill {v['fill_rate']:.3f}  gini {v['exposure_gini']:.3f}")
print("Pipeline latency p50/p95 ms:", {k: round(v, 1) for k, v in m.get("latency_pipeline", {}).get("total", {}).items() if k in ("p50", "p95")})
print()
for sub in ("data", "models", "plots", "reports", "screenshots", "logs"):
    files = [p for p in (out / sub).rglob("*") if p.is_file() and "images" not in p.parts]
    print(f"outputs/{sub}/: {len(files)} files" + (f" (+{len(list((out/'data/images').glob('*.png')))} listing images)" if sub == "data" else ""))
    for p in sorted(files)[:12]: print("   ", p.relative_to(out))
PYEOF
echo; echo "E2E complete."
