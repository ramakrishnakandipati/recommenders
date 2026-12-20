# PowerShell twin of run_e2e.sh (Windows without Git Bash). Flags: -Fresh, -Install
param([switch]$Fresh, [switch]$Install, [string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:USE_TF = "0"
$apiPort = if ($env:API_PORT) { $env:API_PORT } else { 5000 }; $uiPort = if ($env:UI_PORT) { $env:UI_PORT } else { 8501 }
$env:API_URL = "http://127.0.0.1:$apiPort"; $env:UI_URL = "http://127.0.0.1:$uiPort"
$procs = @()
function Step($cmd) { & $Python @cmd; if ($LASTEXITCODE -ne 0) { throw "step failed: $cmd" } }
function Wait-Http($url, $name, $secs) {
  for ($i = 0; $i -lt $secs; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 $url | Out-Null; Write-Host "$name ready after ${i}s"; return } catch { Start-Sleep 1 } }
  throw "$name did not become ready ($url)"
}
try {
  Write-Host "== 1/6 environment =="
  if ($Fresh) { Remove-Item -Recurse -Force outputs -ErrorAction SilentlyContinue }
  if ($Install) { Step @("-m", "pip", "install", "-q", "-r", "requirements.txt"); Step @("-m", "playwright", "install", "chromium") }
  Step @("-c", "from config.settings import settings; import torch; print('cuda', torch.cuda.is_available(), [p.name for p in settings.dirs.values()])")
  Write-Host "== 2/6 pipeline =="; Step @("scripts/run_pipeline.py")
  Write-Host "== 3/6 pytest ==";   Step @("-m", "pytest", "tests/test_pipeline.py")
  Write-Host "== 4/6 servers =="
  $procs += Start-Process $Python -ArgumentList "-m", "src.api.app" -PassThru -WindowStyle Hidden -RedirectStandardOutput outputs/logs/flask_server.log -RedirectStandardError outputs/logs/flask_server.err
  Wait-Http "$env:API_URL/health" "flask" 120
  $procs += Start-Process $Python -ArgumentList "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", $uiPort, "--server.headless", "true", "--browser.gatherUsageStats", "false" -PassThru -WindowStyle Hidden -RedirectStandardOutput outputs/logs/streamlit_server.log -RedirectStandardError outputs/logs/streamlit_server.err
  Wait-Http "$env:UI_URL/" "streamlit" 120
  Write-Host "== 5/6 Playwright =="; Step @("tests/verify_e2e_ui.py")
  Write-Host "== 6/6 artifact audit =="
  $env:CHECK_SCREENSHOTS = "1"; Step @("-m", "pytest", "tests/test_pipeline.py", "-k", "artifacts or screenshots")
  Write-Host "== run_e2e.ps1 PASSED =="
} finally {
  foreach ($p in $procs) { if ($p -and -not $p.HasExited) { & taskkill /PID $p.Id /T /F | Out-Null } }
  Write-Host "background servers stopped"
}
