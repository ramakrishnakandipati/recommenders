# Native PowerShell entry point: delegates to run_e2e.sh through Git Bash (same steps, same flags via env vars).
$bash = (Get-Command bash -ErrorAction SilentlyContinue).Source
if (-not $bash) { $bash = "C:\Program Files\Git\bin\bash.exe" }
& $bash (Join-Path $PSScriptRoot "run_e2e.sh")
exit $LASTEXITCODE
