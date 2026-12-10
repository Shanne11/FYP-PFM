param([string]$Python = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    & $Python .\run_stage_c_offline_replay.py --preflight-only
    if ($LASTEXITCODE -ne 0) { throw "Stage C blocked/preflight check failed" }
    & $Python .\verify_stage_c_results.py
    if ($LASTEXITCODE -ne 0) { throw "Stage C blocked-readiness verification failed" }
    & $Python -m pytest -q .\tests\test_stage_c_pipeline.py
    if ($LASTEXITCODE -ne 0) { throw "Stage C smoke tests failed" }
} finally { Pop-Location }
