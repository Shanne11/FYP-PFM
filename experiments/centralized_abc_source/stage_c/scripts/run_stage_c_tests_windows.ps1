param([string]$Python = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Path "$Root\logs" -Force | Out-Null
Push-Location $Root
try {
    & $Python -m pytest -q --junitxml .\logs\stage_c_full_tests.xml
    if ($LASTEXITCODE -ne 0) { throw "Stage C full test suite failed" }
} finally { Pop-Location }
