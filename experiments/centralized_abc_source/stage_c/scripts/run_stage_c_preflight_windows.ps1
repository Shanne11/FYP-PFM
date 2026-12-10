param([string]$Python = ".\.venv\Scripts\python.exe")

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python ".\run_gating.py"
    & $Python ".\run_selectors.py"
    & $Python -m pytest -q ".\tests\test_notes_gating_selectors.py"
} finally {
    Pop-Location
}

