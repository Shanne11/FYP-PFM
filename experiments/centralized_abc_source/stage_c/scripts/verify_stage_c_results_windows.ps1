param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
& $Python "$Root\verify_stage_c_results.py" --output $Output
if ($LASTEXITCODE -ne 0) { throw "Stage C independent verification failed" }
