param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [Parameter(Mandatory=$true)][string]$Transactions,
    [Parameter(Mandatory=$true)][string]$Notes,
    [Parameter(Mandatory=$true)][string]$CollectionMetadata,
    [Parameter(Mandatory=$true)][string]$Output,
    [switch]$ApprovedEmpiricalRun
)
$ErrorActionPreference = "Stop"
if (-not $ApprovedEmpiricalRun) { throw "Offline replay remains blocked until approval; pass -ApprovedEmpiricalRun only after approval review." }
$Root = Split-Path -Parent $PSScriptRoot
& $Python "$Root\run_stage_c_offline_replay.py" --transactions $Transactions --notes $Notes --collection-metadata $CollectionMetadata --output $Output --approved-empirical-run
if ($LASTEXITCODE -ne 0) { throw "Stage C offline replay failed" }
& $Python "$Root\verify_stage_c_results.py" --output $Output
if ($LASTEXITCODE -ne 0) { throw "Stage C independent verification failed" }
