param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [Parameter(Mandatory=$true)][string]$Transactions,
    [Parameter(Mandatory=$true)][string]$Notes,
    [Parameter(Mandatory=$true)][string]$CollectionMetadata,
    [string]$Output = ".\outputs\stage_b\empirical_v1"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python ".\run_same_model_notes.py" --transactions $Transactions --notes $Notes --collection-metadata $CollectionMetadata --output $Output --approved-empirical-run
    if ($LASTEXITCODE -ne 0) { throw "Stage B run failed with exit code $LASTEXITCODE" }
    & $Python ".\verify_stage_b_results.py" --output $Output
    if ($LASTEXITCODE -ne 0) { throw "Stage B independent verification failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
