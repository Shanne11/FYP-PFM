param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Transactions = ".\data\stage_b_transactions.csv",
    [string]$Notes = ".\data\genuine_notes.csv",
    [string]$CollectionMetadata = ".\data\stage_b_collection_metadata.json"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & $Python ".\run_same_model_notes.py" --transactions $Transactions --notes $Notes --collection-metadata $CollectionMetadata --preflight-only
    if ($LASTEXITCODE -ne 0) { throw "Stage B preflight failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
