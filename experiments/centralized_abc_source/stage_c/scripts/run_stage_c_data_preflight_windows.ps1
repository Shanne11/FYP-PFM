param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [Parameter(Mandatory=$true)][string]$Transactions,
    [Parameter(Mandatory=$true)][string]$Notes,
    [Parameter(Mandatory=$true)][string]$CollectionMetadata
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
& $Python "$Root\run_stage_c_offline_replay.py" --transactions $Transactions --notes $Notes --collection-metadata $CollectionMetadata --preflight-only
if ($LASTEXITCODE -ne 0) { throw "Stage C data preflight failed" }
