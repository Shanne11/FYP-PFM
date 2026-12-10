param([string]$Python = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
& $Python -m pip install -r "$Root\requirements.txt"
if ($LASTEXITCODE -ne 0) { throw "Stage C dependency setup failed with exit code $LASTEXITCODE" }
