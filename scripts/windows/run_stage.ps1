<#
Runs one stage of the monitor and appends its log to data\logs\<date>_<stage>.log.
Used by the scheduled tasks (register_tasks.ps1); can also be run by hand:
  powershell -ExecutionPolicy Bypass -File scripts\windows\run_stage.ps1 -Stage daily
Python: $env:CHOKEPOINTS_PYTHON if set, else the venv one folder above the repo, else python.
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("daily", "monthly", "ingest", "validate", "train", "promote", "score", "health", "report")]
    [string]$Stage
)
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Split-Path -Parent $repo) "Scripts\python.exe"
if ($env:CHOKEPOINTS_PYTHON) { $python = $env:CHOKEPOINTS_PYTHON }
if (-not (Test-Path $python)) { $python = "python" }
$log = Join-Path $repo ("data\logs\{0}_{1}.log" -f (Get-Date -Format "yyyy-MM-dd"), $Stage)
Set-Location $repo
& $python -m chokepoints --log-file $log $Stage
exit $LASTEXITCODE
