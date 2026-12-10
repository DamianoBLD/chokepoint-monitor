<#
Registers the two scheduled tasks that run the monitor on this PC:
  "Chokepoints daily"    every day: download, validate, score, health checks, report
                         (retrains by itself when the health checks ask for it)
  "Chokepoints retrain"  every four weeks: train both models, promote, score, report
They run as you, when you are logged in, and catch up at the next log-on if the PC was off.

  powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1 -DailyAt 08:15
  powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1 -Remove
#>
param(
    [string]$DailyAt = "07:40",
    [string]$RetrainAt = "06:40",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$names = @("Chokepoints daily", "Chokepoints retrain")
if ($Remove) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    Write-Host "Removed:" ($names -join ", ")
    exit 0
}
$runner = Join-Path $PSScriptRoot "run_stage.ps1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) -MultipleInstances IgnoreNew

function New-StageAction([string]$Stage) {
    New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $repo `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$runner`" -Stage $Stage"
}

Register-ScheduledTask -TaskName $names[0] -Force -Settings $settings `
    -Action (New-StageAction "daily") -Trigger (New-ScheduledTaskTrigger -Daily -At $DailyAt) `
    -Description "Chokepoint monitor: download, validate, score, health checks, report" | Out-Null
Register-ScheduledTask -TaskName $names[1] -Force -Settings $settings `
    -Action (New-StageAction "monthly") `
    -Trigger (New-ScheduledTaskTrigger -Weekly -WeeksInterval 4 -DaysOfWeek Sunday -At $RetrainAt) `
    -Description "Chokepoint monitor: retrain both models, promote, score, report" | Out-Null
Write-Host "Registered:" ($names -join ", ") "- logs in" (Join-Path $repo "data\logs")
