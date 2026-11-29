<#
.SYNOPSIS
  Registers (or re-registers) the Windows Task Scheduler task that keeps
  Portfolio Strategy OS's bot/schedule/telegram-listen alive across reboots
  and self-heals them if one crashes.

.DESCRIPTION
  Mirrors this machine's existing PolyWatchdog_NR_auto pattern exactly:
    - LogonTrigger (current user)   -> fires once right after you log in
    - TimeTrigger, repeat every 5m  -> fires forever after, for up to 10 years
    - Action: this project's own .venv\Scripts\pythonw.exe (no console
      window) running "-u -m app.main watchdog" - ONE detect-and-heal pass
      per firing (see services/watchdog.py), not a long-running loop, so
      there's no separate "who watches the watchdog" process to babysit.
    - Runs as the current user, RunLevel Limited (default) -> no UAC, no
      admin rights needed to register OR to run it.
    - MultipleInstancesPolicy IgnoreNew -> if a firing overlaps a still-
      running previous pass, skip rather than pile up.

  Safe to re-run: unregisters any existing task of the same name first.

.EXAMPLE
  powershell -File scripts\register_watchdog_task.ps1
#>

$ErrorActionPreference = "Stop"

$TaskName = "PortfolioStrategyOS_Watchdog"
$ProjectRoot = Split-Path $PSScriptRoot -Parent
$PythonW = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"

if (-not (Test-Path $PythonW)) {
    throw "pythonw.exe not found at $PythonW - is the .venv set up?"
}

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Write-Output "Existing task '$TaskName' found - unregistering before re-creating."
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

$action = New-ScheduledTaskAction -Execute $PythonW `
    -Argument "-u -m app.main watchdog" -WorkingDirectory $ProjectRoot

$logonTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

$repeatTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes 5) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName `
    -Action $action -Trigger @($logonTrigger, $repeatTrigger) `
    -Settings $settings -Principal $principal `
    -Description "Self-healing non-elevated supervisor for Portfolio Strategy OS (bot/schedule/telegram-listen) - survives reboot, no UAC. See services/watchdog.py." `
    | Out-Null

Write-Output "Registered '$TaskName':"
Write-Output "  action:  $PythonW -u -m app.main watchdog"
Write-Output "  cwd:     $ProjectRoot"
Write-Output "  trigger: at logon, then every 5 minutes indefinitely"
Write-Output ""
Write-Output "Run it once by hand now with:"
Write-Output "  Start-ScheduledTask -TaskName '$TaskName'"
Write-Output "Check status with:"
Write-Output "  Get-ScheduledTask -TaskName '$TaskName' | Get-ScheduledTaskInfo"
