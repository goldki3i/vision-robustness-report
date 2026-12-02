# Safely stop the robustness experiment before moving the laptop.
# Order matters: kill the watcher FIRST, otherwise it auto-restarts the experiment within 60 s.
$ErrorActionPreference = "Continue"
$watchPat = 'pipeline_after_night\.py|resume_after_move\.py'
$workPat  = 'step5_robustness_night\.py|step5_robustness\.py|verify\.py|analyze_robustness\.py|step6_mixed_training\.py|analyze_mixed\.py'

function Get-Matching($pat) {
    Get-CimInstance Win32_Process |
        Where-Object { ($_.Name -in @('python.exe','pythonw.exe','cmd.exe')) -and $_.CommandLine -and ($_.CommandLine -match $pat) }
}

Write-Host "[1/3] Stopping watcher processes..."
foreach ($p in Get-Matching $watchPat) {
    Write-Host ("  kill PID {0}: {1}" -f $p.ProcessId, $p.CommandLine)
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 3

Write-Host "[2/3] Stopping experiment processes..."
foreach ($p in Get-Matching $workPat) {
    Write-Host ("  kill PID {0}: {1}" -f $p.ProcessId, $p.CommandLine)
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 3

Write-Host "[3/3] Checking..."
$left = @(Get-Matching "$watchPat|$workPat")
if ($left.Count -eq 0) {
    Write-Host ""
    Write-Host "OK: all experiment processes are stopped. You can shut down the PC now."
    Write-Host "At the new place, double-click RESUME_AFTER_MOVE.bat"
    exit 0
} else {
    Write-Host "WARNING: some processes are still running:"
    $left | ForEach-Object { Write-Host ("  PID {0}: {1}" -f $_.ProcessId, $_.CommandLine) }
    Write-Host "Run this file again. Do NOT shut down until this says OK."
    exit 1
}
