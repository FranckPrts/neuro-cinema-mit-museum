# Windows equivalent of nc-cleanup.sh.
# Stop everything this repo starts (engine, camera bench, viewer, monitor,
# OSC recorder/player, muselsl) so the OSC ports are free again, then show who still holds them.
# Leaves TouchDesigner and anything else alone. Used by the VS Code "Try: ..." tasks.
#
# Windows has no SIGTERM for console programs: the polite stop (taskkill without /F) usually
# only works for windowed ones (muselsl view), so console ones are force-stopped after the wait.
# The OSC recorder writes each message as it arrives, so its file is kept.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$patterns = @(
    'nc-engine',
    'python -m neurocinema',
    'nc-monitor',
    'nc-osc-record',
    'nc-osc-play',
    'viewer/nc_viewer.py',
    'bench/camera/camera_bench.py',
    'muselsl stream',
    'muselsl view'
)

function Get-Matching {  # processes whose command line contains $Pattern (either slash direction)
    param([string]$Pattern)
    Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -and
        ($_.CommandLine.Replace('\', '/')).Contains($Pattern)
    }
}

$found = $false
foreach ($p in $patterns) {
    $procs = @(Get-Matching $p)
    if ($procs.Count -gt 0) {
        Write-Host "stopping: $p"
        foreach ($proc in $procs) { cmd /c "taskkill /PID $($proc.ProcessId) >nul 2>&1" }
        $found = $true
    }
}

if ($found) {
    foreach ($i in 1..6) {  # up to 3 s for a clean exit (muselsl releases the headset)
        $alive = $false
        foreach ($p in $patterns) { if (@(Get-Matching $p).Count -gt 0) { $alive = $true } }
        if (-not $alive) { break }
        Start-Sleep -Milliseconds 500
    }
    foreach ($p in $patterns) {
        $procs = @(Get-Matching $p)
        if ($procs.Count -gt 0) {
            Write-Host "force-stopping: $p"
            foreach ($proc in $procs) { Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue }
        }
    }
    Remove-Item -Force 'run\muselsl.pid' -ErrorAction SilentlyContinue
} else {
    Write-Host 'nothing of ours was running'
}

# 7000 TouchDesigner, 7001 engine commands, 7002 monitor, 7003 viewer, 7004 camera -> engine, 7005 OSC recorder,
# 8080 viewer page, 8081 status page.
$busy = @()
$busy += @(Get-NetUDPEndpoint -LocalPort (7000..7005) -ErrorAction SilentlyContinue |
    ForEach-Object { [pscustomobject]@{ Pid = $_.OwningProcess; Addr = "UDP $($_.LocalAddress):$($_.LocalPort)" } })
$busy += @(Get-NetTCPConnection -State Listen -LocalPort 8080, 8081 -ErrorAction SilentlyContinue |
    ForEach-Object { [pscustomobject]@{ Pid = $_.OwningProcess; Addr = "TCP $($_.LocalAddress):$($_.LocalPort)" } })
if ($busy.Count -gt 0) {
    Write-Host 'ports still in use (e.g. TouchDesigner on 7000):'
    foreach ($b in $busy) {
        $name = (Get-Process -Id $b.Pid -ErrorAction SilentlyContinue).ProcessName
        Write-Host ('  {0,-16} pid {1,-7} {2}' -f $name, $b.Pid, $b.Addr)
    }
} else {
    Write-Host 'ports 7000-7005, 8080, 8081 are free'
}
