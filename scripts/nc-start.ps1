# Windows equivalent of nc-start.sh.
# Start the museum setup without VS Code: same as the VS Code task "headset + viewer + monitor".
# Runs nc-cleanup.ps1 first, then opens one PowerShell window per part (engine, monitor, viewer),
# as VS Code opens one panel per task. Each window runs its part inside the repo's .venv
# (scripts\nc-venv-shell.ps1) and stays open after it ends, so errors can be read.
# Used by "Start Neurocinema.bat"; stop with "Stop Neurocinema.bat".
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root

if (-not (Test-Path (Join-Path $root '.venv\Scripts\python.exe'))) {
    [Console]::Error.WriteLine("No Python environment in $root\.venv.")
    [Console]::Error.WriteLine("Set it up once with: .\scripts\nc-setup-env.ps1")
    exit 1
}

& (Join-Path $PSScriptRoot 'nc-cleanup.ps1')
Write-Host ''

$venvShell = Join-Path $PSScriptRoot 'nc-venv-shell.ps1'
function Start-Part {
    param([string]$Name, [string]$Command)
    Write-Host "starting: $Name"
    $inner = "`$Host.UI.RawUI.WindowTitle = 'Neurocinema: $Name'; & '$venvShell' -c '$Command'"
    Start-Process powershell.exe -WorkingDirectory $root -ArgumentList @(
        '-NoExit', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', $inner
    )
}

Start-Part 'engine'  'nc-engine'
Start-Part 'monitor' 'nc-monitor --port 7002'
Start-Part 'viewer'  'python viewer/nc_viewer.py --osc-port 7003'

Write-Host ''
Write-Host 'Neurocinema is starting in three windows (engine, monitor, viewer).'
Write-Host 'Status page: http://127.0.0.1:8081   Viewer: http://127.0.0.1:8080'
Write-Host 'To stop: double-click "Stop Neurocinema.bat".'
