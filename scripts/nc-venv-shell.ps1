# Windows equivalent of nc-venv-shell.sh: activates the repo's .venv, then runs the task's
# command. Called the same way: nc-venv-shell.ps1 -c "<command>"
# (e.g. powershell -NoProfile -ExecutionPolicy Bypass -File scripts\nc-venv-shell.ps1 -c "pytest").
# The command runs in PowerShell, so it must be PowerShell syntax (no bash "&&" on Windows PowerShell 5.1).
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

if (-not (Test-Path (Join-Path $root '.venv\Scripts\python.exe'))) {
    [Console]::Error.WriteLine("No Python environment in $root\.venv.")
    [Console]::Error.WriteLine("Run the VS Code task `"Environment Setup/Update`" first (or: .\scripts\nc-setup-env.ps1).")
    exit 1
}

. (Join-Path $root '.venv\Scripts\Activate.ps1')

if ($args.Count -ge 1 -and ($args[0] -eq '-c' -or $args[0] -eq '-Command')) {
    $command = ($args | Select-Object -Skip 1) -join ' '
} else {
    $command = $args -join ' '
}
if (-not $command) {
    [Console]::Error.WriteLine('Usage: nc-venv-shell.ps1 -c "<command>"')
    exit 2
}

$global:LASTEXITCODE = 0
Invoke-Expression $command
exit $LASTEXITCODE
