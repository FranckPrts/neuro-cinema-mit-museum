# Create or update the repo's Python environment in .venv (Windows equivalent of nc-setup-env.sh,
# VS Code task "Environment Setup/Update").
# Safe to run again at any time: it reuses .venv and only installs what changed.
#
#   .\scripts\nc-setup-env.ps1            # create / update
#   .\scripts\nc-setup-env.ps1 --fresh    # delete .venv and rebuild it from scratch
#
# If PowerShell refuses to run scripts: Set-ExecutionPolicy -Scope Process Bypass
#
# Installs the package in editable mode with the muse + dev extras (nc-engine, nc-monitor,
# nc-osc-*, muselsl, pytest) and the camera bench requirements (mediapipe, opencv).
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$venv = Join-Path $root '.venv'
$venvScripts = Join-Path $venv 'Scripts'
Set-Location $root

# Native commands do not stop the script on failure by themselves: check their exit code.
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE" }
}

# Never pick up the venv's own python when looking for a base interpreter.
$env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_.TrimEnd('\') -ne $venvScripts) }) -join ';'
Remove-Item Env:VIRTUAL_ENV, Env:PYTHONHOME -ErrorAction SilentlyContinue

function Test-PythonVersion {  # python >= 3.11
    param([string]$Exe, [string[]]$Prefix = @())
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Prefix -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

if ($args.Count -ge 1 -and $args[0] -eq '--fresh' -and (Test-Path $venv)) {
    Write-Host "==> Removing $venv"
    Remove-Item -Recurse -Force $venv
}

$py = Join-Path $venvScripts 'python.exe'

# An existing .venv is kept unless its interpreter is gone (e.g. Python upgraded) or too old.
if ((Test-Path $venv) -and -not (Test-PythonVersion $py)) {
    Write-Host "==> $venv is broken or older than Python 3.11: rebuilding it"
    Remove-Item -Recurse -Force $venv
}

if (-not (Test-Path $venv)) {
    $base = $null
    # 3.12 first, as on macOS (vqf ships wheels for it; others may build C++ from source).
    # The py launcher comes with the python.org installer; plain python last.
    $candidates = @(
        @{ Exe = 'py'; Prefix = @('-3.12') },
        @{ Exe = 'py'; Prefix = @('-3.13') },
        @{ Exe = 'py'; Prefix = @('-3.11') },
        @{ Exe = 'python'; Prefix = @() }
    )
    foreach ($c in $candidates) {
        if ((Get-Command $c.Exe -ErrorAction SilentlyContinue) -and (Test-PythonVersion $c.Exe $c.Prefix)) {
            $base = $c
            break
        }
    }
    if (-not $base) {
        Write-Error "ERROR: no Python 3.11+ found. Install one (https://www.python.org/downloads/windows/, 3.12 preferred) and run this again." -ErrorAction Continue
        exit 1
    }
    $baseVersion = & $base.Exe @($base.Prefix) --version
    Write-Host "==> Creating $venv with $($base.Exe) $($base.Prefix -join ' ') ($baseVersion)"
    Invoke-Checked $base.Exe (@($base.Prefix) + @('-m', 'venv', $venv))
}

Write-Host "==> Using $(& $py --version) at $py"
Invoke-Checked $py @('-m', 'pip', 'install', '--upgrade', '--quiet', 'pip')
Write-Host "==> Installing neurocinema[muse,dev] (editable) + camera bench requirements"
Invoke-Checked $py @('-m', 'pip', 'install', '-e', '.[muse,dev]', '-r', 'bench\camera\requirements.txt')

Write-Host "==> Checking imports"
$check = @'
import importlib, sys
missing = []
for mod in ("neurocinema", "numpy", "pythonosc", "vqf", "muselsl", "pylsl", "pytest", "cv2", "mediapipe"):
    try:
        importlib.import_module(mod)
    except Exception as e:  # muselsl imports pylsl, which raises RuntimeError when liblsl is missing
        missing.append(f"  {mod}: {e}")
if missing:
    print("Some modules failed to import:\n" + "\n".join(missing))
    print("If pylsl cannot find liblsl (Windows): download lsl.dll from https://github.com/sccn/liblsl/releases and set PYLSL_LIB to its path")
    sys.exit(1)
print("All modules import.")
'@
# Fed on stdin, like the bash heredoc (avoids Windows PowerShell's argument quoting).
$check | & $py -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Environment ready: $venv"
Write-Host "Every VS Code task runs inside it. In a terminal: .venv\Scripts\Activate.ps1"
