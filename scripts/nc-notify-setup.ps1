# Windows equivalent of nc-notify-setup.sh.
# Turn on staff alerts (ntfy) on this machine: adds a [notify] section to config\local.toml.
# Leaves an existing [notify] section alone (edit it by hand). Restart the engine afterwards.
#
#   .\scripts\nc-notify-setup.ps1                                  # new random test topic on ntfy.sh
#   .\scripts\nc-notify-setup.ps1 --topic nc-test-XXXX             # the same topic as another machine
#   .\scripts\nc-notify-setup.ps1 --title "NeuroCinema PC"         # tell machines apart on a shared topic
#   .\scripts\nc-notify-setup.ps1 --server http://localhost:2586   # a self-hosted ntfy
#
# If PowerShell refuses to run scripts: Set-ExecutionPolicy -Scope Process Bypass
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$server = 'https://ntfy.sh'
$topic = ''
$title = 'NeuroCinema'
for ($i = 0; $i -lt $args.Count; $i += 2) {
    if ($i + 1 -ge $args.Count) { [Console]::Error.WriteLine("missing value after $($args[$i])"); exit 2 }
    switch ($args[$i]) {
        '--server' { $server = $args[$i + 1] }
        '--topic' { $topic = $args[$i + 1] }
        '--title' { $title = $args[$i + 1] }
        default { [Console]::Error.WriteLine("unknown argument: $($args[$i]) (expected --server, --topic, --title)"); exit 2 }
    }
}

$localToml = 'config\local.toml'
$existing = if (Test-Path $localToml) { [IO.File]::ReadAllText((Resolve-Path $localToml).Path) } else { '' }
if ($existing -match '(?m)^\s*\[notify\]') {
    Write-Host "$localToml already has a [notify] section; nothing changed:"
    $inside = $false
    foreach ($line in ($existing -split "`r?`n")) {
        if ($line -match '^\s*\[notify\]') { $inside = $true } elseif ($line -match '^\s*\[') { $inside = $false }
        if ($inside) { Write-Host $line }
    }
    exit 0
}

if (-not $topic) {
    # 12 random bytes, URL-safe base64 (as Python's secrets.token_urlsafe(12))
    $bytes = New-Object byte[] 12
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $topic = 'nc-test-' + ([Convert]::ToBase64String($bytes).Replace('+', '-').Replace('/', '_').TrimEnd('='))
}
if ($topic -notmatch '^[A-Za-z0-9_-]{1,64}$') {
    [Console]::Error.WriteLine("topic must be 1 to 64 letters, digits, '-' or '_': $topic"); exit 2
}
if ($server -notmatch '^https?://') { [Console]::Error.WriteLine('server must start with http:// or https://'); exit 2 }
$server = $server.TrimEnd('/')
$title = $title.Replace('"', '')

$lines = @()
if ($existing.Trim()) { $lines += '' }
$lines += "# Staff alerts (ntfy). Subscribe in the ntfy app or at $server/$topic"
$lines += '[notify]'
$lines += 'enabled = true'
$lines += "server = `"$server`""
$lines += "topic = `"$topic`""
$lines += "title = `"$title`""
$text = ($lines -join "`r`n") + "`r`n"
if ($existing -and -not $existing.EndsWith("`n")) { $text = "`r`n" + $text }
New-Item -ItemType Directory -Force 'config' | Out-Null
# UTF-8 without a BOM: what the engine's TOML reader expects (PowerShell 5.1's Add-Content would write ANSI).
[IO.File]::AppendAllText((Join-Path (Get-Location) $localToml), $text, (New-Object Text.UTF8Encoding $false))

Write-Host "Added [notify] to $localToml"
Write-Host "  topic: $topic"
Write-Host 'Next:'
Write-Host "  1. Subscribe: ntfy app (+, topic $topic) or $server/$topic in a browser"
Write-Host '  2. Restart the engine: your phone gets "Engine started"'
Write-Host '  3. Status page (http://127.0.0.1:8081), Staff alerts (ntfy), Send'
