# Mazu 1-command installer for Windows (PowerShell & CMD)
# Usage (CMD):
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/turgutino/Mazu/main/install.ps1 | iex"
# Usage (PowerShell):
#   irm https://raw.githubusercontent.com/turgutino/Mazu/main/install.ps1 | iex

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "  Mazu Installer (Windows)" -ForegroundColor Cyan
Write-Host "  ========================" -ForegroundColor DarkGray

# 1. Locate Python 3.11+
$pyCmd = $null
foreach ($candidate in @("python", "python3", "py")) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) {
        try {
            $ver = if ($candidate -eq "py") { & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null }
                   else { & $candidate -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null }
            if ($ver) {
                $parts = $ver.Trim().Split(".")
                if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 11) {
                    $pyCmd = $candidate
                    Write-Host "  [ok] Found Python $ver ($candidate)" -ForegroundColor Green
                    break
                }
            }
        } catch {}
    }
}

if (-not $pyCmd) {
    Write-Host "  [!] Python 3.11+ is required." -ForegroundColor Yellow
    Write-Host "      Install it with:  winget install Python.Python.3.12" -ForegroundColor White
    Write-Host "      Then reopen CMD and run this command again." -ForegroundColor White
    exit 1
}

# 2. Create isolated venv under ~/.mazu-app/.venv
$installRoot = Join-Path $HOME ".mazu-app"
$venvDir = Join-Path $installRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$venvScripts = Join-Path $venvDir "Scripts"

if (-not (Test-Path $venvPython)) {
    Write-Host "  [..] Creating isolated environment in $venvDir ..."
    New-Item -ItemType Directory -Force -Path $installRoot | Out-Null
    if ($pyCmd -eq "py") { & py -3 -m venv $venvDir } else { & $pyCmd -m venv $venvDir }
}

# 3. Install / upgrade mazu (all providers + documents) and mazu-web
Write-Host "  [..] Installing Mazu + mazu-web (this takes ~20 seconds) ..."
& $venvPython -m pip install --upgrade --quiet pip
& $venvPython -m pip install --upgrade "mazu[openai,gemini,documents]" mazu-web

# 4. Add Scripts folder to User PATH if not already present
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $userPath) { $userPath = "" }
if ($userPath -notlike "*$venvScripts*") {
    $newPath = if ($userPath.TrimEnd(";") -ne "") { "$($userPath.TrimEnd(';'));$venvScripts" } else { $venvScripts }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path = "$venvScripts;$env:Path"
    Write-Host "  [ok] Added 'mazu' and 'mazu-web' to your PATH." -ForegroundColor Green
}

Write-Host ""
Write-Host "  [ok] Mazu is installed and ready!" -ForegroundColor Green
Write-Host "       Terminal CLI:  mazu chat" -ForegroundColor White
Write-Host "       Browser UI:    mazu-web" -ForegroundColor White
Write-Host ""
Write-Host "  Launching mazu-web in your browser (Ctrl+C to stop)..." -ForegroundColor Cyan
& (Join-Path $venvScripts "mazu-web.exe")
