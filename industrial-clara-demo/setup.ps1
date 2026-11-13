<#
.SYNOPSIS
    Industrial CLARA – One-click setup for Windows.

.DESCRIPTION
    This script installs every dependency needed to run Industrial CLARA:
      1. Foundry Local  (Microsoft edge AI runtime)
      2. Qwen 2.5 0.5B  model (downloaded + loaded into Foundry Local)
      3. Python virtual-env + backend pip packages
      4. Node.js frontend npm packages

    After setup completes it prints the commands to start the app.

.NOTES
    Requirements:
      - Windows 10/11
      - Python 3.11+  (python or python3 on PATH)
      - Node.js 18+   (node + npm on PATH)
      - winget         (ships with Windows 11; on Win10 install "App Installer" from Store)

    Run from the repo root:
        .\setup.ps1
#>

param(
    [switch]$SkipFoundry,      # Skip Foundry Local install (if already installed)
    [switch]$SkipModel,        # Skip model download       (if already cached)
    [switch]$SkipBackend,      # Skip Python venv + pip
    [switch]$SkipFrontend      # Skip npm install
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Industrial CLARA - Automated Setup                            " -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

# ─────────────────────────────────────────────────────────────────────────────
# Helper: check whether a command exists
# ─────────────────────────────────────────────────────────────────────────────
function Test-Command($cmd) {
    $null -ne (Get-Command $cmd -ErrorAction SilentlyContinue)
}

# ─────────────────────────────────────────────────────────────────────────────
# 1. FOUNDRY LOCAL
# ─────────────────────────────────────────────────────────────────────────────
if (-not $SkipFoundry) {
    Write-Host "[1/4] Foundry Local" -ForegroundColor Yellow

    if (Test-Command "foundry") {
        Write-Host "  ✓ Foundry Local is already installed." -ForegroundColor Green
    }
    else {
        Write-Host "  → Installing Foundry Local via winget..." -ForegroundColor White
        if (-not (Test-Command "winget")) {
            Write-Host "  ✗ winget not found. Install 'App Installer' from the Microsoft Store, then re-run." -ForegroundColor Red
            exit 1
        }
        winget install Microsoft.FoundryLocal --accept-package-agreements --accept-source-agreements
        # Refresh PATH so the current session sees foundry.exe
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                     [System.Environment]::GetEnvironmentVariable("Path", "User")
        if (-not (Test-Command "foundry")) {
            Write-Host "  ✗ foundry.exe not on PATH after install. Close and reopen PowerShell, then re-run." -ForegroundColor Red
            exit 1
        }
        Write-Host "  ✓ Foundry Local installed." -ForegroundColor Green
    }

    # Make sure the service is running
    $svcStatus = foundry service status 2>&1 | Out-String
    if ($svcStatus -notmatch "running") {
        Write-Host "  → Starting Foundry Local service..." -ForegroundColor White
        foundry service start 2>&1 | Out-Null
    }
    Write-Host "  ✓ Foundry Local service is running." -ForegroundColor Green
}
else {
    Write-Host "[1/4] Foundry Local — skipped" -ForegroundColor DarkGray
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL DOWNLOAD & LOAD
# ─────────────────────────────────────────────────────────────────────────────
$MODEL_ALIAS = "qwen2.5-0.5b"

if (-not $SkipModel) {
    Write-Host "[2/4] Model: $MODEL_ALIAS (~0.8 GB)" -ForegroundColor Yellow

    # Download model to local cache (idempotent — skips if already cached)
    Write-Host "  → Downloading model (if not cached)..." -ForegroundColor White
    foundry model download $MODEL_ALIAS 2>&1 | Out-String | Write-Host

    # Load model into the service
    Write-Host "  → Loading model into Foundry Local..." -ForegroundColor White
    foundry model load $MODEL_ALIAS 2>&1 | Out-String | Write-Host

    # Detect the endpoint port
    $statusLine = foundry service status 2>&1 | Out-String
    if ($statusLine -match "http://127\.0\.0\.1:(\d+)") {
        $port = $Matches[1]
        Write-Host "  ✓ Model loaded. Foundry endpoint: http://127.0.0.1:$port/v1" -ForegroundColor Green
        # Save for later use
        $env:FOUNDRY_ENDPOINT = "http://127.0.0.1:$port/v1"
    }
    else {
        Write-Host "  ⚠ Could not auto-detect Foundry port. Set FOUNDRY_ENDPOINT manually." -ForegroundColor DarkYellow
    }
}
else {
    Write-Host "[2/4] Model download — skipped" -ForegroundColor DarkGray
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. PYTHON BACKEND
# ─────────────────────────────────────────────────────────────────────────────
if (-not $SkipBackend) {
    Write-Host "[3/4] Python backend" -ForegroundColor Yellow

    # Find python
    $py = if (Test-Command "python") { "python" }
          elseif (Test-Command "python3") { "python3" }
          else { $null }

    if (-not $py) {
        Write-Host "  ✗ Python not found. Install Python 3.11+ and add to PATH." -ForegroundColor Red
        exit 1
    }

    $pyVer = & $py --version 2>&1
    Write-Host "  Using $pyVer" -ForegroundColor White

    $backendDir = Join-Path $root "backend"
    $venvDir    = Join-Path $backendDir "venv"

    if (-not (Test-Path $venvDir)) {
        Write-Host "  → Creating virtual environment..." -ForegroundColor White
        & $py -m venv $venvDir
    }

    # Activate venv
    $activateScript = Join-Path $venvDir "Scripts\Activate.ps1"
    . $activateScript

    Write-Host "  → Installing pip packages..." -ForegroundColor White
    pip install --upgrade pip --quiet
    pip install -r (Join-Path $backendDir "requirements.txt") --quiet

    Write-Host "  ✓ Backend dependencies installed." -ForegroundColor Green
}
else {
    Write-Host "[3/4] Python backend — skipped" -ForegroundColor DarkGray
}

# ─────────────────────────────────────────────────────────────────────────────
# 4. NODE.JS FRONTEND
# ─────────────────────────────────────────────────────────────────────────────
if (-not $SkipFrontend) {
    Write-Host "[4/4] Node.js frontend" -ForegroundColor Yellow

    if (-not (Test-Command "node")) {
        Write-Host "  ✗ Node.js not found. Install Node.js 18+ and add to PATH." -ForegroundColor Red
        exit 1
    }

    $nodeVer = node --version
    Write-Host "  Using Node $nodeVer" -ForegroundColor White

    $frontendDir = Join-Path $root "frontend"
    Push-Location $frontendDir
    Write-Host "  → Installing npm packages (this may take a few minutes)..." -ForegroundColor White
    npm install --loglevel warn
    Pop-Location

    Write-Host "  ✓ Frontend dependencies installed." -ForegroundColor Green
}
else {
    Write-Host "[4/4] Node.js frontend — skipped" -ForegroundColor DarkGray
}

# ─────────────────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "  Setup complete!                                               " -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "To start Industrial CLARA:" -ForegroundColor White
Write-Host ""
Write-Host "  Terminal 1 – Backend:" -ForegroundColor Cyan
Write-Host "    cd backend"
Write-Host "    venv\Scripts\Activate.ps1"
if ($env:FOUNDRY_ENDPOINT) {
    Write-Host "    `$env:FOUNDRY_ENDPOINT = '$env:FOUNDRY_ENDPOINT'"
}
Write-Host "    python run.py"
Write-Host ""
Write-Host "  Terminal 2 – Frontend:" -ForegroundColor Cyan
Write-Host "    cd frontend"
Write-Host "    npm run dev"
Write-Host ""
Write-Host "  Then open: http://localhost:3000" -ForegroundColor White
Write-Host ""
