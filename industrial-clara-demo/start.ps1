<#
.SYNOPSIS
    Start Industrial CLARA (backend + frontend) after setup.ps1 has been run.
#>

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

# ── Detect Foundry Local port ────────────────────────────────────────────────
$statusLine = foundry service status 2>&1 | Out-String
if ($statusLine -match "http://127\.0\.0\.1:(\d+)") {
    $port = $Matches[1]
    $env:FOUNDRY_ENDPOINT = "http://127.0.0.1:$port/v1"
    Write-Host "Foundry Local detected on port $port" -ForegroundColor Green
}
else {
    Write-Host "⚠ Foundry Local not detected. Start it first: foundry service start" -ForegroundColor Red
    exit 1
}

# ── Verify model is loaded ──────────────────────────────────────────────────
$loaded = foundry service list 2>&1 | Out-String
if ($loaded -notmatch "qwen2.5-0.5b") {
    Write-Host "→ Loading model qwen2.5-0.5b..." -ForegroundColor Yellow
    foundry model load qwen2.5-0.5b 2>&1 | Out-Null
}
Write-Host "✓ Model qwen2.5-0.5b is loaded" -ForegroundColor Green

# ── Start backend ───────────────────────────────────────────────────────────
Write-Host ""
Write-Host "Starting backend on http://localhost:8000 ..." -ForegroundColor Cyan

$backendDir = Join-Path $root "backend"
$venvPython = Join-Path $backendDir "venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "✗ Virtual environment not found. Run setup.ps1 first." -ForegroundColor Red
    exit 1
}

$backendJob = Start-Process -PassThru -NoNewWindow -FilePath $venvPython `
    -ArgumentList "run.py" `
    -WorkingDirectory $backendDir `
    -RedirectStandardError "$root\backend.err.log"

# ── Start frontend ──────────────────────────────────────────────────────────
Write-Host "Starting frontend on http://localhost:3000 ..." -ForegroundColor Cyan

$frontendDir = Join-Path $root "frontend"
$frontendJob = Start-Process -PassThru -NoNewWindow -FilePath "npm" `
    -ArgumentList "run","dev" `
    -WorkingDirectory $frontendDir

Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "  Industrial CLARA is starting!                                 " -ForegroundColor Green
Write-Host "  Backend:  http://localhost:8000                               " -ForegroundColor Green
Write-Host "  Frontend: http://localhost:3000                               " -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray

try {
    # Keep script alive until user hits Ctrl+C
    while ($true) {
        if ($backendJob.HasExited) {
            Write-Host "Backend process exited unexpectedly." -ForegroundColor Red
            break
        }
        Start-Sleep -Seconds 2
    }
}
finally {
    Write-Host "Shutting down..." -ForegroundColor Yellow
    if (-not $backendJob.HasExited)  { Stop-Process -Id $backendJob.Id  -Force -ErrorAction SilentlyContinue }
    if (-not $frontendJob.HasExited) { Stop-Process -Id $frontendJob.Id -Force -ErrorAction SilentlyContinue }
    # Also kill any child npm/node processes
    Get-Process -Name "node" -ErrorAction SilentlyContinue | Where-Object {
        $_.StartTime -gt (Get-Date).AddMinutes(-30)
    } | Stop-Process -Force -ErrorAction SilentlyContinue
}
