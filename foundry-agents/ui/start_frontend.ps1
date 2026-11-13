# Start Frontend Development Server
Write-Host "Starting Multi-Agent Frontend..." -ForegroundColor Cyan
Write-Host ""

# Navigate to frontend directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location "$scriptDir\frontend"

# Check if node_modules exists
if (-not (Test-Path "node_modules")) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
    npm install
}

Write-Host ""
Write-Host "Frontend URL: http://localhost:5173" -ForegroundColor Green
Write-Host ""

npm run dev
