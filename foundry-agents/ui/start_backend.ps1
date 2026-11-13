# Start Backend Server
Write-Host "Starting Multi-Agent Backend..." -ForegroundColor Cyan
Write-Host ""

# Navigate to the correct directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# Install dependencies if needed
if (-not (Get-Command uvicorn -ErrorAction SilentlyContinue)) {
    Write-Host "Installing backend dependencies..." -ForegroundColor Yellow
    pip install fastapi uvicorn python-multipart websockets
}

# Start the backend
Write-Host "Backend URL: http://localhost:8000" -ForegroundColor Green
Write-Host "API Docs: http://localhost:8000/docs" -ForegroundColor Green
Write-Host ""

python -m uvicorn backend:app --reload --host 0.0.0.0 --port 8000
