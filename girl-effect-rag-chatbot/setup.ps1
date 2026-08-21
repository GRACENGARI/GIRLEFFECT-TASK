# ============================================================
# Setup script for Windows PowerShell
# Run: .\setup.ps1
#
# IMPORTANT: Requires Python 3.11 or 3.12
# Download from: https://www.python.org/downloads/release/python-3119/
# ============================================================

Write-Host "Checking Python version..." -ForegroundColor Cyan
$pythonCmd = $null

# Try py launcher first (most common on Windows)
foreach ($ver in @("3.12", "3.11", "3.10")) {
    try {
        $test = py "-$ver" --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            $pythonCmd = "py -$ver"
            Write-Host "Found Python $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Host "ERROR: Python 3.10-3.12 not found." -ForegroundColor Red
    Write-Host "Please install Python 3.11 from https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

Write-Host "`nCreating virtual environment..." -ForegroundColor Cyan
Invoke-Expression "$pythonCmd -m venv venv"

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

Write-Host "`nInstalling dependencies..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "`nSetting up .env file..." -ForegroundColor Cyan
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host ".env created from .env.example — please add your GOOGLE_API_KEY" -ForegroundColor Yellow
} else {
    Write-Host ".env already exists" -ForegroundColor Green
}

Write-Host "`n============================================" -ForegroundColor Green
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host "`nNext steps:"
Write-Host "  1. Edit .env and add your GOOGLE_API_KEY"
Write-Host "  2. Start the chatbot:    streamlit run app.py"
Write-Host "  3. Run evaluation:       python evaluation/evaluate.py"
Write-Host "  4. View results:         python evaluation/view_results.py"
