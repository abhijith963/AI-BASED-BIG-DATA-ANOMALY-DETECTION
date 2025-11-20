# Quick Deploy Script - Run this after Python is installed
# Make sure to restart PowerShell after installing Python!

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Quick Deploy - Anomaly Detection System" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is available
$pythonCmd = $null
try {
    $pythonCmd = Get-Command python -ErrorAction Stop
    Write-Host "✓ Python found: $($pythonCmd.Source)" -ForegroundColor Green
} catch {
    Write-Host "✗ Python not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please:" -ForegroundColor Yellow
    Write-Host "1. Install Python from https://www.python.org/downloads/" -ForegroundColor White
    Write-Host "2. Check 'Add Python to PATH' during installation" -ForegroundColor White
    Write-Host "3. RESTART PowerShell after installation" -ForegroundColor White
    Write-Host ""
    exit 1
}

# Step 1: Install dependencies
Write-Host "`nStep 1: Installing dependencies..." -ForegroundColor Yellow
Write-Host "This may take a few minutes..." -ForegroundColor Gray

python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ pip upgrade failed" -ForegroundColor Red
    exit 1
}

python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Dependency installation failed" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Dependencies installed successfully!" -ForegroundColor Green

# Step 2: Verify environment
Write-Host "`nStep 2: Verifying environment..." -ForegroundColor Yellow
python src/utils/verify_environment.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠ Some checks failed, but continuing..." -ForegroundColor Yellow
}

# Step 3: Run quick start
Write-Host "`nStep 3: Running quick start example..." -ForegroundColor Yellow
Write-Host "This will:" -ForegroundColor Gray
Write-Host "  - Generate test data" -ForegroundColor Gray
Write-Host "  - Train models" -ForegroundColor Gray
Write-Host "  - Detect anomalies" -ForegroundColor Gray
Write-Host "  - Generate reports" -ForegroundColor Gray
Write-Host ""

python examples/quick_start.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Quick start failed" -ForegroundColor Red
    Write-Host "Check the error messages above" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n=========================================" -ForegroundColor Cyan
Write-Host "✓ Quick Deploy Complete!" -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Results saved to:" -ForegroundColor Yellow
Write-Host "  - Data: data/demo/" -ForegroundColor White
Write-Host "  - Reports: reports/" -ForegroundColor White
Write-Host ""
Write-Host "To view results:" -ForegroundColor Yellow
Write-Host "  python -c `"import pandas as pd; df = pd.read_parquet('data/demo/sample_data.parquet'); print(f'Total: {len(df)}, Anomalies: {df[\"is_anomaly\"].sum()}'`"`" -ForegroundColor White
Write-Host ""



