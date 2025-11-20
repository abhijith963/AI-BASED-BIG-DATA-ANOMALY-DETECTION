# Deployment script for Windows PowerShell
# Big Data Anomaly Detection System

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Big Data Anomaly Detection - Deployment" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Configuration
$SPARK_MASTER = if ($env:SPARK_MASTER) { $env:SPARK_MASTER } else { "local[*]" }
$MODEL_PATH = if ($env:MODEL_PATH) { $env:MODEL_PATH } else { "models" }
$INPUT_PATH = if ($env:INPUT_DATA_PATH) { $env:INPUT_DATA_PATH } else { "data/raw" }
$OUTPUT_PATH = if ($env:OUTPUT_PATH) { $env:OUTPUT_PATH } else { "data/results" }

# Create directories
Write-Host "`nCreating directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path logs, models, data/raw, data/results | Out-Null

# Step 1: Verify environment
Write-Host "`nStep 1: Verifying environment..." -ForegroundColor Green
python src/utils/verify_environment.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nEnvironment verification failed. Please fix issues and try again." -ForegroundColor Red
    Write-Host "See docs/DEPLOYMENT_GUIDE.md for troubleshooting." -ForegroundColor Yellow
    exit 1
}
Write-Host "Environment OK!" -ForegroundColor Green

# Step 2: Generate data (if not exists)
if (-not (Test-Path $INPUT_PATH) -or (Get-ChildItem $INPUT_PATH -ErrorAction SilentlyContinue | Measure-Object).Count -eq 0) {
    Write-Host "`nStep 2: Generating test data..." -ForegroundColor Green
    Write-Host "This may take a few minutes..." -ForegroundColor Yellow
    
    python data/simulated/generate_dataset.py `
        --records 1000000 `
        --output $INPUT_PATH `
        --format parquet `
        --customers 10000 `
        --merchants 1000 `
        --anomaly-rate 0.05
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Data generation failed." -ForegroundColor Red
        exit 1
    }
    Write-Host "Data generated successfully!" -ForegroundColor Green
} else {
    Write-Host "`nStep 2: Using existing data at $INPUT_PATH" -ForegroundColor Yellow
}

# Step 3: Train models
Write-Host "`nStep 3: Training models..." -ForegroundColor Green
Write-Host "This may take 10-30 minutes depending on your system..." -ForegroundColor Yellow

python src/models/train.py `
    --input $INPUT_PATH `
    --config config/model-config.yaml `
    --output $MODEL_PATH `
    --models isolation_forest one_class_svm lof

if ($LASTEXITCODE -ne 0) {
    Write-Host "`nModel training failed." -ForegroundColor Red
    Write-Host "Check logs/ directory for details." -ForegroundColor Yellow
    exit 1
}

Write-Host "`nModels trained successfully!" -ForegroundColor Green

# Check if best model was saved
if (Test-Path "$MODEL_PATH/best_model.json") {
    $bestModel = Get-Content "$MODEL_PATH/best_model.json" | ConvertFrom-Json
    Write-Host "`nBest Model: $($bestModel.best_model)" -ForegroundColor Cyan
    Write-Host "F1-Score: $($bestModel.metrics.f1_score)" -ForegroundColor Cyan
}

Write-Host "`n=========================================" -ForegroundColor Cyan
Write-Host "Deployment complete!" -ForegroundColor Green
Write-Host "Models saved to: $MODEL_PATH" -ForegroundColor Yellow
Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Run inference: python src/models/inference.py --input $INPUT_PATH --model $MODEL_PATH --output $OUTPUT_PATH" -ForegroundColor White
Write-Host "2. Generate reports: See examples/quick_start.py" -ForegroundColor White
Write-Host "=========================================" -ForegroundColor Cyan



