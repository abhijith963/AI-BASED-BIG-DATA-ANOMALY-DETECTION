# Git Setup Script for GitHub
# This script helps you add your project to GitHub

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "GitHub Setup - Anomaly Detection Project" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Git is installed
$gitInstalled = $null
try {
    $gitInstalled = Get-Command git -ErrorAction Stop
    Write-Host "✓ Git found: $($gitInstalled.Source)" -ForegroundColor Green
    Write-Host "  Version: $(git --version)" -ForegroundColor Gray
}
catch {
    Write-Host "✗ Git not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Git from: https://git-scm.com/download/win" -ForegroundColor Yellow
    Write-Host "Then restart PowerShell and run this script again." -ForegroundColor Yellow
    exit 1
}

# Check if already a git repository
if (Test-Path ".git") {
    Write-Host "`n✓ Git repository already initialized" -ForegroundColor Green
} else {
    Write-Host "`nInitializing Git repository..." -ForegroundColor Yellow
    git init
    Write-Host "✓ Repository initialized" -ForegroundColor Green
}

# Check git config
Write-Host "`nChecking Git configuration..." -ForegroundColor Yellow
$gitUser = git config --global user.name
$gitEmail = git config --global user.email

if ([string]::IsNullOrEmpty($gitUser)) {
    Write-Host "⚠ Git user.name not configured" -ForegroundColor Yellow
    Write-Host "  Run: git config --global user.name 'Your Name'" -ForegroundColor White
} else {
    Write-Host "  User: $gitUser" -ForegroundColor Gray
}

if ([string]::IsNullOrEmpty($gitEmail)) {
    Write-Host "⚠ Git user.email not configured" -ForegroundColor Yellow
    Write-Host "  Run: git config --global user.email 'your.email@example.com'" -ForegroundColor White
} else {
    Write-Host "  Email: $gitEmail" -ForegroundColor Gray
}

Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Create a repository on GitHub:" -ForegroundColor White
Write-Host "   https://github.com/new" -ForegroundColor Gray
Write-Host "   (Do NOT initialize with README)" -ForegroundColor Gray
Write-Host ""
Write-Host "2. Run these commands:" -ForegroundColor White
Write-Host ""
Write-Host "   git add ." -ForegroundColor Cyan
Write-Host "   git commit -m 'Initial commit: Complete Big Data Anomaly Detection System'" -ForegroundColor Cyan
Write-Host "   git branch -M main" -ForegroundColor Cyan
Write-Host "   git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git" -ForegroundColor Cyan
Write-Host "   git push -u origin main" -ForegroundColor Cyan
Write-Host ""
Write-Host "   (Replace YOUR_USERNAME and REPO_NAME with your GitHub details)" -ForegroundColor Gray
Write-Host ""
Write-Host "3. See GITHUB_SETUP.md for detailed instructions" -ForegroundColor Yellow
Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan

