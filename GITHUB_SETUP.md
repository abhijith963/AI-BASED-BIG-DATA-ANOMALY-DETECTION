# Adding Project to GitHub

Follow these steps to add your Big Data Anomaly Detection project to GitHub.

---

## Prerequisites

### Step 1: Install Git (if not installed)

**Download Git for Windows:**
- Visit: https://git-scm.com/download/win
- Download and install Git for Windows
- During installation, select "Git from the command line and also from 3rd-party software"
- Restart PowerShell after installation

**Verify Installation:**
```powershell
git --version
```

---

## Step 2: Configure Git (First Time Only)

If this is your first time using Git, configure your name and email:

```powershell
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

---

## Step 3: Create GitHub Repository

1. **Go to GitHub**: https://github.com
2. **Sign in** (or create an account)
3. **Click the "+" icon** (top right) → "New repository"
4. **Repository settings:**
   - Repository name: `big-data-anomaly-detection` (or your preferred name)
   - Description: "AI-Based Big Data Anomaly Detection System"
   - Visibility: Public or Private (your choice)
   - **DO NOT** check "Initialize with README" (we already have files)
5. **Click "Create repository"**

---

## Step 4: Add Project to Git

Run these commands in PowerShell (in your project directory):

```powershell
# Navigate to project directory
cd "d:\Big Data Anomaly Detection"

# Initialize git repository (if not already done)
git init

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: Complete Big Data Anomaly Detection System

- Complete 7-step feature engineering pipeline
- Three ML models (Isolation Forest, One-Class SVM, LOF)
- Automated model selection and evaluation
- Performance benchmarking tools
- Complete documentation
- Deployment scripts"

# Add GitHub remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/big-data-anomaly-detection.git

# Rename main branch (if needed)
git branch -M main

# Push to GitHub
git push -u origin main
```

---

## Step 5: Verify Upload

1. Go to your GitHub repository page
2. Refresh the page
3. You should see all your project files

---

## Optional: Add GitHub Actions Badge

If you want to add a badge to your README.md, you can add:

```markdown
![GitHub](https://img.shields.io/github/license/YOUR_USERNAME/big-data-anomaly-detection)
![Python](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10-blue)
![Spark](https://img.shields.io/badge/spark-3.4.0-orange)
```

---

## Troubleshooting

### Authentication Issues

If `git push` asks for credentials:

**Option 1: Use Personal Access Token**
1. GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate new token
3. Use token as password when pushing

**Option 2: Use GitHub CLI**
```powershell
# Install GitHub CLI
winget install GitHub.cli

# Authenticate
gh auth login
```

### Large Files

If you get errors about large files:
- Make sure `.gitignore` is working (check `data/demo/` is ignored)
- If needed: `git rm --cached large_file.parquet`

### Merge Conflicts

If you get merge conflicts:
```powershell
git pull origin main --allow-unrelated-histories
# Resolve conflicts if any
git push origin main
```

---

## Quick Commands Reference

```powershell
# Check status
git status

# Add files
git add .

# Commit changes
git commit -m "Your commit message"

# Push to GitHub
git push origin main

# Pull latest changes
git pull origin main

# View commit history
git log --oneline
```

---

## Next Steps

After pushing to GitHub:

1. **Add Topics/Tags** to your repository (GitHub UI):
   - `machine-learning`
   - `anomaly-detection`
   - `big-data`
   - `pyspark`
   - `python`

2. **Create a Release**:
   - Go to Releases → Create a new release
   - Tag: `v1.0.0`
   - Title: "Initial Release - Complete System"

3. **Add License**:
   - If you want to add a license, create a file `LICENSE`
   - MIT License is common for open-source projects

---

**That's it! Your project is now on GitHub! 🎉**


