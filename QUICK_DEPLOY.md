# Quick Deployment Guide

## 🚀 Fastest Way to Deploy

### Prerequisites Check

```bash
# 1. Verify Python is installed
python --version  # Should be 3.8-3.10

# 2. Verify pip is installed
pip --version
```

### Step 1: Install Dependencies (2 minutes)

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Verify Environment (1 minute)

```bash
python src/utils/verify_environment.py
```

### Step 3: Generate Test Data (5-10 minutes)

```bash
# Generate 1M records (small test dataset)
python data/simulated/generate_dataset.py \
    --records 1000000 \
    --output data/raw \
    --format parquet
```

### Step 4: Train Models (10-30 minutes)

```bash
# Train all three models
python src/models/train.py \
    --input data/raw \
    --config config/model-config.yaml \
    --output models \
    --models isolation_forest one_class_svm lof
```

### Step 5: Run Inference (2-5 minutes)

```bash
# Detect anomalies in new data
python src/models/inference.py \
    --input data/raw \
    --model models \
    --config config/model-config.yaml \
    --output data/results \
    --format parquet
```

### Step 6: View Results

```python
import pandas as pd

# Load results
df = pd.read_parquet("data/results")

# View statistics
print(f"Total records: {len(df):,}")
print(f"Anomalies detected: {df['is_anomaly_predicted'].sum():,}")
print(f"Anomaly rate: {df['is_anomaly_predicted'].mean()*100:.2f}%")

# View top anomalies
print("\nTop 10 anomalies:")
print(df.nlargest(10, 'anomaly_score')[['transaction_id', 'anomaly_score', 'is_anomaly_predicted']])
```

## ⚡ Even Quicker Option

Run the quick start example (does everything automatically):

```bash
python examples/quick_start.py
```

## 🔧 Windows Users

If you encounter issues, use the PowerShell deployment script:

```powershell
powershell -ExecutionPolicy Bypass -File deployment/deploy.ps1
```

## 📚 Need More Help?

- **Detailed Guide**: See `docs/DEPLOYMENT_GUIDE.md`
- **Troubleshooting**: See `docs/DEPLOYMENT_GUIDE.md#troubleshooting`
- **Technical Docs**: See `docs/TECHNICAL_DOCUMENTATION.md`

## ✅ Deployment Checklist

After deployment, verify:

- [ ] Models saved in `models/` directory
- [ ] `models/best_model.json` exists
- [ ] Can run inference successfully
- [ ] Results saved in `data/results/`
- [ ] Performance is acceptable

---

**Time Estimate**: 20-50 minutes (depending on system and dataset size)



