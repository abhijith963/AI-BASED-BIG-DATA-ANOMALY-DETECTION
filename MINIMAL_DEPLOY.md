# Minimal Quick Deployment
## Fastest Way to Get Started (No Spark Required)

This is the absolute simplest deployment - perfect for testing and small datasets.

---

## ⚡ 3-Step Deployment (10-15 minutes)

### Step 1: Install Dependencies (2 min)

```powershell
# Activate virtual environment (if you created one)
venv\Scripts\activate

# Install everything needed
pip install -r requirements.txt
```

### Step 2: Run Quick Start (5-10 min)

```powershell
# This does EVERYTHING automatically:
# - Generates test data
# - Trains models
# - Detects anomalies
# - Generates reports
python examples/quick_start.py
```

**That's it!** The quick start example handles everything automatically.

---

## 🎯 What You Get

After running `quick_start.py`:
- ✅ Test dataset generated
- ✅ Models trained
- ✅ Anomalies detected
- ✅ Reports generated in `reports/` folder
- ✅ Visualization plots created

---

## 📊 View Results

```python
# Open Python and check results
python

>>> import pandas as pd
>>> df = pd.read_parquet("data/demo/sample_data.parquet")
>>> print(f"Total records: {len(df)}")
>>> print(f"Anomalies: {df['is_anomaly'].sum()}")
```

---

## 🔄 Run Again with Different Data

```powershell
# Generate your own data
python data/simulated/generate_dataset.py --records 50000 --output data/my_data

# Run inference on it
python examples/quick_start.py
```

---

## ✅ That's All You Need!

No Spark setup, no HDFS configuration, no complex setup - just run `quick_start.py` and you're done!

---

**Time**: 10-15 minutes total
**Complexity**: ⭐ (easiest)
**Requirements**: Just Python + pip



