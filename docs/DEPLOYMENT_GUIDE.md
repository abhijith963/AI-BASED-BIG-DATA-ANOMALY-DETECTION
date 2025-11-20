# Deployment Guide
## AI-Based Big Data Anomaly Detection System

**Version**: 1.0.0  
**Last Updated**: 2024

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Deployment (Local)](#quick-deployment-local)
3. [Step-by-Step Deployment](#step-by-step-deployment)
4. [Production Deployment](#production-deployment)
5. [Windows-Specific Instructions](#windows-specific-instructions)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Required Software

| Software | Version | Purpose |
|----------|---------|---------|
| **Python** | 3.8 - 3.10 | Core language |
| **Java** | JDK 8, 11, or 17 | Required for Spark |
| **Apache Spark** | 3.4.0+ | Distributed processing |
| **Hadoop** | 3.3.4+ (optional) | HDFS storage |

### System Requirements

- **RAM**: 16 GB minimum (32 GB recommended)
- **Storage**: 100 GB free space
- **CPU**: 4+ cores recommended

---

## Quick Deployment (Local)

### Option 1: Python-Only Deployment (No Spark/Hadoop)

For small datasets and testing, you can deploy without Spark:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate test data
python data/simulated/generate_dataset.py --records 10000 --output data/demo

# 3. Run quick start example
python examples/quick_start.py
```

### Option 2: Local Spark Deployment

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Install Spark locally (if not installed)
# Download from: https://spark.apache.org/downloads.html
# Extract and set SPARK_HOME environment variable

# 3. Verify environment
python src/utils/verify_environment.py

# 4. Generate data
python data/simulated/generate_dataset.py --records 100000 --output data/raw

# 5. Train models
python src/models/train.py --input data/raw --output models

# 6. Run inference
python src/models/inference.py --input data/raw --model models --output data/results
```

---

## Step-by-Step Deployment

### Step 1: Install Dependencies

#### Windows (PowerShell)

```powershell
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt
```

#### Linux/Mac

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python packages
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Install Spark (Optional but Recommended)

#### Windows

1. **Download Spark**:
   - Visit: https://spark.apache.org/downloads.html
   - Download: `spark-3.4.0-bin-hadoop3.tgz`
   - Extract to: `C:\spark\` (or your preferred location)

2. **Set Environment Variables**:
   ```powershell
   # Set environment variables (permanent)
   [System.Environment]::SetEnvironmentVariable("SPARK_HOME", "C:\spark\spark-3.4.0-bin-hadoop3", "User")
   [System.Environment]::SetEnvironmentVariable("PYSPARK_PYTHON", "python", "User")
   [System.Environment]::SetEnvironmentVariable("PATH", "$env:PATH;C:\spark\spark-3.4.0-bin-hadoop3\bin", "User")
   
   # Restart PowerShell to apply changes
   ```

3. **Install WinUtils** (required for Spark on Windows):
   ```powershell
   # Download WinUtils from: https://github.com/steveloughran/winutils
   # Extract to: C:\hadoop\bin\
   [System.Environment]::SetEnvironmentVariable("HADOOP_HOME", "C:\hadoop", "User")
   ```

#### Linux/Mac

```bash
# Download Spark
wget https://archive.apache.org/dist/spark/spark-3.4.0/spark-3.4.0-bin-hadoop3.tgz
tar -xzf spark-3.4.0-bin-hadoop3.tgz
sudo mv spark-3.4.0-bin-hadoop3 /opt/spark

# Set environment variables
export SPARK_HOME=/opt/spark
export PATH=$PATH:$SPARK_HOME/bin
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3

# Add to ~/.bashrc or ~/.zshrc for persistence
echo 'export SPARK_HOME=/opt/spark' >> ~/.bashrc
echo 'export PATH=$PATH:$SPARK_HOME/bin' >> ~/.bashrc
```

### Step 3: Verify Environment

```bash
# Run verification script
python src/utils/verify_environment.py
```

Expected output:
```
✓ Python version: 3.x.x
✓ PySpark version: 3.4.x
✓ Spark version: 3.4.x
✓ Required libraries: OK
```

### Step 4: Generate Test Data

```bash
# Generate small test dataset (1M records)
python data/simulated/generate_dataset.py \
    --records 1000000 \
    --output data/raw \
    --format parquet \
    --customers 10000 \
    --merchants 1000 \
    --anomaly-rate 0.05
```

**Output**: Data saved to `data/raw/` in Parquet format

### Step 5: Train Models

#### Using Python Script (Recommended)

```bash
python src/models/train.py \
    --input data/raw \
    --config config/model-config.yaml \
    --output models \
    --models isolation_forest one_class_svm lof
```

#### Using Spark Submit (For Large Datasets)

```bash
# Linux/Mac
spark-submit \
    --master local[*] \
    --py-files src/etl/feature_engineering.py,src/models/anomaly_detector.py \
    src/models/train.py \
    --input data/raw \
    --config config/model-config.yaml \
    --output models \
    --models isolation_forest one_class_svm lof

# Windows (PowerShell)
spark-submit `
    --master local[*] `
    --py-files src/etl/feature_engineering.py,src/models/anomaly_detector.py `
    src/models/train.py `
    --input data/raw `
    --config config/model-config.yaml `
    --output models `
    --models isolation_forest one_class_svm lof
```

**Output**: 
- Trained models saved to `models/` directory
- Best model info saved to `models/best_model.json`

### Step 6: Run Inference

```bash
python src/models/inference.py \
    --input data/raw \
    --model models \
    --config config/model-config.yaml \
    --output data/results \
    --format parquet
```

**Output**: Results saved to `data/results/` with anomaly predictions

### Step 7: Generate Reports

```python
from src.visualization.anomaly_reporting import AnomalyReporter
import pandas as pd

# Load results
df = pd.read_parquet("data/results")

# Generate report
reporter = AnomalyReporter(df)
reporter.generate_report()
reporter.plot_anomaly_distribution()
reporter.plot_time_series_anomalies(time_col="timestamp", value_col="amount")

# Create interactive dashboard
reporter.create_interactive_dashboard()
```

**Output**: Reports saved to `reports/` directory

---

## Production Deployment

### Option 1: Docker Deployment

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  spark-master:
    image: bitnami/spark:3.4.0
    container_name: spark-master
    environment:
      - SPARK_MODE=master
      - SPARK_RPC_AUTHENTICATION_ENABLED=no
      - SPARK_RPC_ENCRYPTION_ENABLED=no
    ports:
      - "8080:8080"
      - "7077:7077"
    volumes:
      - ./:/workspace
      - ./models:/models
      - ./data:/data

  spark-worker:
    image: bitnami/spark:3.4.0
    container_name: spark-worker
    environment:
      - SPARK_MODE=worker
      - SPARK_MASTER_URL=spark://spark-master:7077
      - SPARK_WORKER_MEMORY=2g
      - SPARK_WORKER_CORES=2
    depends_on:
      - spark-master
    volumes:
      - ./:/workspace
      - ./models:/models
      - ./data:/data
```

Deploy:

```bash
docker-compose up -d
```

### Option 2: Cloud Deployment (AWS EMR)

```bash
# Create EMR cluster
aws emr create-cluster \
    --name "Anomaly Detection Cluster" \
    --release-label emr-6.9.0 \
    --instance-type m5.xlarge \
    --instance-count 3 \
    --applications Name=Hadoop Name=Spark \
    --ec2-attributes KeyName=your-key-pair \
    --log-uri s3://your-bucket/emr-logs/

# Submit job
aws emr add-steps \
    --cluster-id j-XXXXXXXXXXXXX \
    --steps Type=Spark,Name="Train Models",\
      ActionOnFailure=CONTINUE,\
      Args=[--deploy-mode,cluster,--py-files,s3://your-bucket/src/,\
            s3://your-bucket/src/models/train.py,\
            --input,s3://your-bucket/data/raw,\
            --output,s3://your-bucket/models]
```

### Option 3: Kubernetes Deployment

See Kubernetes documentation for Spark Operator setup.

---

## Windows-Specific Instructions

### Installation on Windows

1. **Install Python**:
   - Download from: https://www.python.org/downloads/
   - Check "Add Python to PATH" during installation

2. **Install Java**:
   ```powershell
   # Download JDK 11 from Oracle or OpenJDK
   # Install and set JAVA_HOME
   [System.Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Java\jdk-11", "User")
   ```

3. **Install Spark**:
   ```powershell
   # Download and extract Spark
   # Set SPARK_HOME (see Step 2 above)
   ```

4. **Install WinUtils**:
   ```powershell
   # Required for Spark on Windows
   # Download from: https://github.com/steveloughran/winutils
   # Extract to C:\hadoop\bin\
   ```

### Running on Windows

```powershell
# Activate virtual environment
venv\Scripts\activate

# Set environment variables for current session
$env:SPARK_HOME = "C:\spark\spark-3.4.0-bin-hadoop3"
$env:PATH += ";$env:SPARK_HOME\bin"
$env:PYSPARK_PYTHON = "python"

# Verify Spark
spark-submit --version

# Run training
python src/models/train.py --input data/raw --output models
```

---

## Deployment Scripts

### Using Provided Scripts

#### Linux/Mac

```bash
# Make scripts executable
chmod +x deployment/deploy.sh
chmod +x deployment/run_inference.sh

# Set environment variables
export SPARK_MASTER=spark://localhost:7077
export MODEL_PATH=models
export INPUT_DATA_PATH=data/raw
export OUTPUT_PATH=data/results

# Deploy training
bash deployment/deploy.sh

# Run inference
bash deployment/run_inference.sh
```

#### Windows (PowerShell)

```powershell
# Set environment variables
$env:SPARK_MASTER = "local[*]"
$env:MODEL_PATH = "models"
$env:INPUT_DATA_PATH = "data/raw"
$env:OUTPUT_PATH = "data/results"

# Run training (convert .sh to .ps1 or use Python directly)
python src/models/train.py --input $env:INPUT_DATA_PATH --output $env:MODEL_PATH

# Run inference
python src/models/inference.py --input $env:INPUT_DATA_PATH --model $env:MODEL_PATH --output $env:OUTPUT_PATH
```

---

## Automated Deployment Workflow

### Complete Deployment Script (Windows PowerShell)

Create `deployment/deploy.ps1`:

```powershell
# Deployment script for Windows

Write-Host "========================================="
Write-Host "Big Data Anomaly Detection - Deployment"
Write-Host "========================================="

# Configuration
$SPARK_MASTER = if ($env:SPARK_MASTER) { $env:SPARK_MASTER } else { "local[*]" }
$MODEL_PATH = if ($env:MODEL_PATH) { $env:MODEL_PATH } else { "models" }
$INPUT_PATH = if ($env:INPUT_DATA_PATH) { $env:INPUT_DATA_PATH } else { "data/raw" }
$OUTPUT_PATH = if ($env:OUTPUT_PATH) { $env:OUTPUT_PATH } else { "data/results" }

# Step 1: Verify environment
Write-Host "`nStep 1: Verifying environment..."
python src/utils/verify_environment.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Environment verification failed. Please fix issues and try again."
    exit 1
}

# Step 2: Generate data (if not exists)
if (-not (Test-Path $INPUT_PATH)) {
    Write-Host "`nStep 2: Generating test data..."
    python data/simulated/generate_dataset.py --records 1000000 --output $INPUT_PATH
}

# Step 3: Train models
Write-Host "`nStep 3: Training models..."
python src/models/train.py `
    --input $INPUT_PATH `
    --config config/model-config.yaml `
    --output $MODEL_PATH `
    --models isolation_forest one_class_svm lof

if ($LASTEXITCODE -ne 0) {
    Write-Host "Model training failed."
    exit 1
}

Write-Host "`nDeployment complete!"
Write-Host "Models saved to: $MODEL_PATH"
Write-Host "========================================="
```

Run:

```powershell
powershell -ExecutionPolicy Bypass -File deployment/deploy.ps1
```

---

## Troubleshooting

### Common Issues

#### 1. Python Not Found

**Problem**: `python: command not found`

**Solution**:
```bash
# Windows
# Use: py -m or python3
py -m pip install -r requirements.txt

# Linux/Mac
python3 --version
python3 -m pip install -r requirements.txt
```

#### 2. Spark Not Found

**Problem**: `spark-submit: command not found`

**Solution**:
- Verify SPARK_HOME is set
- Add Spark bin to PATH
- Restart terminal/PowerShell

#### 3. Java Not Found

**Problem**: `JAVA_HOME is not set`

**Solution**:
```powershell
# Windows
[System.Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Java\jdk-11", "User")

# Linux/Mac
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

#### 4. PySpark Import Error

**Problem**: `ModuleNotFoundError: No module named 'pyspark'`

**Solution**:
```bash
pip install pyspark
# Or
pip install -r requirements.txt
```

#### 5. Memory Errors

**Problem**: OutOfMemoryError or processing too slow

**Solution**:
- Increase Spark executor memory in `config/spark-config/spark-defaults.conf`
- Reduce batch sizes
- Use data partitioning

#### 6. HDFS Connection Failed

**Problem**: Cannot connect to HDFS

**Solution**:
- For local testing, use local file paths instead of HDFS
- Verify HDFS is running: `hdfs dfs -ls /`
- Check `config/hadoop-config/core-site.xml`

### Getting Help

1. **Check Logs**: Look in `logs/` directory
2. **Verify Environment**: Run `python src/utils/verify_environment.py`
3. **Check Configuration**: Verify `config/model-config.yaml`
4. **Review Documentation**: See `docs/TECHNICAL_DOCUMENTATION.md`

---

## Next Steps

After successful deployment:

1. **Benchmark Performance**:
   ```bash
   python src/utils/performance_benchmark.py \
       --input data/raw \
       --model models \
       --benchmark all
   ```

2. **Generate Reports**:
   ```python
   from src.visualization.anomaly_reporting import AnomalyReporter
   import pandas as pd
   df = pd.read_parquet("data/results")
   reporter = AnomalyReporter(df)
   reporter.generate_report()
   ```

3. **Set Up Monitoring**: Configure Spark UI and logging

4. **Schedule Jobs**: Use Apache Airflow or cron for automated runs

---

## Deployment Checklist

- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Environment verified (`python src/utils/verify_environment.py`)
- [ ] Test data generated
- [ ] Models trained successfully
- [ ] Inference pipeline tested
- [ ] Reports generated
- [ ] Performance benchmarked
- [ ] Documentation reviewed

---

**For detailed technical information, see `docs/TECHNICAL_DOCUMENTATION.md`**



