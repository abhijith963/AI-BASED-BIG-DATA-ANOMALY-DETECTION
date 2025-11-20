# Phase 1: Environment Setup Guide

## 🎯 Overview

This document provides comprehensive instructions for setting up the development and production environments for the AI-Based Big Data Anomaly Detection System. The system requires Hadoop (HDFS) and Apache Spark clusters configured for distributed processing.

## 📋 Prerequisites

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **OS** | Linux (Ubuntu 20.04+) / Windows 10+ | Linux (Ubuntu 22.04 LTS) |
| **CPU** | 4 cores | 8+ cores |
| **RAM** | 16 GB | 32 GB+ |
| **Storage** | 100 GB free | 500 GB+ (SSD recommended) |
| **Java** | JDK 8+ | JDK 11 |
| **Python** | 3.8+ | 3.9 or 3.10 |

---

## 🔧 Component Versions

### Required Software Versions

| Software | Version | Notes |
|----------|---------|-------|
| **Hadoop** | 3.3.4+ | HDFS for distributed storage |
| **Spark** | 3.4.0+ | Distributed processing engine |
| **Python** | 3.8 - 3.10 | Not 3.11+ (PySpark compatibility) |
| **Java** | JDK 8, 11, or 17 | Required for Spark/Hadoop |
| **Scala** | 2.12 (for Spark) | Built into Spark |

---

## 🏗️ Setup Options

### Option 1: Local Development Setup (Single Machine)

Best for: Development, testing, small datasets (<10GB)

#### 1.1 Install Java

**Ubuntu/Linux:**
```bash
sudo apt update
sudo apt install openjdk-11-jdk
java -version  # Verify installation
```

**Windows:**
- Download JDK 11 from Oracle or OpenJDK
- Install and set `JAVA_HOME` environment variable

#### 1.2 Install Hadoop (Pseudo-Distributed Mode)

**Download Hadoop:**
```bash
wget https://archive.apache.org/dist/hadoop/common/hadoop-3.3.4/hadoop-3.3.4.tar.gz
tar -xzf hadoop-3.3.4.tar.gz
sudo mv hadoop-3.3.4 /opt/hadoop
```

**Set Environment Variables:**
```bash
export HADOOP_HOME=/opt/hadoop
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
export PATH=$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin
```

**Configure Hadoop:**

Edit `$HADOOP_HOME/etc/hadoop/core-site.xml`:
```xml
<configuration>
    <property>
        <name>fs.defaultFS</name>
        <value>hdfs://localhost:9000</value>
    </property>
    <property>
        <name>hadoop.tmp.dir</name>
        <value>/tmp/hadoop-${user.name}</value>
    </property>
</configuration>
```

Edit `$HADOOP_HOME/etc/hadoop/hdfs-site.xml`:
```xml
<configuration>
    <property>
        <name>dfs.replication</name>
        <value>1</value>
    </property>
    <property>
        <name>dfs.namenode.name.dir</name>
        <value>/tmp/hadoop-${user.name}/dfs/name</value>
    </property>
    <property>
        <name>dfs.datanode.data.dir</name>
        <value>/tmp/hadoop-${user.name}/dfs/data</value>
    </property>
</configuration>
```

**Initialize and Start HDFS:**
```bash
hdfs namenode -format
start-dfs.sh
jps  # Verify NameNode and DataNode are running
```

**Test HDFS:**
```bash
hdfs dfs -mkdir -p /bigdata/anomaly-detection
hdfs dfs -ls /
```

#### 1.3 Install Apache Spark

**Download Spark:**
```bash
wget https://archive.apache.org/dist/spark/spark-3.4.0/spark-3.4.0-bin-hadoop3.tgz
tar -xzf spark-3.4.0-bin-hadoop3.tgz
sudo mv spark-3.4.0-bin-hadoop3 /opt/spark
```

**Set Environment Variables:**
```bash
export SPARK_HOME=/opt/spark
export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3
```

**Configure Spark:**

Edit `$SPARK_HOME/conf/spark-env.sh`:
```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop
export SPARK_MASTER_HOST=localhost
export SPARK_WORKER_MEMORY=8g
export SPARK_WORKER_CORES=4
```

**Start Spark:**
```bash
start-master.sh
start-worker.sh spark://localhost:7077
```

**Test Spark:**
```bash
spark-submit --version
pyspark  # Test PySpark shell
```

#### 1.4 Setup Python Environment

**Create Virtual Environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

**Install Python Dependencies:**
```bash
pip install -r requirements.txt
```

**Verify PySpark:**
```python
import pyspark
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Test") \
    .master("local[*]") \
    .getOrCreate()

print(spark.version)
spark.stop()
```

---

### Option 2: Docker-Based Setup (Recommended for Development)

Best for: Quick setup, consistent environments, testing

#### 2.1 Docker Compose Setup

**Create `docker-compose.yml`:**
```yaml
version: '3.8'

services:
  namenode:
    image: bde2020/hadoop-namenode:3.3.4
    container_name: namenode
    ports:
      - "9870:9870"
      - "9000:9000"
    environment:
      - CLUSTER_NAME=test
    volumes:
      - namenode:/hadoop/dfs/name

  datanode:
    image: bde2020/hadoop-datanode:3.3.4
    container_name: datanode
    depends_on:
      - namenode
    ports:
      - "9864:9864"
    environment:
      SERVICE_PRECONDITION: namenode:9870
    volumes:
      - datanode:/hadoop/dfs/data

  spark-master:
    image: bitnami/spark:3.4.0
    container_name: spark-master
    environment:
      - SPARK_MODE=master
      - SPARK_RPC_AUTHENTICATION_ENABLED=no
      - SPARK_RPC_ENCRYPTION_ENABLED=no
      - SPARK_LOCAL_STORAGE_ENCRYPTION_ENABLED=no
      - SPARK_SSL_ENABLED=no
    ports:
      - "8080:8080"
      - "7077:7077"
    depends_on:
      - namenode

  spark-worker:
    image: bitnami/spark:3.4.0
    container_name: spark-worker
    environment:
      - SPARK_MODE=worker
      - SPARK_MASTER_URL=spark://spark-master:7077
      - SPARK_WORKER_MEMORY=2g
      - SPARK_WORKER_CORES=2
      - SPARK_RPC_AUTHENTICATION_ENABLED=no
      - SPARK_RPC_ENCRYPTION_ENABLED=no
      - SPARK_LOCAL_STORAGE_ENCRYPTION_ENABLED=no
      - SPARK_SSL_ENABLED=no
    depends_on:
      - spark-master

volumes:
  namenode:
  datanode:
```

**Start Services:**
```bash
docker-compose up -d
```

**Verify Services:**
- HDFS NameNode: http://localhost:9870
- Spark Master UI: http://localhost:8080

---

### Option 3: Cloud-Based Setup (Production)

Best for: Production deployments, large-scale processing

#### 3.1 AWS EMR Setup

**Create EMR Cluster:**
```bash
aws emr create-cluster \
    --name "Anomaly Detection Cluster" \
    --release-label emr-6.9.0 \
    --instance-type m5.xlarge \
    --instance-count 3 \
    --applications Name=Hadoop Name=Spark Name=JupyterEnterpriseGateway \
    --ec2-attributes KeyName=your-key-pair \
    --log-uri s3://your-bucket/emr-logs/
```

#### 3.2 Azure HDInsight Setup

**Create HDInsight Cluster:**
- Use Azure Portal or Azure CLI
- Select Spark 3.4.0 with HDFS
- Configure storage account

#### 3.3 Google Cloud Dataproc Setup

**Create Dataproc Cluster:**
```bash
gcloud dataproc clusters create anomaly-detection-cluster \
    --region=us-central1 \
    --zone=us-central1-a \
    --master-machine-type=n1-standard-4 \
    --num-workers=2 \
    --worker-machine-type=n1-standard-4 \
    --image-version=2.1-debian11 \
    --optional-components=JUPYTER
```

---

## 🐍 Python Environment Configuration

### Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Verify Installation

```python
# test_environment.py
import pyspark
import sklearn
import numpy as np
import pandas as pd

print(f"PySpark version: {pyspark.__version__}")
print(f"Scikit-learn version: {sklearn.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Environment Test") \
    .master("local[*]") \
    .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse") \
    .getOrCreate()

print(f"Spark version: {spark.version}")
print("Environment setup successful!")
spark.stop()
```

---

## 📁 Directory Structure Setup

Create the following directories in HDFS:

```bash
# HDFS Directory Structure
hdfs dfs -mkdir -p /bigdata/anomaly-detection/raw/batch
hdfs dfs -mkdir -p /bigdata/anomaly-detection/raw/streaming
hdfs dfs -mkdir -p /bigdata/anomaly-detection/staging
hdfs dfs -mkdir -p /bigdata/anomaly-detection/processed
hdfs dfs -mkdir -p /bigdata/anomaly-detection/results
hdfs dfs -mkdir -p /bigdata/anomaly-detection/models

# Verify
hdfs dfs -ls -R /bigdata/anomaly-detection
```

---

## ⚙️ Configuration Files

### Spark Configuration Template

**`config/spark-config/spark-defaults.conf`:**
```properties
spark.master                     spark://localhost:7077
spark.app.name                   AnomalyDetection
spark.executor.memory            8g
spark.executor.cores             4
spark.driver.memory              4g
spark.driver.cores               2
spark.executor.instances         2
spark.sql.shuffle.partitions     200
spark.default.parallelism        200
spark.serializer                 org.apache.spark.serializer.KryoSerializer
spark.sql.adaptive.enabled       true
spark.sql.adaptive.coalescePartitions.enabled true
spark.sql.files.maxPartitionBytes 128mb
spark.sql.files.openCostInBytes  4194304
spark.sql.broadcastTimeout       600
```

### Hadoop Configuration Template

**`config/hadoop-config/core-site.xml`:**
```xml
<?xml version="1.0"?>
<configuration>
    <property>
        <name>fs.defaultFS</name>
        <value>hdfs://namenode:9000</value>
    </property>
    <property>
        <name>hadoop.tmp.dir</name>
        <value>/tmp/hadoop-${user.name}</value>
    </property>
</configuration>
```

**`config/hadoop-config/hdfs-site.xml`:**
```xml
<?xml version="1.0"?>
<configuration>
    <property>
        <name>dfs.replication</name>
        <value>3</value>
    </property>
    <property>
        <name>dfs.namenode.name.dir</name>
        <value>/hadoop/dfs/name</value>
    </property>
    <property>
        <name>dfs.datanode.data.dir</name>
        <value>/hadoop/dfs/data</value>
    </property>
    <property>
        <name>dfs.blocksize</name>
        <value>134217728</value>
    </property>
</configuration>
```

### Model Configuration Template

**`config/model-config.yaml`:**
```yaml
model:
  name: anomaly_detector
  version: 1.0.0
  
  training:
    train_split: 0.70
    validation_split: 0.15
    test_split: 0.15
    random_seed: 42
    
  preprocessing:
    standardization: true
    log_transform_skew_threshold: 2.0
    pca_variance_explained: 0.95
    min_variance_threshold: 0.01
    
  models:
    isolation_forest:
      n_estimators: 100
      contamination: 0.1
      max_samples: 256
      random_state: 42
      
    one_class_svm:
      nu: 0.1
      kernel: rbf
      gamma: scale
      
    local_outlier_factor:
      n_neighbors: 20
      contamination: 0.1
      
  evaluation:
    metrics:
      - precision_recall_auc
      - f1_score
      - false_positive_rate
      - false_negative_rate
    threshold_optimization: true
    threshold_search_range: [0.1, 0.9]
    
  inference:
    batch_size: 10000
    output_format: parquet
```

---

## 🔍 Environment Verification

### Test Script: `src/utils/verify_environment.py`

```python
"""Environment verification script."""
import sys
from pyspark.sql import SparkSession

def verify_environment():
    """Verify all components are properly configured."""
    print("=" * 60)
    print("Environment Verification")
    print("=" * 60)
    
    # Test Python version
    print(f"\n✓ Python version: {sys.version}")
    
    # Test Spark
    try:
        spark = SparkSession.builder \
            .appName("Environment Verification") \
            .master("local[*]") \
            .getOrCreate()
        print(f"✓ Spark version: {spark.version}")
        
        # Test HDFS connection
        try:
            test_path = "hdfs://localhost:9000/test"
            spark.read.parquet(test_path).limit(1).count()
            print("✓ HDFS connection: OK")
        except Exception as e:
            print(f"⚠ HDFS connection: {e}")
        
        spark.stop()
    except Exception as e:
        print(f"✗ Spark initialization failed: {e}")
        return False
    
    # Test required libraries
    libraries = {
        'pyspark': 'pyspark',
        'sklearn': 'scikit-learn',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'yaml': 'pyyaml'
    }
    
    print("\n✓ Required libraries:")
    for module, package in libraries.items():
        try:
            __import__(module)
            print(f"  - {package}: OK")
        except ImportError:
            print(f"  - {package}: MISSING")
            return False
    
    print("\n" + "=" * 60)
    print("Environment verification completed successfully!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = verify_environment()
    sys.exit(0 if success else 1)
```

**Run verification:**
```bash
python src/utils/verify_environment.py
```

---

## 🚀 Quick Start Commands

### Start Services (Local)

```bash
# Start HDFS
start-dfs.sh

# Start Spark
start-master.sh
start-worker.sh spark://localhost:7077

# Verify
jps  # Should show NameNode, DataNode, Master, Worker
```

### Stop Services

```bash
# Stop Spark
stop-worker.sh
stop-master.sh

# Stop HDFS
stop-dfs.sh
```

---

## 📝 Next Steps

1. **Verify Installation**: Run `src/utils/verify_environment.py`
2. **Test HDFS**: Create test directories and upload sample data
3. **Test PySpark**: Run a simple Spark job to verify connectivity
4. **Generate Test Data**: Use data simulation scripts (see `Phase1-DataStrategy.md`)
5. **Run ETL Pipeline**: Test data loading and processing (Phase 2)

---

## 🐛 Troubleshooting

### Common Issues

1. **Java Not Found**
   - Set `JAVA_HOME` environment variable
   - Verify Java installation: `java -version`

2. **HDFS Connection Failed**
   - Check HDFS is running: `jps`
   - Verify core-site.xml configuration
   - Check firewall settings

3. **PySpark Import Error**
   - Verify `PYSPARK_PYTHON` is set correctly
   - Reinstall PySpark: `pip install pyspark`

4. **Permission Denied**
   - Check HDFS permissions: `hdfs dfs -ls /`
   - Format namenode if needed: `hdfs namenode -format`

5. **Spark Worker Not Connecting**
   - Verify master URL: `spark://localhost:7077`
   - Check spark-env.sh configuration
   - Review worker logs

---

## 📚 Additional Resources

- [Apache Hadoop Documentation](https://hadoop.apache.org/docs/)
- [Apache Spark Documentation](https://spark.apache.org/docs/)
- [PySpark API Reference](https://spark.apache.org/docs/latest/api/python/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)

