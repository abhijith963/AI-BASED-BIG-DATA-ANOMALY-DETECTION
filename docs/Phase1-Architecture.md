# Phase 1: System Architecture Design

## 🏗️ System Architecture Overview

This document describes the comprehensive system architecture for the AI-Based Big Data Anomaly Detection System. The system is designed to handle large-scale data processing using distributed computing frameworks and advanced machine learning models.

## 📊 System Architecture Diagram

### High-Level Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        AI-BASED BIG DATA ANOMALY DETECTION SYSTEM            │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐
│  DATA SOURCES   │
│                 │
│  • Batch Files  │
│  • Real-time    │
│    Streams      │
│  • Database     │
│    Exports      │
│  • Simulated    │
│    Datasets     │
└────────┬────────┘
         │
         │ Data Ingestion
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DATA INGESTION LAYER                               │
│                                                                              │
│  • Apache NiFi / Kafka Connect                                              │
│  • Data Validation & Schema Enforcement                                     │
│  • Format Conversion (CSV, JSON, Parquet)                                   │
│  • Initial Data Quality Checks                                              │
└──────────────────────┬───────────────────────────────────────────────────────┘
                       │
                       │ Validated Data Streams
                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        HDFS (Hadoop Distributed File System)                 │
│                                                                              │
│  Directory Structure:                                                       │
│  /bigdata/anomaly-detection/                                                │
│    ├── raw/                    # Raw ingested data                          │
│    │   ├── batch/              # Batch uploads                             │
│    │   ├── streaming/          # Streaming data                            │
│    │   └── archive/            # Historical archives                       │
│    ├── staging/                # Intermediate processing data               │
│    ├── processed/              # Cleaned and validated data                │
│    └── results/                # Anomaly detection results                 │
│                                                                              │
│  Storage Strategy:                                                           │
│  • Partitioned by date/hour for efficient querying                          │
│  • Parquet format for columnar storage and compression                      │
│  • Replication factor: 3 (configurable)                                     │
└──────────────────────┬───────────────────────────────────────────────────────┘
                       │
                       │ Data Loading via PySpark
                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      PYSPARK ETL PIPELINE                                    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 1: Data Loading & Validation                                 │   │
│  │  • Read from HDFS (parquet/csv/json)                               │   │
│  │  • Schema validation and enforcement                               │   │
│  │  • Data quality checks (nulls, duplicates, ranges)                 │   │
│  │  • Partition discovery and metadata extraction                     │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                           │                                                  │
│                           ▼                                                  │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 2: Feature Engineering                                       │   │
│  │  • Numerical standardization (Z-score normalization)               │   │
│  │  • Log transformations for skewed distributions                    │   │
│  │  • Temporal feature extraction (hour, day, month, seasonality)     │   │
│  │  • Statistical aggregations (rolling means, std dev)               │   │
│  │  • Categorical encoding (One-Hot, Label Encoding)                  │   │
│  │  • Feature interaction and polynomial features                     │   │
│  │  • Window-based aggregations (time windows)                        │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                           │                                                  │
│                           ▼                                                  │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 3: Dimensionality Reduction                                  │   │
│  │  • Principal Component Analysis (PCA) using Spark MLlib            │   │
│  │  • Feature selection based on variance/importance                  │   │
│  │  • Correlation-based feature elimination                           │   │
│  │  • Output: Reduced feature vector for ML models                    │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                           │                                                  │
│                           ▼                                                  │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │  STEP 4: Data Splitting & Caching                                  │   │
│  │  • Train/Validation/Test split (70/15/15)                          │   │
│  │  • Data caching for iterative model training                       │   │
│  │  • Balanced sampling for anomaly class representation              │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                           │                                                  │
│                           ▼                                                  │
│  ┌────────────────────────────────────────────────────────────────────┐   │
│  │  OUTPUT: Prepared DataFrame with engineered features               │   │
│  │  • Optimized for distributed processing                            │   │
│  │  • Partitioned by processing window                                │   │
│  │  • Schema: [features: Vector, metadata: Struct]                    │   │
│  └────────────────────────────────────────────────────────────────────┘   │
└──────────────────────┬───────────────────────────────────────────────────────┘
                       │
                       │ Engineered Features
                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MACHINE LEARNING MODEL TRAINING LAYER                     │
│                                                                              │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────┐ │
│  │  MODEL 1:            │  │  MODEL 2:            │  │  MODEL 3:        │ │
│  │  Isolation Forest    │  │  One-Class SVM       │  │  Local Outlier   │ │
│  │                      │  │                      │  │  Factor (LOF)    │ │
│  │  • Scikit-learn      │  │  • Scikit-learn      │  │  • Scikit-learn  │ │
│  │  • Distributed       │  │  • Distributed       │  │  • Distributed   │ │
│  │    training          │  │    training          │  │    training      │ │
│  └──────────┬───────────┘  └──────────┬───────────┘  └────────┬─────────┘ │
│             │                         │                       │           │
│             └─────────────────────────┼───────────────────────┘           │
│                                       │                                     │
│                                       ▼                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                    MODEL EVALUATION & SELECTION                      │  │
│  │                                                                      │  │
│  │  Metrics:                                                            │  │
│  │  • Precision-Recall AUC                                              │  │
│  │  • F1-Score (with optimal threshold)                                 │  │
│  │  • ROC-AUC (if labels available)                                     │  │
│  │  • False Positive Rate (FPR)                                         │  │
│  │  • False Negative Rate (FNR)                                         │  │
│  │                                                                      │  │
│  │  Threshold Optimization:                                             │  │
│  │  • Grid search for optimal anomaly score threshold                   │  │
│  │  • Cost-based threshold selection (FP vs FN tradeoff)                │  │
│  │                                                                      │  │
│  │  Output: Best performing model + optimal threshold                   │  │
│  └───────────────────────────────┬─────────────────────────────────────┘  │
└───────────────────────────────────┼─────────────────────────────────────────┘
                                    │
                                    │ Selected Model + Threshold
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          MODEL INFERENCE PIPELINE                            │
│                                                                              │
│  • Load trained model from model registry                                   │
│  • Apply feature engineering transformations                                │
│  • Generate anomaly scores for each record                                  │
│  • Apply threshold to classify anomalies                                    │
│  • Confidence scoring and ranking                                           │
└──────────────────────┬───────────────────────────────────────────────────────┘
                       │
                       │ Anomaly Scores + Classifications
                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          RESULTS STORAGE & REPORTING                         │
│                                                                              │
│  ┌─────────────────────────┐  ┌─────────────────────────┐                  │
│  │  HDFS Results Storage   │  │  Real-time Alerting     │                  │
│  │  • Parquet format       │  │  • Kafka topics         │                  │
│  │  • Partitioned by date  │  │  • Email notifications  │                  │
│  │  • Queryable via Spark  │  │  • Dashboard updates    │                  │
│  └─────────────────────────┘  └─────────────────────────┘                  │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                    ANOMALY VISUALIZATION MODULE                      │  │
│  │                                                                      │  │
│  │  • Matplotlib/Seaborn plots for anomaly distribution                │  │
│  │  • Time-series plots showing anomaly occurrences                    │  │
│  │  • Feature importance visualization                                 │  │
│  │  • Interactive dashboards (Plotly)                                  │  │
│  │  • Anomaly severity heatmaps                                        │  │
│  │  • Exportable reports (PDF/HTML)                                    │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 🔄 Processing Modes

### 1. **Batch Processing Mode**
- **Trigger**: Scheduled (daily/hourly) or on-demand
- **Data Volume**: Full dataset or recent partitions
- **Use Case**: Historical analysis, model retraining, comprehensive anomaly reports
- **Execution**: PySpark batch jobs via Spark Submit

### 2. **Streaming Processing Mode** (Future Enhancement)
- **Trigger**: Real-time data ingestion
- **Data Volume**: Micro-batches (e.g., 1-minute windows)
- **Use Case**: Real-time anomaly detection and alerting
- **Execution**: Spark Structured Streaming

## 🏭 Component Details

### HDFS Storage Layer
- **Purpose**: Distributed, fault-tolerant storage for Big Data
- **Format**: Parquet (columnar, compressed)
- **Partitioning**: By date/hour for efficient querying
- **Replication**: 3x (configurable for fault tolerance)

### PySpark ETL Pipeline
- **Framework**: Apache Spark 3.4+ with PySpark API
- **Execution Mode**: Distributed processing across cluster
- **Optimization**: 
  - Broadcast joins for small lookup tables
  - Caching frequently accessed DataFrames
  - Partition pruning for efficient reads
  - Predicate pushdown for data filtering

### ML Model Training
- **Approach**: Ensemble of unsupervised models
- **Distribution**: Training on distributed Spark DataFrames (collected to driver for model training)
- **Model Persistence**: Save trained models to HDFS or shared storage
- **Versioning**: Model versioning system for tracking and rollback

### Model Inference
- **Execution**: Batch inference using PySpark UDFs or distributed model application
- **Scalability**: Parallel scoring across partitions
- **Threshold Application**: Configurable anomaly score threshold

## 🔐 Security & Access Control

- **HDFS Permissions**: Role-based access control (RBAC)
- **Spark Security**: Kerberos authentication (production)
- **Data Encryption**: At-rest encryption in HDFS, in-transit encryption (TLS)
- **Audit Logging**: All operations logged for compliance

## 📈 Scalability Considerations

### Horizontal Scaling
- **HDFS**: Add DataNodes for storage scaling
- **Spark**: Add Worker nodes for compute scaling
- **Linear Scaling**: Processing time scales linearly with data size

### Performance Targets
- **Processing Rate**: >100,000 records/second
- **Latency**: <5 minutes for 1GB batch processing
- **Throughput**: Handle 10GB+ datasets efficiently

## 🔄 Orchestration & Workflow (Production)

```
Apache Airflow DAG:
  ├── Data Ingestion Task
  ├── ETL Pipeline Task
  ├── Model Training Task (weekly)
  ├── Model Inference Task (daily/hourly)
  ├── Results Reporting Task
  └── Model Performance Monitoring Task
```

## 🛠️ Technology Stack Summary

| Component | Technology |
|-----------|-----------|
| **Storage** | Hadoop HDFS |
| **Processing** | Apache Spark (PySpark) |
| **ML Framework** | Scikit-learn |
| **Languages** | Python 3.8-3.10 |
| **Orchestration** | Apache Airflow (production) |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Configuration** | YAML, Environment Variables |

## 📋 Next Steps

1. **Environment Setup**: Provision Hadoop/Spark cluster (see `Phase1-EnvironmentSetup.md`)
2. **Data Strategy**: Generate simulated dataset (see `Phase1-DataStrategy.md`)
3. **Feature Engineering**: Implement ETL pipeline (see `Phase1-FeatureEngineering.md`)
4. **Model Development**: Implement and evaluate models (Phase 2)

