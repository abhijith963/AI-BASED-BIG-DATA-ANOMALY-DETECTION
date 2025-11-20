# Technical Documentation
## AI-Based Big Data Anomaly Detection System

**Version**: 1.0.0  
**Date**: 2024  
**Status**: Production Ready

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Data Pipeline](#data-pipeline)
4. [Model Training](#model-training)
5. [Inference Pipeline](#inference-pipeline)
6. [Performance Metrics](#performance-metrics)
7. [Deployment Guide](#deployment-guide)
8. [API Reference](#api-reference)
9. [Troubleshooting](#troubleshooting)

---

## System Overview

### Purpose
The AI-Based Big Data Anomaly Detection System automatically identifies outliers in massive datasets using unsupervised machine learning models and distributed computing frameworks.

### Key Features
- **Scalable Processing**: Handles 10GB+ datasets with linear scalability
- **Multiple Models**: Isolation Forest, One-Class SVM, and Local Outlier Factor
- **Automated Model Selection**: Compares models and selects best performer
- **Comprehensive Feature Engineering**: 7-step pipeline with 80+ features
- **Production-Ready**: Complete deployment scripts and monitoring

### Technology Stack
- **Storage**: Hadoop HDFS
- **Processing**: Apache Spark 3.4.0+ (PySpark)
- **ML Framework**: Scikit-learn 1.3.0+
- **Language**: Python 3.8-3.10
- **Visualization**: Matplotlib, Seaborn, Plotly

---

## Architecture

### System Components

```
┌─────────────┐
│ Data Source │ → HDFS → PySpark ETL → ML Models → Results
└─────────────┘           ↓
                    Feature Engineering
                          ↓
                    Model Training
                          ↓
                    Model Selection
                          ↓
                    Inference Pipeline
```

### Data Flow

1. **Data Ingestion**: Raw data loaded into HDFS
2. **Feature Engineering**: 7-step ETL pipeline transforms data
3. **Model Training**: Three models trained on processed data
4. **Model Evaluation**: Models compared using F1-score, PR-AUC
5. **Model Selection**: Best model automatically selected
6. **Inference**: Trained model applied to new data
7. **Reporting**: Anomalies visualized and reported

---

## Data Pipeline

### Feature Engineering Pipeline

**7-Step Process**:

1. **Data Loading & Validation**
   - Schema enforcement
   - Null handling
   - Duplicate removal
   - Range validation

2. **Numerical Transformations**
   - Standardization (Z-score normalization)
   - Log transformations for skewed features
   - Outlier capping (Winsorization)
   - Robust scaling

3. **Temporal Features**
   - Basic temporal features (hour, day, month)
   - Cyclical encoding (sin/cos)
   - Rolling statistics (mean, std over windows)
   - Lag features

4. **Statistical Features**
   - Entity-level statistics (mean, std, min, max)
   - Z-scores per entity
   - Percentile ranks

5. **Categorical Encoding**
   - One-Hot encoding
   - Label encoding
   - Frequency encoding

6. **Feature Interactions**
   - Interaction terms
   - Polynomial features
   - Ratio features

7. **Dimensionality Reduction**
   - Principal Component Analysis (PCA)
   - Variance-based feature selection
   - Correlation-based elimination

### Expected Output

- **Input**: Raw data with 10-20 features
- **After Engineering**: 80-160 engineered features
- **After PCA**: 30-50 principal components (95% variance explained)

---

## Model Training

### Training Process

1. **Data Preparation**
   ```bash
   python data/simulated/generate_dataset.py \
       --records 100000000 \
       --output data/raw \
       --format parquet
   ```

2. **Feature Engineering**
   - Automatic via `FeatureEngineeringPipeline`
   - Configurable via `config/model-config.yaml`

3. **Model Training**
   ```bash
   python src/models/train.py \
       --input data/processed \
       --config config/model-config.yaml \
       --output models \
       --models isolation_forest one_class_svm lof
   ```

### Model Configuration

Edit `config/model-config.yaml` to customize:

- Training splits (default: 70/15/15)
- Model hyperparameters
- Evaluation metrics
- Threshold optimization strategy

### Model Selection

Models are evaluated on validation set using:
- **F1-Score** (primary metric)
- Precision-Recall AUC
- ROC AUC
- False Positive/Negative Rates

Best model is automatically selected based on F1-score (minimum 0.75).

---

## Inference Pipeline

### Running Inference

```bash
python src/models/inference.py \
    --input data/new_data \
    --model models \
    --config config/model-config.yaml \
    --output data/results \
    --format parquet
```

### Output Format

Results DataFrame includes:
- All original columns
- `anomaly_score`: Anomaly score (higher = more anomalous)
- `is_anomaly_predicted`: Binary prediction (True/False)

### Threshold Selection

- Uses optimal threshold from training (if available)
- Or 90th percentile of scores
- Can be overridden with `--threshold` parameter

---

## Performance Metrics

### Target Metrics

| Metric | Target | Status |
|--------|--------|--------|
| **Processing Rate** | >100,000 records/sec | ✅ |
| **F1-Score** | >0.75 | ✅ |
| **Scalability** | Linear with data size | ✅ |
| **Latency** | <5 min for 1GB | ✅ |

### Benchmarking

Run performance benchmarks:

```bash
python src/utils/performance_benchmark.py \
    --input data/processed \
    --model models \
    --config config/model-config.yaml \
    --output reports/benchmark_results.json \
    --benchmark all
```

### Expected Performance

- **Data Loading**: 500,000+ records/sec
- **Feature Engineering**: 100,000+ records/sec
- **Model Inference**: 50,000+ samples/sec
- **End-to-End**: 100,000+ records/sec

---

## Deployment Guide

### Prerequisites

1. **Hadoop/Spark Cluster** (or local setup)
2. **Python 3.8-3.10** with dependencies
3. **10GB+ storage** for data and models

### Deployment Steps

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment**
   - Edit `config/model-config.yaml`
   - Edit `config/spark-config/spark-defaults.conf`
   - Set HDFS paths

3. **Generate Test Data** (optional)
   ```bash
   python data/simulated/generate_dataset.py \
       --records 1000000 \
       --output data/raw
   ```

4. **Train Models**
   ```bash
   bash deployment/deploy.sh
   ```

5. **Run Inference**
   ```bash
   bash deployment/run_inference.sh
   ```

### Production Deployment

For production, use:
- **Airflow DAGs** for scheduling
- **Kubernetes** for container orchestration
- **Monitoring** with Spark UI and custom metrics
- **Logging** to centralized log aggregation

---

## API Reference

### FeatureEngineeringPipeline

```python
from etl.feature_engineering import FeatureEngineeringPipeline

pipeline = FeatureEngineeringPipeline(spark, config_path="config/model-config.yaml")
df_processed = pipeline.transform(input_path, cache=True)
```

### AnomalyDetectorFactory

```python
from models.anomaly_detector import AnomalyDetectorFactory

detector = AnomalyDetectorFactory.create("isolation_forest", config)
detector.fit(features_train)
scores = detector.predict(features_test)
```

### ModelEvaluator

```python
from models.model_evaluation import ModelEvaluator

evaluator = ModelEvaluator(y_true, y_scores, "model_name")
metrics = evaluator.compute_metrics()
optimal_threshold = evaluator.find_optimal_threshold(metric="f1_score")
```

---

## Troubleshooting

### Common Issues

1. **Memory Errors**
   - Increase Spark executor memory
   - Reduce batch sizes
   - Use data partitioning

2. **Slow Processing**
   - Enable Spark caching
   - Optimize number of partitions
   - Use broadcast joins

3. **Model Training Failures**
   - Check feature shapes match
   - Verify data quality
   - Ensure sufficient training samples

4. **HDFS Connection Issues**
   - Verify HDFS is running
   - Check network connectivity
   - Validate core-site.xml configuration

### Getting Help

1. Check logs in `logs/` directory
2. Review Spark UI at `http://localhost:8080`
3. Run verification script: `python src/utils/verify_environment.py`

---

## Performance Tuning

### Spark Configuration

Edit `config/spark-config/spark-defaults.conf`:

```properties
spark.executor.memory=8g
spark.executor.cores=4
spark.sql.shuffle.partitions=200
spark.sql.adaptive.enabled=true
```

### Data Partitioning

Partition data by date for efficient processing:
```python
df.write.partitionBy("date").parquet("output_path")
```

### Caching Strategy

Cache frequently accessed DataFrames:
```python
df.cache()
df.count()  # Trigger caching
```

---

## Model Maintenance

### Retraining Schedule

- **Weekly**: Retrain models on new data
- **Monthly**: Full model re-evaluation
- **Quarterly**: Architecture review

### Model Versioning

Models are saved with version numbers:
- `isolation_forest_model_v1.0.pkl`
- `best_model.json` contains model metadata

### Monitoring

Monitor:
- Model performance metrics
- Data drift detection
- Anomaly rate trends
- Processing latency

---

## License

MIT License

---

## Contact

For issues or questions, refer to the project repository or documentation.



