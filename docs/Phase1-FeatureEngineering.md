# Phase 1: Feature Engineering Plan for PySpark ETL Process

## 🎯 Overview

This document outlines the comprehensive feature engineering strategy for the PySpark ETL pipeline. Feature engineering is critical for effective anomaly detection as it transforms raw data into meaningful representations that ML models can use to identify outliers.

## 📊 Feature Engineering Pipeline Architecture

```
Raw Data (HDFS)
    ↓
┌──────────────────────────────────────┐
│  STEP 1: Data Loading & Validation   │
│  • Schema enforcement                │
│  • Data quality checks               │
│  • Null handling strategy            │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 2: Numerical Feature           │
│  Transformations                      │
│  • Standardization                   │
│  • Normalization                     │
│  • Log transforms                    │
│  • Outlier capping                   │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 3: Temporal Feature            │
│  Extraction                           │
│  • Time-based features               │
│  • Seasonality indicators            │
│  • Time windows                      │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 4: Statistical Feature         │
│  Engineering                          │
│  • Rolling statistics                │
│  • Aggregations                      │
│  • Distribution features             │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 5: Categorical Feature         │
│  Encoding                             │
│  • One-Hot Encoding                  │
│  • Label Encoding                     │
│  • Target Encoding (if applicable)   │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 6: Feature Interaction &       │
│  Polynomial Features                  │
│  • Interaction terms                 │
│  • Polynomial features               │
│  • Ratio features                    │
└──────────────┬───────────────────────┘
               ↓
┌──────────────────────────────────────┐
│  STEP 7: Dimensionality Reduction    │
│  • PCA (Principal Component          │
│    Analysis)                         │
│  • Feature selection                 │
│  • Variance filtering                │
└──────────────┬───────────────────────┘
               ↓
Engineered Feature Vector (VectorUDT)
```

## 🔧 Detailed Feature Engineering Steps

### STEP 1: Data Loading & Validation

**Objective**: Load raw data from HDFS and ensure data quality.

#### PySpark Implementation Strategy:
```python
# Pseudo-code structure
df_raw = spark.read.parquet("hdfs://.../raw/")

# Schema validation
expected_schema = define_schema()
df_validated = df_raw.withColumn("validation_status", 
    validate_schema_udf(struct("*")))

# Data quality checks
df_quality = df_validated.filter(
    col("null_count") < threshold &
    col("duplicate_check") == True
)
```

#### Key Operations:
- **Schema Enforcement**: Define strict schema to catch type mismatches early
- **Null Value Detection**: Identify columns with high null percentages
- **Duplicate Detection**: Remove or flag duplicate records
- **Range Validation**: Check numerical values are within expected ranges
- **Data Type Conversion**: Ensure proper data types (string, numeric, timestamp)

#### Output Schema:
- All original columns + validation metadata columns
- Quality score per record

---

### STEP 2: Numerical Feature Transformations

**Objective**: Normalize and transform numerical features for better ML model performance.

#### 2.1 Standardization (Z-score Normalization)

**Formula**: `z = (x - μ) / σ`

**PySpark Implementation**:
```python
from pyspark.ml.feature import StandardScaler, VectorAssembler

# Assemble numerical features into a vector
assembler = VectorAssembler(
    inputCols=numerical_cols,
    outputCol="numerical_features"
)

# Apply StandardScaler
scaler = StandardScaler(
    inputCol="numerical_features",
    outputCol="scaled_features",
    withMean=True,
    withStd=True
)
```

**Columns Affected**: All numerical columns
**Use Case**: Features with different scales (e.g., revenue vs. transaction count)

---

#### 2.2 Log Transformation

**Formula**: `log(x + 1)` or `log10(x + 1)`

**PySpark Implementation**:
```python
from pyspark.sql.functions import log, log10, col

# Apply log transform to highly skewed features
df_log = df.withColumn("feature_log", log(col("feature") + 1))
```

**Columns Affected**: Highly skewed numerical features (identified by skewness > 2)
**Use Case**: Revenue, counts, ratios with exponential distributions

---

#### 2.3 Robust Scaling (Optional)

**Formula**: `(x - median) / IQR`

**Use Case**: Features with outliers that shouldn't be removed
**PySpark Implementation**: Custom UDF using Spark's percentile_approx function

---

#### 2.4 Outlier Capping (Winsorization)

**Strategy**: Cap extreme values at 1st and 99th percentiles

**PySpark Implementation**:
```python
from pyspark.sql.functions import when, col

# Calculate percentiles
p1 = df.approxQuantile("feature", [0.01, 0.99], 0.0)

# Cap values
df_capped = df.withColumn("feature_capped",
    when(col("feature") < p1[0], p1[0])
    .when(col("feature") > p1[1], p1[1])
    .otherwise(col("feature"))
)
```

---

### STEP 3: Temporal Feature Extraction

**Objective**: Extract time-based patterns that may indicate anomalies.

#### 3.1 Basic Temporal Features

**PySpark Implementation**:
```python
from pyspark.sql.functions import (
    hour, dayofmonth, dayofweek, month, 
    quarter, year, weekofyear
)

df_temporal = df.withColumn("hour_of_day", hour("timestamp")) \
    .withColumn("day_of_month", dayofmonth("timestamp")) \
    .withColumn("day_of_week", dayofweek("timestamp")) \
    .withColumn("month", month("timestamp")) \
    .withColumn("quarter", quarter("timestamp")) \
    .withColumn("year", year("timestamp")) \
    .withColumn("week_of_year", weekofyear("timestamp"))
```

**Features Created**:
- `hour_of_day`: 0-23
- `day_of_month`: 1-31
- `day_of_week`: 1-7 (Sunday=1)
- `month`: 1-12
- `quarter`: 1-4
- `year`: YYYY
- `week_of_year`: 1-52

---

#### 3.2 Cyclical Encoding

**Purpose**: Encode cyclical features (hour, day, month) as sine/cosine for better ML representation

**Formula**: 
- `sin(2π * value / max_value)`
- `cos(2π * value / max_value)`

**PySpark Implementation**:
```python
from pyspark.sql.functions import sin, cos, pi

# Hour cyclical encoding
df_cyclic = df_temporal.withColumn("hour_sin", 
    sin(2 * pi * col("hour_of_day") / 24)) \
    .withColumn("hour_cos", 
    cos(2 * pi * col("hour_of_day") / 24))

# Day of week cyclical encoding
df_cyclic = df_cyclic.withColumn("dow_sin", 
    sin(2 * pi * col("day_of_week") / 7)) \
    .withColumn("dow_cos", 
    cos(2 * pi * col("day_of_week") / 7))
```

---

#### 3.3 Time-Based Aggregations

**Window Functions for Rolling Statistics**:

```python
from pyspark.sql.window import Window
from pyspark.sql.functions import avg, stddev, min, max

# Define time-based window (e.g., last 24 hours)
windowSpec = Window.partitionBy("entity_id") \
    .orderBy("timestamp") \
    .rowsBetween(-24, 0)  # Last 24 rows (adjust for actual time)

# Rolling statistics
df_windowed = df_cyclic.withColumn("rolling_mean_24h", 
    avg("value").over(windowSpec)) \
    .withColumn("rolling_std_24h", 
    stddev("value").over(windowSpec)) \
    .withColumn("rolling_min_24h", 
    min("value").over(windowSpec)) \
    .withColumn("rolling_max_24h", 
    max("value").over(windowSpec))
```

**Features Created**:
- Rolling mean, std dev, min, max over various time windows
- Comparison features: current value vs. rolling mean/std

---

#### 3.4 Lag Features

**Purpose**: Compare current value with historical values

```python
from pyspark.sql.functions import lag

windowLag = Window.partitionBy("entity_id") \
    .orderBy("timestamp")

df_lag = df_windowed.withColumn("value_lag_1", 
    lag("value", 1).over(windowLag)) \
    .withColumn("value_lag_7", 
    lag("value", 7).over(windowLag)) \
    .withColumn("pct_change_lag1", 
    (col("value") - col("value_lag_1")) / col("value_lag_1") * 100)
```

---

### STEP 4: Statistical Feature Engineering

#### 4.1 Distribution-Based Features

**PySpark Implementation**:
```python
from pyspark.sql.functions import skewness, kurtosis

# Skewness and kurtosis per entity
df_stats = df_lag.groupBy("entity_id") \
    .agg(
        skewness("value").alias("value_skewness"),
        kurtosis("value").alias("value_kurtosis"),
        avg("value").alias("entity_mean"),
        stddev("value").alias("entity_std")
    )

# Join back to main dataframe
df_with_stats = df_lag.join(df_stats, on="entity_id", how="left")
```

#### 4.2 Z-score per Entity

**Purpose**: Compare each record to its entity's distribution

```python
df_with_stats = df_with_stats.withColumn("z_score_entity",
    (col("value") - col("entity_mean")) / col("entity_std"))
```

#### 4.3 Percentile Ranks

```python
from pyspark.sql.functions import percent_rank

windowPercent = Window.partitionBy("entity_id") \
    .orderBy("value")

df_percentile = df_with_stats.withColumn("value_percentile_rank",
    percent_rank().over(windowPercent))
```

---

### STEP 5: Categorical Feature Encoding

#### 5.1 One-Hot Encoding

**PySpark Implementation**:
```python
from pyspark.ml.feature import OneHotEncoder, StringIndexer

# StringIndexer: Convert categories to indices
indexer = StringIndexer(
    inputCol="category",
    outputCol="category_index"
)

# OneHotEncoder: Convert indices to binary vectors
encoder = OneHotEncoder(
    inputCols=["category_index"],
    outputCols=["category_onehot"],
    dropLast=True  # Avoid multicollinearity
)
```

#### 5.2 Label Encoding (for tree-based models)

```python
from pyspark.ml.feature import StringIndexer

indexer = StringIndexer(
    inputCol="category",
    outputCol="category_encoded"
)
```

#### 5.3 Frequency Encoding

**Purpose**: Encode categories by their frequency in the dataset

```python
# Calculate frequency
freq_df = df.groupBy("category") \
    .count() \
    .withColumnRenamed("count", "category_frequency")

# Join back
df_freq_encoded = df.join(freq_df, on="category", how="left")
```

---

### STEP 6: Feature Interaction & Polynomial Features

#### 6.1 Interaction Features

**Purpose**: Capture relationships between features

```python
from pyspark.sql.functions import col

df_interactions = df_with_stats \
    .withColumn("value_times_rolling_mean", 
        col("value") * col("rolling_mean_24h")) \
    .withColumn("value_div_entity_std", 
        col("value") / col("entity_std")) \
    .withColumn("hour_times_value", 
        col("hour_of_day") * col("value"))
```

#### 6.2 Polynomial Features

**Purpose**: Capture non-linear relationships

```python
df_polynomial = df_interactions \
    .withColumn("value_squared", col("value") ** 2) \
    .withColumn("value_cubed", col("value") ** 3) \
    .withColumn("sqrt_value", sqrt(col("value")))
```

#### 6.3 Ratio Features

```python
df_ratios = df_polynomial \
    .withColumn("value_to_mean_ratio", 
        col("value") / col("entity_mean")) \
    .withColumn("rolling_std_to_entity_std_ratio",
        col("rolling_std_24h") / col("entity_std"))
```

---

### STEP 7: Dimensionality Reduction (PCA)

**Objective**: Reduce feature space while preserving variance, improving model performance and interpretability.

#### 7.1 Principal Component Analysis (PCA)

**PySpark Implementation**:
```python
from pyspark.ml.feature import PCA, VectorAssembler

# Assemble all numerical features
feature_cols = [all engineered numerical features]
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="feature_vector",
    handleInvalid="skip"
)

# Apply PCA
pca = PCA(
    inputCol="feature_vector",
    outputCol="pca_features",
    k=50  # Number of principal components (variance explained > 0.95)
)

# Fit and transform
pca_model = pca.fit(assembled_df)
df_pca = pca_model.transform(assembled_df)
```

#### 7.2 Variance-Based Feature Selection

**Purpose**: Remove low-variance features that don't contribute information

```python
from pyspark.ml.feature import VarianceThresholdSelector

selector = VarianceThresholdSelector(
    inputCol="feature_vector",
    outputCol="selected_features",
    varianceThreshold=0.01  # Remove features with variance < 0.01
)
```

#### 7.3 Correlation-Based Feature Elimination

**Purpose**: Remove highly correlated features (redundancy)

```python
# Custom function to calculate correlation matrix and remove highly correlated features
# (correlation > 0.95)
```

---

## 📋 Feature Engineering Checklist

### Pre-Processing
- [ ] Schema validation and enforcement
- [ ] Null value handling strategy defined
- [ ] Data type conversions completed
- [ ] Duplicate detection and removal

### Numerical Transformations
- [ ] Standardization applied to all numerical features
- [ ] Log transformation for skewed features (skewness > 2)
- [ ] Outlier capping (Winsorization) applied
- [ ] Robust scaling (if needed)

### Temporal Features
- [ ] Basic temporal features extracted (hour, day, month, etc.)
- [ ] Cyclical encoding applied (sin/cos)
- [ ] Rolling statistics computed (multiple window sizes)
- [ ] Lag features created (lag 1, 7, 30)

### Statistical Features
- [ ] Entity-level statistics (mean, std, skewness, kurtosis)
- [ ] Z-scores per entity calculated
- [ ] Percentile ranks computed
- [ ] Distribution-based features extracted

### Categorical Encoding
- [ ] One-Hot encoding for low-cardinality categories
- [ ] Label encoding for tree-based models
- [ ] Frequency encoding for high-cardinality categories

### Feature Interactions
- [ ] Interaction terms created (multiplication, division)
- [ ] Polynomial features generated (squared, cubed)
- [ ] Ratio features computed

### Dimensionality Reduction
- [ ] PCA applied (variance explained > 0.95)
- [ ] Low-variance features removed
- [ ] Highly correlated features eliminated

### Final Output
- [ ] All features assembled into VectorUDT format
- [ ] Feature names and indices mapped
- [ ] Features cached for model training
- [ ] Feature importance tracking enabled

---

## 🎯 Feature Selection Criteria

After engineering, features will be selected based on:

1. **Variance**: Retain features with variance > threshold
2. **Correlation**: Remove highly correlated features (> 0.95)
3. **Feature Importance**: Use model-based feature importance (if applicable)
4. **Domain Knowledge**: Retain domain-relevant features
5. **Computational Cost**: Balance between feature count and processing time

---

## 📊 Expected Feature Counts

| Feature Category | Estimated Count | Notes |
|-----------------|----------------|-------|
| **Raw Features** | 10-20 | Original dataset columns |
| **Numerical Transforms** | 10-20 | Standardized, log-transformed, etc. |
| **Temporal Features** | 15-25 | Hour, day, cyclical, lags, rolling stats |
| **Statistical Features** | 10-15 | Entity-level stats, z-scores, percentiles |
| **Categorical Encoded** | 20-50 | One-hot encoded categories |
| **Interactions/Polynomial** | 15-30 | Interaction terms, ratios |
| **Total Before PCA** | 80-160 | Raw engineered features |
| **After PCA** | 30-50 | Principal components (95% variance) |

---

## 🔧 PySpark Performance Optimizations

### Caching Strategy
```python
# Cache intermediate DataFrames that are reused
df_engineered.cache()
df_engineered.count()  # Trigger caching
```

### Partitioning
```python
# Repartition for optimal parallel processing
df_repartitioned = df.repartition(num_cores * 2, "entity_id")
```

### Broadcast Variables
```python
# Broadcast small lookup tables
lookup_df = spark.createDataFrame(lookup_data)
broadcast_lookup = broadcast(lookup_df)
df_joined = df.join(broadcast_lookup, on="key")
```

---

## 📝 Implementation Notes

1. **Reusable Pipeline**: All transformations wrapped in Spark ML Pipeline for reusability
2. **Parameter Tuning**: Feature engineering parameters configurable via YAML
3. **Feature Versioning**: Track feature engineering versions for model reproducibility
4. **Monitoring**: Log feature distributions and statistics for drift detection
5. **Incremental Processing**: Support incremental feature updates for streaming data

---

## 🚀 Next Steps

1. Implement Step 1-7 in PySpark code (see `src/etl/feature_engineering.py`)
2. Create configuration YAML for feature engineering parameters
3. Unit test each transformation step
4. Validate feature distributions and correlations
5. Document feature definitions and business meanings

