# Phase 1: Data Strategy & Dataset Simulation Plan

## 🎯 Overview

This document outlines the comprehensive data strategy for the AI-Based Big Data Anomaly Detection System. The strategy includes data schema definitions, dataset simulation methodology, and anomaly injection strategies to create a realistic 10GB+ dataset for training and testing.

## 📊 Data Requirements

### Dataset Scale
- **Minimum Size**: 10GB (raw data)
- **Record Count**: ~100-500 million records (depending on schema)
- **Time Range**: 1-2 years of historical data
- **Update Frequency**: Daily batches + real-time streaming (future)

### Data Characteristics
- **Format**: Parquet (optimized for Spark)
- **Storage**: HDFS distributed storage
- **Partitioning**: By date/hour for efficient querying
- **Compression**: Snappy compression

---

## 🏗️ Data Schema Design

### Core Schema: Financial Transaction Anomaly Detection

**Use Case**: Detecting anomalous transactions in a financial services platform (realistic, diverse anomaly types)

#### Schema Version 1.0

```python
{
    # Primary Keys & Identifiers
    "transaction_id": "string",           # Unique transaction ID
    "customer_id": "string",              # Customer identifier
    "merchant_id": "string",              # Merchant identifier
    "account_id": "string",               # Account identifier
    
    # Timestamp
    "timestamp": "timestamp",             # Transaction timestamp (UTC)
    "date": "date",                       # Date partition key
    
    # Transaction Details
    "transaction_type": "string",         # Categorical: purchase, withdrawal, deposit, transfer
    "payment_method": "string",           # Categorical: credit_card, debit_card, cash, wire_transfer
    "currency": "string",                 # Categorical: USD, EUR, GBP, JPY, etc.
    "amount": "double",                   # Transaction amount (primary feature)
    "amount_usd": "double",               # Normalized amount in USD
    
    # Location Features
    "country_code": "string",             # ISO country code
    "city": "string",                     # City name
    "latitude": "double",                 # Geographic latitude
    "longitude": "double",                # Geographic longitude
    "ip_address": "string",               # IP address (anonymized)
    
    # Customer Features
    "customer_age": "integer",            # Customer age
    "customer_segment": "string",         # Categorical: retail, premium, enterprise
    "customer_lifetime_value": "double",  # Total lifetime value
    "account_age_days": "integer",        # Account age in days
    
    # Behavioral Features
    "hour_of_day": "integer",             # Hour (0-23)
    "day_of_week": "integer",             # Day of week (1-7)
    "month": "integer",                   # Month (1-12)
    "is_weekend": "boolean",              # Weekend flag
    "days_since_last_transaction": "integer",  # Days since customer's last transaction
    
    # Transaction Context
    "merchant_category": "string",        # Merchant category code (MCC)
    "device_type": "string",              # Categorical: mobile, desktop, tablet, ATM
    "channel": "string",                  # Categorical: online, in_store, phone, ATM
    
    # Derived Features (computed during ETL)
    "amount_zscore": "double",            # Z-score of amount relative to customer history
    "time_of_day_sin": "double",          # Cyclical encoding: sin(2π * hour / 24)
    "time_of_day_cos": "double",          # Cyclical encoding: cos(2π * hour / 24)
    
    # Anomaly Labels (for evaluation only)
    "is_anomaly": "boolean",              # Ground truth anomaly label
    "anomaly_type": "string",             # Type of anomaly: fraud, error, unusual_pattern
    "anomaly_severity": "double",         # Severity score (0.0-1.0)
    
    # Metadata
    "created_at": "timestamp",            # Record creation timestamp
    "source": "string",                   # Data source identifier
}
```

#### Schema Statistics

| Feature | Type | Cardinality | Notes |
|---------|------|-------------|-------|
| transaction_id | String | Unique | Primary key |
| customer_id | String | ~1M | 1 million unique customers |
| merchant_id | String | ~50K | 50,000 unique merchants |
| amount | Double | Continuous | Range: $0.01 - $1,000,000 |
| transaction_type | Categorical | 4 | purchase, withdrawal, deposit, transfer |
| payment_method | Categorical | 4 | credit_card, debit_card, cash, wire_transfer |
| country_code | Categorical | ~200 | ISO country codes |
| merchant_category | Categorical | ~100 | Standard MCC codes |

---

## 🎲 Anomaly Types & Injection Strategy

### Anomaly Categories

#### 1. **Amount-Based Anomalies** (30% of anomalies)
- **Extreme Values**: Transactions 10x+ higher than customer average
- **Unusual Patterns**: Sudden spike in transaction amounts
- **Negative Amounts**: Refunds or reversals flagged as anomalies

**Injection Logic**:
```python
# Extreme high-value transaction
if customer_avg_amount * 10 < amount:
    is_anomaly = True
    anomaly_type = "extreme_amount"

# Negative amount anomaly
if amount < 0 and transaction_type != "refund":
    is_anomaly = True
    anomaly_type = "negative_amount_anomaly"
```

#### 2. **Temporal Anomalies** (25% of anomalies)
- **Off-Hours Transactions**: Transactions at unusual times (e.g., 3 AM purchases)
- **Rapid-Fire Transactions**: Multiple transactions within short time window
- **Weekend Patterns**: Unusual activity on weekends for B2B customers

**Injection Logic**:
```python
# Off-hours anomaly
if hour_of_day in [0, 1, 2, 3, 4] and customer_segment == "enterprise":
    is_anomaly = True
    anomaly_type = "off_hours_anomaly"

# Rapid-fire anomaly (simulated via clustering)
if transactions_in_last_hour > 10:
    is_anomaly = True
    anomaly_type = "rapid_fire_anomaly"
```

#### 3. **Geographic Anomalies** (20% of anomalies)
- **Location Jumps**: Transactions from geographically distant locations in short time
- **Unusual Countries**: Transactions from countries customer never used before
- **Velocity Violations**: Impossible travel (e.g., transaction in NYC 1 hour after transaction in LA)

**Injection Logic**:
```python
# Location jump anomaly
if distance_from_last_transaction > 1000_km and time_since_last < 2_hours:
    is_anomaly = True
    anomaly_type = "geographic_anomaly"

# New country anomaly
if country_code not in customer_country_history:
    is_anomaly = True
    anomaly_type = "unusual_country_anomaly"
```

#### 4. **Behavioral Anomalies** (15% of anomalies)
- **Merchant Category Changes**: Unusual merchant categories for customer
- **Payment Method Changes**: Unusual payment methods
- **Channel Changes**: Unusual transaction channels

**Injection Logic**:
```python
# Unusual merchant category
if merchant_category not in customer_merchant_history:
    is_anomaly = True
    anomaly_type = "behavioral_anomaly"

# Payment method anomaly
if payment_method != customer_primary_payment_method:
    # With some probability
    is_anomaly = True
    anomaly_type = "payment_method_anomaly"
```

#### 5. **Statistical Anomalies** (10% of anomalies)
- **Z-Score Outliers**: Transactions with extreme Z-scores relative to customer history
- **Percentile Outliers**: Transactions in 99.9th percentile
- **Distribution Shifts**: Transactions breaking customer's historical patterns

**Injection Logic**:
```python
# Z-score anomaly
if abs(amount_zscore) > 3:
    is_anomaly = True
    anomaly_type = "statistical_anomaly"
```

---

## 🛠️ Dataset Simulation Implementation

### Simulation Script: `data/simulated/generate_dataset.py`

**Key Features**:
1. **Realistic Distributions**: Use real-world distributions for amounts, frequencies, etc.
2. **Temporal Patterns**: Include seasonality, trends, and weekly patterns
3. **Customer Profiles**: Create distinct customer segments with different behaviors
4. **Anomaly Injection**: Inject anomalies with realistic characteristics
5. **Scalability**: Generate datasets of any size (1GB to 100GB+)

### Simulation Parameters

```yaml
simulation:
  total_records: 100000000  # 100M records (~10GB)
  date_range:
    start_date: "2022-01-01"
    end_date: "2024-01-01"
    duration_days: 730
    
  customer_base:
    total_customers: 1000000  # 1M customers
    segments:
      retail: 0.70      # 70% retail
      premium: 0.25     # 25% premium
      enterprise: 0.05  # 5% enterprise
      
  anomaly_rate: 0.05    # 5% of transactions are anomalies
  anomaly_distribution:
    extreme_amount: 0.30
    temporal: 0.25
    geographic: 0.20
    behavioral: 0.15
    statistical: 0.10
    
  output:
    format: parquet
    partition_by: date
    compression: snappy
    output_path: hdfs:///bigdata/anomaly-detection/raw/batch/
```

### Simulation Algorithm

1. **Generate Base Customer Profiles**
   - Create customer segments with different transaction patterns
   - Assign geographic locations and payment preferences
   - Generate transaction histories for each customer

2. **Generate Transaction Timeline**
   - Create time series for each customer
   - Apply temporal patterns (seasonality, weekly cycles)
   - Inject realistic transaction frequencies

3. **Generate Transaction Features**
   - Sample amounts from customer-specific distributions
   - Assign merchants based on customer preferences
   - Generate locations with realistic geographic patterns
   - Add contextual features (device, channel, etc.)

4. **Inject Anomalies**
   - Apply anomaly injection logic based on anomaly types
   - Ensure anomalies are realistic and diverse
   - Add anomaly labels and severity scores

5. **Export to HDFS**
   - Partition data by date
   - Write to Parquet format with compression
   - Optimize for Spark reading

---

## 📈 Data Distribution Characteristics

### Amount Distribution

```python
# Customer segment-specific distributions
retail_customers: LogNormal(mean=50, std=100)      # $10-$500 typical
premium_customers: LogNormal(mean=200, std=500)    # $50-$2000 typical
enterprise_customers: LogNormal(mean=5000, std=10000)  # $1000-$50000 typical
```

### Temporal Distribution

```python
# Hourly distribution (realistic shopping patterns)
peak_hours: [9, 10, 11, 14, 15, 16, 17, 18, 19, 20]  # 9 AM - 8 PM
low_hours: [0, 1, 2, 3, 4, 5, 6]                      # Midnight - 6 AM

# Weekly distribution
weekend_ratio: 0.15  # 15% of transactions on weekends
```

### Geographic Distribution

```python
# Top countries (80% of transactions)
top_countries: {
    "US": 0.40,
    "GB": 0.15,
    "DE": 0.10,
    "FR": 0.08,
    "CA": 0.07
}

# Long-tail distribution for remaining 20%
```

---

## 🔍 Data Quality & Validation

### Data Quality Checks

1. **Completeness**: No null values in critical fields
2. **Consistency**: Amounts match currency conversions
3. **Validity**: Timestamps are within valid range
4. **Uniqueness**: transaction_id is unique
5. **Distribution**: Feature distributions match expected patterns

### Validation Script: `src/utils/validate_data.py`

```python
def validate_dataset(df):
    """Validate dataset quality."""
    checks = {
        "null_check": df.select([count(when(col(c).isNull(), c)).alias(c) 
                                 for c in df.columns]).collect(),
        "unique_ids": df.select("transaction_id").distinct().count() == df.count(),
        "date_range": (df.select(min("date")).collect()[0][0] >= start_date and
                      df.select(max("date")).collect()[0][0] <= end_date),
        "amount_positive": df.filter(col("amount") < 0).count() == 0,
        "anomaly_rate": df.filter(col("is_anomaly") == True).count() / df.count()
    }
    return checks
```

---

## 📁 Data Storage Structure

### HDFS Directory Structure

```
/bigdata/anomaly-detection/
├── raw/
│   ├── batch/
│   │   ├── date=2022-01-01/
│   │   │   ├── part-00000.parquet
│   │   │   ├── part-00001.parquet
│   │   │   └── ...
│   │   ├── date=2022-01-02/
│   │   └── ...
│   └── streaming/
│       └── hour=2024-01-01-12/
│           └── ...
├── staging/
│   └── processed_dates.txt
├── processed/
│   ├── date=2022-01-01/
│   │   └── features.parquet
│   └── ...
└── results/
    ├── anomalies/
    │   ├── date=2022-01-01/
    │   │   └── anomalies.parquet
    │   └── ...
    └── reports/
        └── daily_anomaly_report_*.json
```

### Partitioning Strategy

**Partition By**: `date` (and optionally `hour` for streaming data)

**Benefits**:
- Efficient date-range queries
- Parallel processing of different partitions
- Easy data archival (drop old partitions)

---

## 🔄 Data Update Strategy

### Batch Updates (Daily)

1. **Schedule**: Daily at 2 AM UTC
2. **Process**:
   - Load previous day's transactions
   - Apply ETL transformations
   - Run anomaly detection
   - Generate reports

### Streaming Updates (Future)

1. **Technology**: Spark Structured Streaming
2. **Window**: 1-minute micro-batches
3. **Processing**: Real-time anomaly detection and alerting

---

## 📊 Sample Data Generation

### Quick Test Dataset (1GB)

For initial development and testing:

```bash
python data/simulated/generate_dataset.py \
    --records 1000000 \
    --output hdfs:///bigdata/anomaly-detection/raw/batch/ \
    --format parquet \
    --compression snappy
```

### Full Production Dataset (10GB+)

```bash
python data/simulated/generate_dataset.py \
    --records 100000000 \
    --output hdfs:///bigdata/anomaly-detection/raw/batch/ \
    --format parquet \
    --compression snappy \
    --partitions 100
```

---

## ✅ Data Strategy Checklist

### Phase 1 Deliverables
- [x] Data schema defined
- [x] Anomaly types and injection strategy documented
- [x] Simulation algorithm designed
- [ ] Simulation script implemented
- [ ] Test dataset generated (1GB)
- [ ] Full dataset generated (10GB+)
- [ ] Data validation script created
- [ ] HDFS directories created
- [ ] Sample data loaded to HDFS

### Phase 2 Tasks
- [ ] ETL pipeline tested with simulated data
- [ ] Feature engineering applied
- [ ] Data quality checks implemented
- [ ] Train/validation/test splits created

---

## 🚀 Next Steps

1. **Implement Simulation Script**: Create `data/simulated/generate_dataset.py`
2. **Generate Test Dataset**: Create 1GB test dataset for initial development
3. **Validate Data**: Run validation scripts to ensure data quality
4. **Load to HDFS**: Upload simulated data to HDFS
5. **Test ETL Pipeline**: Verify ETL pipeline with simulated data (Phase 2)

---

## 📝 Notes

- **Anomaly Labels**: Ground truth labels are included for model evaluation but should NOT be used during unsupervised training
- **Realistic Patterns**: Simulation includes realistic temporal, geographic, and behavioral patterns
- **Scalability**: Simulation script designed to handle 100GB+ datasets efficiently
- **Reproducibility**: Random seeds ensure reproducible datasets for experiments

