"""PySpark ETL Pipeline with 7-Step Feature Engineering.

This module implements the complete feature engineering pipeline for
Big Data Anomaly Detection System.
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, isnan, isnull, count, mean, stddev, min as spark_min, max as spark_max,
    hour, dayofmonth, dayofweek, month, quarter, year, weekofyear,
    sin, cos, log, log10, sqrt, abs,
    lag, avg, stddev_pop, percent_rank, skewness, kurtosis,
    struct, udf, broadcast
)
from pyspark.sql.types import DoubleType, IntegerType, ArrayType
try:
    from pyspark.sql.types import VectorUDT
except ImportError:
    # VectorUDT moved to pyspark.ml.linalg in newer versions
    from pyspark.ml.linalg import VectorUDT
from pyspark.sql.window import Window
from pyspark.ml.feature import (
    VectorAssembler, StandardScaler, OneHotEncoder, StringIndexer,
    PCA, VarianceThresholdSelector
)
from pyspark.ml import Pipeline
import numpy as np
from typing import List, Dict, Optional
import yaml
from pathlib import Path


class FeatureEngineeringPipeline:
    """7-Step Feature Engineering Pipeline for Anomaly Detection."""
    
    def __init__(self, spark: SparkSession, config_path: Optional[str] = None):
        """Initialize the feature engineering pipeline.
        
        Args:
            spark: SparkSession instance
            config_path: Path to configuration YAML file
        """
        self.spark = spark
        self.config = self._load_config(config_path)
        self.pipeline_stages = []
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from YAML file."""
        default_config = {
            "preprocessing": {
                "standardization": True,
                "log_transform_skew_threshold": 2.0,
                "pca_variance_explained": 0.95,
                "min_variance_threshold": 0.01
            },
            "features": {
                "temporal": {
                    "include_cyclical": True,
                    "include_lags": [1, 7, 30],
                    "rolling_windows": [24, 168]
                }
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                # Merge with defaults
                if "model" in user_config and "preprocessing" in user_config["model"]:
                    default_config["preprocessing"].update(user_config["model"]["preprocessing"])
        return default_config
    
    def step1_data_loading_validation(self, 
                                      input_path: str,
                                      schema: Optional[Dict] = None) -> DataFrame:
        """Step 1: Data Loading and Validation.
        
        Args:
            input_path: Path to input data (HDFS or local)
            schema: Optional schema definition
            
        Returns:
            Validated DataFrame
        """
        print("Step 1: Loading and validating data...")
        
        # Load data
        if input_path.endswith('.parquet') or Path(input_path).is_dir():
            df = self.spark.read.parquet(input_path)
        elif input_path.endswith('.csv'):
            df = self.spark.read.csv(input_path, header=True, inferSchema=True)
        else:
            raise ValueError(f"Unsupported file format: {input_path}")
        
        print(f"  Loaded {df.count():,} records")
        
        # Data quality checks
        print("  Performing data quality checks...")
        
        # Null value detection
        null_counts = {}
        for col_name in df.columns:
            null_count = df.filter(col(col_name).isNull() | isnan(col_name)).count()
            if null_count > 0:
                null_counts[col_name] = null_count
        
        if null_counts:
            print(f"  Warning: Found null values in columns: {null_counts}")
            # Handle nulls - fill with defaults or drop
            for col_name, null_count in null_counts.items():
                if df.schema[col_name].dataType in [DoubleType(), IntegerType()]:
                    df = df.fillna({col_name: 0})
                else:
                    df = df.fillna({col_name: "unknown"})
        
        # Duplicate detection
        initial_count = df.count()
        df = df.dropDuplicates(["transaction_id"])
        final_count = df.count()
        if initial_count != final_count:
            print(f"  Removed {initial_count - final_count:,} duplicate records")
        
        # Range validation
        if "amount" in df.columns:
            df = df.filter(col("amount") >= 0)
            df = df.filter(col("amount") <= 10000000)  # Max $10M
        
        print(f"  Validated {df.count():,} records")
        return df
    
    def step2_numerical_transformations(self, df: DataFrame) -> DataFrame:
        """Step 2: Numerical Feature Transformations.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with transformed numerical features
        """
        print("Step 2: Applying numerical transformations...")
        
        numerical_cols = ["amount", "amount_usd", "customer_lifetime_value", 
                         "account_age_days", "days_since_last_transaction"]
        numerical_cols = [c for c in numerical_cols if c in df.columns]
        
        if not numerical_cols:
            print("  No numerical columns found, skipping...")
            return df
        
        # Outlier capping (Winsorization)
        print("  Applying outlier capping (Winsorization)...")
        for col_name in numerical_cols:
            percentiles = df.approxQuantile(col_name, [0.01, 0.99], 0.0)
            if percentiles:
                p1, p99 = percentiles
                df = df.withColumn(
                    f"{col_name}_capped",
                    when(col(col_name) < p1, p1)
                    .when(col(col_name) > p99, p99)
                    .otherwise(col(col_name))
                )
        
        # Log transformation for highly skewed features
        print("  Applying log transformations...")
        for col_name in numerical_cols:
            # Calculate skewness (approximate)
            stats = df.select(
                mean(col_name).alias("mean"),
                stddev(col_name).alias("std")
            ).collect()[0]
            
            if stats["std"] and stats["mean"]:
                # Estimate skewness threshold (simplified)
                if stats["mean"] > 0 and stats["std"] / stats["mean"] > 2.0:
                    df = df.withColumn(
                        f"{col_name}_log",
                        log(col(col_name) + 1)
                    )
        
        # Standardization
        if self.config["preprocessing"]["standardization"]:
            print("  Applying standardization...")
            # Assemble numerical features
            assembled_cols = [f"{c}_capped" if f"{c}_capped" in df.columns else c 
                            for c in numerical_cols]
            
            if assembled_cols:
                assembler = VectorAssembler(
                    inputCols=assembled_cols,
                    outputCol="numerical_features_raw",
                    handleInvalid="skip"
                )
                df = assembler.transform(df)
                
                scaler = StandardScaler(
                    inputCol="numerical_features_raw",
                    outputCol="scaled_features",
                    withMean=True,
                    withStd=True
                )
                scaler_model = scaler.fit(df)
                df = scaler_model.transform(df)
        
        return df
    
    def step3_temporal_features(self, df: DataFrame) -> DataFrame:
        """Step 3: Temporal Feature Extraction.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        print("Step 3: Extracting temporal features...")
        
        if "timestamp" not in df.columns:
            print("  No timestamp column found, skipping...")
            return df
        
        # Basic temporal features (if not already present)
        if "hour_of_day" not in df.columns:
            df = df.withColumn("hour_of_day", hour("timestamp"))
        if "day_of_week" not in df.columns:
            df = df.withColumn("day_of_week", dayofweek("timestamp"))
        if "month" not in df.columns:
            df = df.withColumn("month", month("timestamp"))
        if "year" not in df.columns:
            df = df.withColumn("year", year("timestamp"))
        
        # Cyclical encoding
        if self.config["features"]["temporal"]["include_cyclical"]:
            print("  Applying cyclical encoding...")
            df = df.withColumn("hour_sin", sin(2 * np.pi * col("hour_of_day") / 24))
            df = df.withColumn("hour_cos", cos(2 * np.pi * col("hour_of_day") / 24))
            df = df.withColumn("dow_sin", sin(2 * np.pi * col("day_of_week") / 7))
            df = df.withColumn("dow_cos", cos(2 * np.pi * col("day_of_week") / 7))
            df = df.withColumn("month_sin", sin(2 * np.pi * col("month") / 12))
            df = df.withColumn("month_cos", cos(2 * np.pi * col("month") / 12))
        
        # Rolling statistics (simplified - requires window functions)
        if "amount" in df.columns and "customer_id" in df.columns:
            print("  Computing rolling statistics...")
            # Note: This is simplified - full implementation would use proper time-based windows
            window_spec = Window.partitionBy("customer_id").orderBy("timestamp").rowsBetween(-24, 0)
            
            df = df.withColumn("rolling_mean_24h", 
                              avg("amount").over(window_spec))
            df = df.withColumn("rolling_std_24h",
                              stddev("amount").over(window_spec))
            
            # Lag features
            lags = self.config["features"]["temporal"]["include_lags"]
            for lag_value in lags:
                df = df.withColumn(f"amount_lag_{lag_value}",
                                  lag("amount", lag_value).over(window_spec))
        
        return df
    
    def step4_statistical_features(self, df: DataFrame) -> DataFrame:
        """Step 4: Statistical Feature Engineering.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with statistical features
        """
        print("Step 4: Computing statistical features...")
        
        if "amount" not in df.columns or "customer_id" not in df.columns:
            print("  Required columns not found, skipping...")
            return df
        
        # Entity-level statistics
        print("  Computing entity-level statistics...")
        customer_stats = df.groupBy("customer_id").agg(
            mean("amount").alias("customer_mean"),
            stddev("amount").alias("customer_std"),
            spark_min("amount").alias("customer_min"),
            spark_max("amount").alias("customer_max")
        )
        
        # Broadcast join for performance
        customer_stats_broadcast = broadcast(customer_stats)
        df = df.join(customer_stats_broadcast, on="customer_id", how="left")
        
        # Z-score per entity
        df = df.withColumn(
            "z_score_entity",
            when(col("customer_std") > 0,
                 (col("amount") - col("customer_mean")) / col("customer_std"))
            .otherwise(0)
        )
        
        # Percentile rank
        window_percent = Window.partitionBy("customer_id").orderBy("amount")
        df = df.withColumn("amount_percentile_rank",
                          percent_rank().over(window_percent))
        
        return df
    
    def step5_categorical_encoding(self, df: DataFrame) -> DataFrame:
        """Step 5: Categorical Feature Encoding.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical features
        """
        print("Step 5: Encoding categorical features...")
        
        categorical_cols = ["transaction_type", "payment_method", "customer_segment",
                           "merchant_category", "device_type", "channel"]
        categorical_cols = [c for c in categorical_cols if c in df.columns]
        
        if not categorical_cols:
            print("  No categorical columns found, skipping...")
            return df
        
        # Label encoding for low-cardinality categories
        print("  Applying label encoding...")
        indexed_cols = []
        for col_name in categorical_cols[:5]:  # Limit to first 5 to avoid too many features
            indexer = StringIndexer(
                inputCol=col_name,
                outputCol=f"{col_name}_indexed",
                handleInvalid="keep"
            )
            indexer_model = indexer.fit(df)
            df = indexer_model.transform(df)
            indexed_cols.append(f"{col_name}_indexed")
        
        # One-Hot Encoding for key categories (limited)
        key_categoricals = ["transaction_type", "payment_method"]
        key_categoricals = [c for c in key_categoricals if c in df.columns]
        
        if key_categoricals:
            print("  Applying one-hot encoding to key categories...")
            for col_name in key_categoricals[:2]:  # Limit to 2 categories
                encoder = OneHotEncoder(
                    inputCols=[f"{col_name}_indexed"],
                    outputCols=[f"{col_name}_onehot"],
                    dropLast=True
                )
                encoder_model = encoder.fit(df)
                df = encoder_model.transform(df)
        
        return df
    
    def step6_feature_interactions(self, df: DataFrame) -> DataFrame:
        """Step 6: Feature Interaction & Polynomial Features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with interaction features
        """
        print("Step 6: Creating feature interactions...")
        
        # Interaction features
        if "amount" in df.columns and "rolling_mean_24h" in df.columns:
            df = df.withColumn("amount_times_rolling_mean",
                              col("amount") * col("rolling_mean_24h"))
        
        if "amount" in df.columns and "customer_std" in df.columns:
            df = df.withColumn("amount_div_customer_std",
                              when(col("customer_std") > 0,
                                   col("amount") / col("customer_std"))
                              .otherwise(0))
        
        # Polynomial features
        if "amount" in df.columns:
            df = df.withColumn("amount_squared", col("amount") ** 2)
            df = df.withColumn("amount_sqrt", sqrt(col("amount")))
        
        # Ratio features
        if "amount" in df.columns and "customer_mean" in df.columns:
            df = df.withColumn("amount_to_mean_ratio",
                              when(col("customer_mean") > 0,
                                   col("amount") / col("customer_mean"))
                              .otherwise(0))
        
        return df
    
    def step7_dimensionality_reduction(self, df: DataFrame, 
                                      feature_cols: Optional[List[str]] = None) -> DataFrame:
        """Step 7: Dimensionality Reduction (PCA).
        
        Args:
            df: Input DataFrame
            feature_cols: List of feature columns to use (auto-detect if None)
            
        Returns:
            DataFrame with PCA-transformed features
        """
        print("Step 7: Applying dimensionality reduction...")
        
        # Auto-detect feature columns if not provided
        if feature_cols is None:
            feature_cols = [c for c in df.columns 
                          if any(x in c.lower() for x in 
                                ['scaled', 'indexed', 'onehot', 'sin', 'cos', 
                                 'z_score', 'percentile', 'rolling', 'lag'])]
        
        if not feature_cols:
            print("  No feature columns found, skipping PCA...")
            return df
        
        print(f"  Using {len(feature_cols)} features for PCA...")
        
        # Assemble features
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="feature_vector_raw",
            handleInvalid="skip"
        )
        df = assembler.transform(df)
        
        # Apply PCA
        variance_explained = self.config["preprocessing"]["pca_variance_explained"]
        # Estimate number of components (simplified - in practice, would compute from variance)
        n_components = min(50, len(feature_cols))
        
        pca = PCA(
            inputCol="feature_vector_raw",
            outputCol="pca_features",
            k=n_components
        )
        
        print(f"  Fitting PCA with {n_components} components...")
        pca_model = pca.fit(df)
        
        # Compute explained variance
        explained_variance = pca_model.explainedVariance.sum()
        print(f"  Explained variance: {explained_variance:.2%}")
        
        df = pca_model.transform(df)
        
        return df
    
    def transform(self, input_path: str, cache: bool = True) -> DataFrame:
        """Execute complete feature engineering pipeline.
        
        Args:
            input_path: Path to input data
            cache: Whether to cache intermediate results
            
        Returns:
            Fully transformed DataFrame
        """
        print("=" * 60)
        print("Feature Engineering Pipeline")
        print("=" * 60)
        
        # Step 1: Data Loading & Validation
        df = self.step1_data_loading_validation(input_path)
        if cache:
            df.cache()
            df.count()  # Trigger caching
        
        # Step 2: Numerical Transformations
        df = self.step2_numerical_transformations(df)
        
        # Step 3: Temporal Features
        df = self.step3_temporal_features(df)
        
        # Step 4: Statistical Features
        df = self.step4_statistical_features(df)
        
        # Step 5: Categorical Encoding
        df = self.step5_categorical_encoding(df)
        
        # Step 6: Feature Interactions
        df = self.step6_feature_interactions(df)
        
        # Step 7: Dimensionality Reduction
        df = self.step7_dimensionality_reduction(df)
        
        print("=" * 60)
        print("Feature Engineering Pipeline Complete!")
        print("=" * 60)
        
        return df
