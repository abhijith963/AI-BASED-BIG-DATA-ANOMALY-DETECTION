"""Quick Start Example: End-to-End Anomaly Detection.

This script demonstrates the complete workflow from data generation
to anomaly detection and reporting.
"""

import sys
from pathlib import Path

# Add src directory to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))

from pyspark.sql import SparkSession
from src.etl.feature_engineering import FeatureEngineeringPipeline
from src.models.anomaly_detector import (
    AnomalyDetectorFactory, prepare_features_for_training
)
from src.visualization.anomaly_reporting import AnomalyReporter
import pandas as pd


def main():
    """Quick start example."""
    print("=" * 60)
    print("Quick Start: Big Data Anomaly Detection")
    print("=" * 60)
    
    # Step 1: Generate sample data
    print("\nStep 1: Generating sample data...")
    sys.path.insert(0, str(project_root))
    from data.simulated.generate_dataset import TransactionDataGenerator
    
    generator = TransactionDataGenerator(
        n_customers=10000,
        n_merchants=1000,
        anomaly_rate=0.05
    )
    
    # Generate small dataset for demo
    df_sample = generator.generate_transactions(10000)
    
    # Save to parquet (or CSV if pyarrow not available)
    output_path = Path("data/demo/sample_data")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        df_sample.to_parquet(f"{output_path}.parquet", index=False, compression="snappy")
        output_path_str = f"{output_path}.parquet"
    except ImportError:
        # Fallback to CSV if pyarrow not available
        print("  Warning: pyarrow not available, using CSV format")
        df_sample.to_csv(f"{output_path}.csv", index=False)
        output_path_str = f"{output_path}.csv"
    print(f"  Generated {len(df_sample):,} transactions")
    print(f"  Saved to {output_path}")
    
    # Step 2: Initialize Spark
    print("\nStep 2: Initializing Spark...")
    spark = SparkSession.builder \
        .appName("QuickStart") \
        .master("local[*]") \
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse") \
        .getOrCreate()
    
    # Step 3: Feature Engineering
    print("\nStep 3: Feature Engineering...")
    feature_pipeline = FeatureEngineeringPipeline(spark)
    
    # Convert pandas DataFrame to Spark DataFrame
    spark_df = spark.createDataFrame(df_sample)
    
    # Note: In production, would load from HDFS
    # For demo, save and reload
    spark_df.write.mode("overwrite").parquet(str(output_path_str))
    
    df_processed = feature_pipeline.transform(str(output_path_str), cache=True)
    print(f"  Processed {df_processed.count():,} records")
    
    # Step 4: Train Model
    print("\nStep 4: Training Isolation Forest model...")
    features_train = prepare_features_for_training(df_processed, "pca_features")
    
    detector = AnomalyDetectorFactory.create("isolation_forest")
    detector.fit(features_train)
    print("  Model training complete!")
    
    # Step 5: Predict Anomalies
    print("\nStep 5: Detecting anomalies...")
    scores = detector.predict(features_train)
    
    # Add predictions to DataFrame
    df_results = df_processed.toPandas()
    df_results['anomaly_score'] = scores
    df_results['is_anomaly_predicted'] = scores >= scores.quantile(0.90)
    
    n_anomalies = df_results['is_anomaly_predicted'].sum()
    print(f"  Detected {n_anomalies:,} anomalies ({n_anomalies/len(df_results)*100:.2f}%)")
    
    # Step 6: Generate Report
    print("\nStep 6: Generating anomaly report...")
    reporter = AnomalyReporter(df_results)
    reporter.generate_report()
    reporter.plot_anomaly_distribution()
    
    # Compare with ground truth (if available)
    if 'is_anomaly' in df_results.columns:
        from sklearn.metrics import classification_report
        print("\nPerformance Metrics:")
        print(classification_report(
            df_results['is_anomaly'],
            df_results['is_anomaly_predicted'],
            target_names=['Normal', 'Anomaly']
        ))
    
    print("\n" + "=" * 60)
    print("Quick Start Complete!")
    print("=" * 60)
    
    spark.stop()


if __name__ == "__main__":
    main()


