"""Inference Pipeline for Anomaly Detection.

This module implements the inference pipeline for detecting anomalies
in new data using trained models.
"""

import argparse
import sys
from pathlib import Path
import yaml
import json
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, struct

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from etl.feature_engineering import FeatureEngineeringPipeline
from models.anomaly_detector import (
    AnomalyDetectorFactory, prepare_features_for_training,
    apply_model_distributed
)


def load_model(model_path: str):
    """Load trained anomaly detection model.
    
    Args:
        model_path: Path to saved model file
    
    Returns:
        Loaded model detector
    """
    detector = AnomalyDetectorFactory.create("isolation_forest")  # Default type
    detector.load(model_path)
    return detector


def load_best_model(output_dir: str):
    """Load the best model from training output directory.
    
    Args:
        output_dir: Directory containing trained models and best_model.json
    
    Returns:
        Tuple of (detector, threshold, model_name)
    """
    output_dir = Path(output_dir)
    
    # Load best model info
    best_model_path = output_dir / "best_model.json"
    if best_model_path.exists():
        with open(best_model_path, 'r') as f:
            best_model_info = json.load(f)
        
        model_name = best_model_info['best_model']
        threshold = best_model_info['threshold']
        model_path = output_dir / f"{model_name}_model.pkl"
        
        detector = load_model(str(model_path))
        
        return detector, threshold, model_name
    else:
        raise FileNotFoundError(f"best_model.json not found in {output_dir}")


def predict_anomalies(spark: SparkSession,
                      df: DataFrame,
                      detector,
                      threshold: float,
                      feature_col: str = "pca_features") -> DataFrame:
    """Predict anomalies in DataFrame.
    
    Args:
        spark: SparkSession instance
        df: Input DataFrame with features
        detector: Trained anomaly detector
        threshold: Anomaly score threshold
        feature_col: Name of the feature column
    
    Returns:
        DataFrame with anomaly predictions
    """
    print("Predicting anomalies...")
    
    # Predict anomaly scores
    scores = detector.predict(
        prepare_features_for_training(df, feature_col)
    )
    
    # Add predictions to DataFrame
    # Note: For large datasets, use distributed approach
    df_collected = df.collect()
    
    result_rows = []
    for i, row in enumerate(df_collected):
        row_dict = row.asDict()
        row_dict['anomaly_score'] = float(scores[i])
        row_dict['is_anomaly_predicted'] = scores[i] >= threshold
        result_rows.append(row_dict)
    
    result_df = spark.createDataFrame(result_rows)
    
    n_anomalies = result_df.filter(col("is_anomaly_predicted") == True).count()
    print(f"  Detected {n_anomalies:,} anomalies out of {result_df.count():,} records")
    
    return result_df


def save_results(df: DataFrame, output_path: str, format: str = "parquet"):
    """Save inference results.
    
    Args:
        df: DataFrame with predictions
        output_path: Output path
        format: Output format ('parquet', 'csv', 'json')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving results to {output_path}...")
    
    if format == "parquet":
        df.write.mode("overwrite").parquet(str(output_path))
    elif format == "csv":
        df.coalesce(1).write.mode("overwrite").csv(str(output_path), header=True)
    elif format == "json":
        df.coalesce(1).write.mode("overwrite").json(str(output_path))
    else:
        raise ValueError(f"Unsupported format: {format}")


def main():
    """Main inference pipeline."""
    parser = argparse.ArgumentParser(description="Anomaly Detection Inference")
    parser.add_argument("--input", type=str, required=True,
                       help="Path to input data")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model or model directory")
    parser.add_argument("--config", type=str, default="config/model-config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output", type=str, required=True,
                       help="Output path for results")
    parser.add_argument("--format", type=str, default="parquet",
                       choices=["parquet", "csv", "json"],
                       help="Output format")
    parser.add_argument("--threshold", type=float, default=None,
                       help="Anomaly score threshold (overrides model threshold)")
    
    args = parser.parse_args()
    
    # Load configuration
    print("Loading configuration...")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create Spark session
    print("Initializing Spark session...")
    spark = SparkSession.builder.appName("AnomalyDetectionInference").getOrCreate()
    
    # Feature Engineering Pipeline
    print("\n" + "="*60)
    print("Feature Engineering")
    print("="*60)
    
    feature_pipeline = FeatureEngineeringPipeline(spark, args.config)
    df = feature_pipeline.transform(args.input, cache=True)
    
    print(f"Processed {df.count():,} records")
    
    # Load model
    print("\n" + "="*60)
    print("Loading Model")
    print("="*60)
    
    model_path = Path(args.model)
    
    if model_path.is_dir():
        # Load best model from directory
        detector, default_threshold, model_name = load_best_model(str(model_path))
        print(f"Loaded best model: {model_name}")
        print(f"Default threshold: {default_threshold:.4f}")
    else:
        # Load specific model file
        detector = load_model(str(model_path))
        default_threshold = args.threshold
        if default_threshold is None:
            # Use a default threshold (90th percentile)
            print("Warning: No threshold provided, will compute from data")
            default_threshold = 0.9
        model_name = "custom"
    
    # Use provided threshold or model default
    threshold = args.threshold if args.threshold is not None else default_threshold
    print(f"Using threshold: {threshold:.4f}")
    
    # Predict anomalies
    print("\n" + "="*60)
    print("Anomaly Detection")
    print("="*60)
    
    result_df = predict_anomalies(spark, df, detector, threshold)
    
    # Save results
    save_results(result_df, args.output, args.format)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Inference Summary")
    print("="*60)
    print(f"Total records: {result_df.count():,}")
    print(f"Anomalies detected: {result_df.filter(col('is_anomaly_predicted') == True).count():,}")
    print(f"Normal records: {result_df.filter(col('is_anomaly_predicted') == False).count():,}")
    
    if 'anomaly_score' in result_df.columns:
        score_stats = result_df.select(
            col('anomaly_score').cast('double').alias('score')
        ).describe().collect()
        
        print("\nAnomaly Score Statistics:")
        for stat in score_stats:
            print(f"  {stat['summary']}: {stat['score']}")
    
    print("="*60)
    print("Inference Complete!")
    print("="*60)
    
    spark.stop()


if __name__ == "__main__":
    main()



