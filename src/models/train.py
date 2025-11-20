"""Main Training Pipeline for Anomaly Detection Models.

This module implements the complete training pipeline including:
- Data loading and feature engineering
- Model training (Isolation Forest, One-Class SVM, LOF)
- Model evaluation and comparison
- Model selection and saving
"""

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from etl.feature_engineering import FeatureEngineeringPipeline
from models.anomaly_detector import (
    IsolationForestDetector, OneClassSVMDetector, 
    LocalOutlierFactorDetector, prepare_features_for_training,
    AnomalyDetectorFactory
)
from models.model_evaluation import ModelEvaluator, ModelComparison


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_spark_session(config: dict) -> SparkSession:
    """Create SparkSession with configuration."""
    spark_builder = SparkSession.builder.appName("AnomalyDetectionTraining")
    
    # Add Spark configurations if provided
    if 'spark' in config:
        for key, value in config['spark'].items():
            spark_builder.config(key, value)
    
    spark = spark_builder.getOrCreate()
    return spark


def split_data(df, train_split=0.70, validation_split=0.15, test_split=0.15, random_seed=42):
    """Split data into train, validation, and test sets.
    
    Args:
        df: Input DataFrame
        train_split: Proportion for training
        validation_split: Proportion for validation
        test_split: Proportion for testing
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, validation_df, test_df)
    """
    if not (abs(train_split + validation_split + test_split - 1.0) < 1e-6):
        raise ValueError("Splits must sum to 1.0")
    
    # Add random split column
    df = df.withColumn("split", 
                      when((col("transaction_id").hashCode() % 100) < train_split * 100, "train")
                      .when((col("transaction_id").hashCode() % 100) < (train_split + validation_split) * 100, "validation")
                      .otherwise("test"))
    
    train_df = df.filter(col("split") == "train").drop("split")
    validation_df = df.filter(col("split") == "validation").drop("split")
    test_df = df.filter(col("split") == "test").drop("split")
    
    return train_df, validation_df, test_df


def train_model(model_type: str, 
                features_train: np.ndarray,
                config: dict) -> object:
    """Train a single anomaly detection model.
    
    Args:
        model_type: Type of model ('isolation_forest', 'one_class_svm', 'lof')
        features_train: Training features
        config: Model configuration
    
    Returns:
        Trained model detector
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()}")
    print(f"{'='*60}")
    
    detector = AnomalyDetectorFactory.create(model_type, config)
    detector.fit(features_train)
    
    return detector


def evaluate_model(detector, 
                  features: np.ndarray,
                  labels: np.ndarray,
                  model_name: str) -> dict:
    """Evaluate a trained model.
    
    Args:
        detector: Trained anomaly detector
        features: Test features
        labels: True labels (0 = normal, 1 = anomaly)
        model_name: Name of the model
    
    Returns:
        Dictionary of evaluation metrics
    """
    print(f"\nEvaluating {model_name}...")
    
    # Predict anomaly scores
    scores = detector.predict(features)
    
    # Create evaluator
    evaluator = ModelEvaluator(labels, scores, model_name)
    
    # Find optimal threshold
    optimal_threshold = evaluator.find_optimal_threshold(metric='f1_score')
    print(f"  Optimal threshold: {optimal_threshold:.4f}")
    
    # Compute metrics
    metrics = evaluator.compute_metrics(threshold=optimal_threshold)
    
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  PR-AUC: {metrics['precision_recall_auc']:.4f}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    
    return metrics, optimal_threshold, evaluator


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train Anomaly Detection Models")
    parser.add_argument("--input", type=str, required=True,
                       help="Path to input data (HDFS or local)")
    parser.add_argument("--config", type=str, default="config/model-config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output", type=str, default="models",
                       help="Output directory for trained models")
    parser.add_argument("--models", type=str, nargs="+",
                       default=["isolation_forest", "one_class_svm", "lof"],
                       choices=["isolation_forest", "one_class_svm", "lof"],
                       help="Models to train")
    
    args = parser.parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = load_config(args.config)
    model_config = config.get('model', {})
    
    # Create Spark session
    print("Initializing Spark session...")
    spark = create_spark_session(config)
    
    # Feature Engineering Pipeline
    print("\n" + "="*60)
    print("Feature Engineering Pipeline")
    print("="*60)
    
    feature_pipeline = FeatureEngineeringPipeline(spark, args.config)
    df = feature_pipeline.transform(args.input, cache=True)
    
    print(f"\nProcessed {df.count():,} records")
    
    # Check if we have ground truth labels
    has_labels = "is_anomaly" in df.columns
    
    if has_labels:
        # Convert labels to binary
        df = df.withColumn("label", 
                          when(col("is_anomaly") == True, 1).otherwise(0))
    
    # Split data
    print("\nSplitting data...")
    train_df, validation_df, test_df = split_data(
        df,
        train_split=model_config.get('training', {}).get('train_split', 0.70),
        validation_split=model_config.get('training', {}).get('validation_split', 0.15),
        test_split=model_config.get('training', {}).get('test_split', 0.15),
        random_seed=model_config.get('training', {}).get('random_seed', 42)
    )
    
    print(f"  Train: {train_df.count():,} records")
    print(f"  Validation: {validation_df.count():,} records")
    print(f"  Test: {test_df.count():,} records")
    
    # Extract features for training
    print("\nExtracting features...")
    features_train = prepare_features_for_training(train_df, "pca_features")
    features_val = prepare_features_for_training(validation_df, "pca_features")
    features_test = prepare_features_for_training(test_df, "pca_features")
    
    if has_labels:
        labels_val = np.array(validation_df.select("label").rdd.map(lambda x: x[0]).collect())
        labels_test = np.array(test_df.select("label").rdd.map(lambda x: x[0]).collect())
    else:
        labels_val = None
        labels_test = None
    
    print(f"  Train features shape: {features_train.shape}")
    print(f"  Validation features shape: {features_val.shape}")
    print(f"  Test features shape: {features_test.shape}")
    
    # Train models
    print("\n" + "="*60)
    print("Model Training")
    print("="*60)
    
    trained_models = {}
    model_metrics = {}
    model_thresholds = {}
    model_evaluators = {}
    
    for model_type in args.models:
        try:
            # Train model
            detector = train_model(model_type, features_train, model_config)
            
            # Evaluate on validation set (if labels available)
            if has_labels:
                metrics, threshold, evaluator = evaluate_model(
                    detector, features_val, labels_val, model_type)
                
                model_metrics[model_type] = metrics
                model_thresholds[model_type] = threshold
                model_evaluators[model_type] = evaluator
            else:
                # No labels - use percentile-based threshold
                scores_val = detector.predict(features_val)
                threshold = np.percentile(scores_val, 90)
                model_thresholds[model_type] = threshold
                print(f"  Using 90th percentile threshold: {threshold:.4f}")
            
            # Save model
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            model_path = output_dir / f"{model_type}_model.pkl"
            detector.save(str(model_path))
            print(f"  Model saved to {model_path}")
            
            trained_models[model_type] = detector
            
        except Exception as e:
            print(f"  Error training {model_type}: {e}")
            import traceback
            traceback.print_exception(type(e), e, e.__traceback__)
    
    # Model comparison and selection
    if has_labels and len(model_metrics) > 0:
        print("\n" + "="*60)
        print("Model Comparison")
        print("="*60)
        
        comparison = ModelComparison(labels_val)
        
        for model_type, detector in trained_models.items():
            scores_val = detector.predict(features_val)
            comparison.add_model(model_type, scores_val)
        
        # Compare models
        comparison_df = comparison.compare_models(metric='f1_score')
        print("\nModel Comparison Results:")
        print(comparison_df[['model_name', 'f1_score', 'precision', 'recall', 
                            'precision_recall_auc', 'roc_auc']].to_string(index=False))
        
        # Select best model
        try:
            min_f1 = model_config.get('selection', {}).get('min_f1_score', 0.0)
            best_model_name, best_metrics = comparison.select_best_model(
                metric='f1_score', min_score=min_f1)
            
            print(f"\n{'='*60}")
            print(f"Best Model: {best_model_name.upper()}")
            print(f"{'='*60}")
            print(f"F1-Score: {best_metrics['f1_score']:.4f}")
            print(f"Precision: {best_metrics['precision']:.4f}")
            print(f"Recall: {best_metrics['recall']:.4f}")
            print(f"PR-AUC: {best_metrics['precision_recall_auc']:.4f}")
            print(f"Optimal Threshold: {best_metrics['threshold']:.4f}")
            
            # Save best model info
            best_model_info = {
                'best_model': best_model_name,
                'metrics': best_metrics,
                'threshold': best_metrics['threshold']
            }
            
            import json
            with open(Path(args.output) / "best_model.json", 'w') as f:
                json.dump(best_model_info, f, indent=2)
            
            # Test on test set
            if labels_test is not None:
                print("\n" + "="*60)
                print("Final Evaluation on Test Set")
                print("="*60)
                
                best_detector = trained_models[best_model_name]
                test_metrics, _, _ = evaluate_model(
                    best_detector, features_test, labels_test, f"{best_model_name}_test")
                
                print(f"\nTest Set Results:")
                print(f"  F1-Score: {test_metrics['f1_score']:.4f}")
                print(f"  Precision: {test_metrics['precision']:.4f}")
                print(f"  Recall: {test_metrics['recall']:.4f}")
        
        except Exception as e:
            print(f"Warning: Could not select best model: {e}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    spark.stop()


if __name__ == "__main__":
    main()



