"""
Model Training Pipeline for Anomaly Detection.
Handles model training, evaluation, and selection.
"""
import os
import sys
import yaml
import numpy as np
from typing import Dict, List, Tuple, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, when, rand

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.anomaly_detection import (
    AnomalyDetectionModelFactory, extract_features_from_spark_df
)
from src.models.model_evaluation import ModelEvaluator, compare_models


class ModelTrainingPipeline:
    """Pipeline for training and evaluating anomaly detection models."""
    
    def __init__(self, spark: SparkSession, config_path: str):
        self.spark = spark
        self.config = self._load_config(config_path)
        self.models = {}
        self.evaluators = {}
        self.best_model = None
        self.best_model_name = None
        
    def _load_config(self, config_path: str) -> Dict:
        """Load model configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config.get('model', {})
    
    def split_data(self, df: DataFrame, 
                   train_ratio: float = 0.70,
                   val_ratio: float = 0.15,
                   test_ratio: float = 0.15,
                   random_seed: int = 42) -> Tuple[DataFrame, DataFrame, DataFrame]:
        """Split data into train, validation, and test sets."""
        print("\n" + "=" * 60)
        print("Data Splitting")
        print("=" * 60)
        
        # Ensure ratios sum to 1.0
        total = train_ratio + val_ratio + test_ratio
        train_ratio /= total
        val_ratio /= total
        test_ratio /= total
        
        # Add random split column
        df = df.withColumn('split_rand', rand(seed=random_seed))
        
        # Split data
        train_threshold = train_ratio
        val_threshold = train_ratio + val_ratio
        
        df_train = df.filter(col('split_rand') < train_threshold).drop('split_rand')
        df_val = df.filter(
            (col('split_rand') >= train_threshold) & 
            (col('split_rand') < val_threshold)
        ).drop('split_rand')
        df_test = df.filter(col('split_rand') >= val_threshold).drop('split_rand')
        
        print(f"  Train set: {df_train.count():,} records ({train_ratio*100:.1f}%)")
        print(f"  Validation set: {df_val.count():,} records ({val_ratio*100:.1f}%)")
        print(f"  Test set: {df_test.count():,} records ({test_ratio*100:.1f}%)")
        
        return df_train, df_val, df_test
    
    def extract_labels(self, df: DataFrame, label_col: str = 'is_anomaly') -> np.ndarray:
        """Extract labels from Spark DataFrame."""
        labels = df.select(label_col).rdd.map(lambda row: int(row[0])).collect()
        return np.array(labels)
    
    def train_models(self, df_train: DataFrame, 
                    feature_col: str = 'pca_features') -> Dict:
        """Train all enabled models."""
        print("\n" + "=" * 60)
        print("Model Training")
        print("=" * 60)
        
        # Extract features from training data
        print("Extracting training features...")
        X_train = extract_features_from_spark_df(df_train, feature_col)
        
        # Train each enabled model
        model_configs = self.config.get('models', {})
        enabled_models = {
            name: config for name, config in model_configs.items()
            if config.get('enabled', False)
        }
        
        print(f"\nTraining {len(enabled_models)} models...")
        
        for model_name, model_config in enabled_models.items():
            print(f"\n{'-'*60}")
            print(f"Training: {model_name}")
            print('-'*60)
            
            try:
                # Create model
                model = AnomalyDetectionModelFactory.create_model(
                    model_name, self.config
                )
                
                # Train model
                model.train(X_train)
                
                # Store model
                self.models[model_name] = model
                print(f"✓ {model_name} training complete")
                
            except Exception as e:
                print(f"✗ {model_name} training failed: {e}")
                continue
        
        print(f"\n✓ Trained {len(self.models)} models successfully")
        return self.models
    
    def evaluate_models(self, df_val: DataFrame,
                       feature_col: str = 'pca_features',
                       label_col: str = 'is_anomaly') -> Dict:
        """Evaluate all trained models on validation set."""
        print("\n" + "=" * 60)
        print("Model Evaluation")
        print("=" * 60)
        
        # Extract features and labels
        print("Extracting validation features and labels...")
        X_val = extract_features_from_spark_df(df_val, feature_col)
        y_val = self.extract_labels(df_val, label_col)
        
        print(f"  Validation set: {len(X_val):,} samples")
        print(f"  Anomalies: {np.sum(y_val):,} ({np.sum(y_val)/len(y_val)*100:.2f}%)")
        
        # Evaluate each model
        for model_name, model in self.models.items():
            print(f"\n{'-'*60}")
            print(f"Evaluating: {model_name}")
            print('-'*60)
            
            try:
                # Get predictions and scores
                y_pred = model.predict(X_val)
                y_scores = model.predict_scores(X_val)
                
                # Convert predictions to binary (1 = anomaly, 0 = normal)
                # Model outputs: 1 = normal, -1 = anomaly
                y_pred_binary = (y_pred == -1).astype(int)
                
                # Create evaluator
                evaluator = ModelEvaluator(y_val, y_scores)
                
                # Calculate metrics
                metric = self.config.get('selection', {}).get('metric', 'f1_score')
                threshold = evaluator.optimize_threshold(metric=metric)
                metrics = evaluator.calculate_metrics(threshold=threshold)
                
                # Store evaluator
                self.evaluators[model_name] = evaluator
                
                # Print metrics
                evaluator.print_metrics()
                
            except Exception as e:
                print(f"✗ {model_name} evaluation failed: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n✓ Evaluated {len(self.evaluators)} models")
        return self.evaluators
    
    def select_best_model(self) -> Tuple[object, str]:
        """Select the best model based on evaluation metrics."""
        print("\n" + "=" * 60)
        print("Model Selection")
        print("=" * 60)
        
        if not self.evaluators:
            raise ValueError("No models evaluated. Run evaluate_models() first.")
        
        # Compare models
        metric = self.config.get('selection', {}).get('metric', 'f1_score')
        comparison, best_model_name = compare_models(self.evaluators, metric=metric)
        
        # Get best model
        self.best_model = self.models[best_model_name]
        self.best_model_name = best_model_name
        
        print(f"\nSelected model: {best_model_name}")
        
        return self.best_model, best_model_name
    
    def save_best_model(self, output_path: str):
        """Save the best model."""
        if self.best_model is None:
            raise ValueError("No model selected. Run select_best_model() first.")
        
        os.makedirs(output_path, exist_ok=True)
        model_path = os.path.join(output_path, f"{self.best_model_name}_model.joblib")
        
        self.best_model.save_model(model_path)
        print(f"\n✓ Saved best model to: {model_path}")
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'metrics': self.evaluators[self.best_model_name].metrics,
            'config': self.config
        }
        
        import json
        metadata_path = os.path.join(output_path, f"{self.best_model_name}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Saved model metadata to: {metadata_path}")
    
    def run_pipeline(self, df: DataFrame,
                    feature_col: str = 'pca_features',
                    label_col: str = 'is_anomaly',
                    model_output_path: Optional[str] = None) -> Tuple[object, str]:
        """Run the complete training pipeline."""
        print("\n" + "=" * 60)
        print("Model Training Pipeline")
        print("=" * 60)
        
        # Split data
        train_config = self.config.get('training', {})
        df_train, df_val, df_test = self.split_data(
            df,
            train_ratio=train_config.get('train_split', 0.70),
            val_ratio=train_config.get('validation_split', 0.15),
            test_ratio=train_config.get('test_split', 0.15),
            random_seed=train_config.get('random_seed', 42)
        )
        
        # Train models
        self.train_models(df_train, feature_col=feature_col)
        
        # Evaluate models
        self.evaluate_models(df_val, feature_col=feature_col, label_col=label_col)
        
        # Select best model
        best_model, best_model_name = self.select_best_model()
        
        # Save best model
        if model_output_path:
            self.save_best_model(model_output_path)
        
        print("\n" + "=" * 60)
        print("Training Pipeline Complete")
        print("=" * 60)
        
        return best_model, best_model_name

