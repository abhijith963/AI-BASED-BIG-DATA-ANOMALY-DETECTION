"""Anomaly Detection Models Implementation.

This module implements three unsupervised anomaly detection models:
1. Isolation Forest
2. One-Class SVM
3. Local Outlier Factor (LOF)
"""

import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, udf, struct, when
from pyspark.sql.types import DoubleType, IntegerType, BooleanType
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import joblib
import pickle
from typing import Dict, List, Tuple, Optional
import yaml
from pathlib import Path


class AnomalyDetectorBase:
    """Base class for anomaly detection models."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the anomaly detector.
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config or {}
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, features: np.ndarray):
        """Train the model.
        
        Args:
            features: Training features (n_samples, n_features)
        """
        raise NotImplementedError("Subclasses must implement fit method")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict anomaly scores.
        
        Args:
            features: Test features (n_samples, n_features)
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        raise NotImplementedError("Subclasses must implement predict method")
    
    def save(self, path: str):
        """Save the trained model.
        
        Args:
            path: Path to save the model
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted,
            'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, path: str):
        """Load a trained model.
        
        Args:
            path: Path to load the model from
        """
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.is_fitted = model_data['is_fitted']
        self.config = model_data.get('config', {})


class IsolationForestDetector(AnomalyDetectorBase):
    """Isolation Forest anomaly detector."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize Isolation Forest detector.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__(config)
        
        default_config = {
            'n_estimators': 100,
            'contamination': 0.1,
            'max_samples': 256,
            'max_features': 1.0,
            'bootstrap': False,
            'random_state': 42,
            'n_jobs': -1
        }
        
        model_config = self.config.get('isolation_forest', {})
        default_config.update(model_config)
        self.model_config = default_config
    
    def fit(self, features: np.ndarray):
        """Train the Isolation Forest model.
        
        Args:
            features: Training features (n_samples, n_features)
        """
        print("Training Isolation Forest model...")
        print(f"  Training samples: {features.shape[0]:,}")
        print(f"  Features: {features.shape[1]}")
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train model
        self.model = IsolationForest(**self.model_config)
        self.model.fit(features_scaled)
        
        self.is_fitted = True
        print("  Isolation Forest training complete!")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict anomaly scores.
        
        Args:
            features: Test features (n_samples, n_features)
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Normalize features
        features_scaled = self.scaler.transform(features)
        
        # Get anomaly scores (negative scores = anomalies)
        scores = -self.model.score_samples(features_scaled)
        
        return scores


class OneClassSVMDetector(AnomalyDetectorBase):
    """One-Class SVM anomaly detector."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize One-Class SVM detector.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__(config)
        
        default_config = {
            'nu': 0.1,
            'kernel': 'rbf',
            'gamma': 'scale',
            'tol': 0.001
        }
        
        model_config = self.config.get('one_class_svm', {})
        default_config.update(model_config)
        self.model_config = default_config
    
    def fit(self, features: np.ndarray):
        """Train the One-Class SVM model.
        
        Args:
            features: Training features (n_samples, n_features)
        """
        print("Training One-Class SVM model...")
        print(f"  Training samples: {features.shape[0]:,}")
        print(f"  Features: {features.shape[1]}")
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train model
        self.model = OneClassSVM(**self.model_config)
        self.model.fit(features_scaled)
        
        self.is_fitted = True
        print("  One-Class SVM training complete!")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict anomaly scores.
        
        Args:
            features: Test features (n_samples, n_features)
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Normalize features
        features_scaled = self.scaler.transform(features)
        
        # Get decision function (negative = anomalies)
        decision_scores = self.model.decision_function(features_scaled)
        scores = -decision_scores  # Invert so higher = more anomalous
        
        return scores


class LocalOutlierFactorDetector(AnomalyDetectorBase):
    """Local Outlier Factor (LOF) anomaly detector."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize LOF detector.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__(config)
        
        default_config = {
            'n_neighbors': 20,
            'contamination': 0.1,
            'algorithm': 'auto',
            'leaf_size': 30,
            'metric': 'minkowski',
            'p': 2,
            'novelty': True  # Enable prediction on new data
        }
        
        model_config = self.config.get('local_outlier_factor', {})
        default_config.update(model_config)
        self.model_config = default_config
    
    def fit(self, features: np.ndarray):
        """Train the LOF model.
        
        Args:
            features: Training features (n_samples, n_features)
        """
        print("Training Local Outlier Factor (LOF) model...")
        print(f"  Training samples: {features.shape[0]:,}")
        print(f"  Features: {features.shape[1]}")
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train model
        self.model = LocalOutlierFactor(**self.model_config)
        self.model.fit(features_scaled)
        
        self.is_fitted = True
        print("  LOF training complete!")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict anomaly scores.
        
        Args:
            features: Test features (n_samples, n_features)
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Normalize features
        features_scaled = self.scaler.transform(features)
        
        # Get negative outlier factor (higher = more anomalous)
        scores = -self.model.score_samples(features_scaled)
        
        return scores


class AnomalyDetectorFactory:
    """Factory class for creating anomaly detectors."""
    
    @staticmethod
    def create(model_type: str, config: Optional[Dict] = None) -> AnomalyDetectorBase:
        """Create an anomaly detector instance.
        
        Args:
            model_type: Type of detector ('isolation_forest', 'one_class_svm', 'lof')
            config: Model configuration dictionary
            
        Returns:
            AnomalyDetectorBase instance
        """
        model_type = model_type.lower()
        
        if model_type == 'isolation_forest':
            return IsolationForestDetector(config)
        elif model_type == 'one_class_svm':
            return OneClassSVMDetector(config)
        elif model_type == 'lof' or model_type == 'local_outlier_factor':
            return LocalOutlierFactorDetector(config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


def prepare_features_for_training(df: DataFrame, feature_col: str = "pca_features") -> np.ndarray:
    """Extract features from Spark DataFrame for model training.
    
    Args:
        df: Spark DataFrame with features
        feature_col: Name of the feature column (VectorUDT)
        
    Returns:
        NumPy array of features
    """
    # Collect features to driver (for small to medium datasets)
    # For very large datasets, consider distributed training or sampling
    feature_vectors = df.select(feature_col).rdd.map(lambda row: row[0].toArray()).collect()
    
    return np.array(feature_vectors)


def apply_model_to_dataframe(spark: SparkSession, 
                             df: DataFrame, 
                             detector: AnomalyDetectorBase,
                             feature_col: str = "pca_features",
                             output_col: str = "anomaly_score") -> DataFrame:
    """Apply trained anomaly detector to Spark DataFrame.
    
    Args:
        spark: SparkSession instance
        df: Input DataFrame with features
        detector: Trained anomaly detector
        feature_col: Name of the feature column
        output_col: Name of the output column for anomaly scores
        
    Returns:
        DataFrame with anomaly scores added
    """
    # Convert features to NumPy array
    feature_vectors = df.select(feature_col).rdd.map(lambda row: row[0].toArray()).collect()
    features_array = np.array(feature_vectors)
    
    # Predict anomaly scores
    scores = detector.predict(features_array)
    
    # Add scores back to DataFrame
    # Create a new DataFrame with scores
    rows_with_scores = []
    for i, row in enumerate(df.collect()):
        row_dict = row.asDict()
        row_dict[output_col] = float(scores[i])
        rows_with_scores.append(row_dict)
    
    result_df = spark.createDataFrame(rows_with_scores)
    
    return result_df


def apply_model_distributed(spark: SparkSession,
                            df: DataFrame,
                            detector: AnomalyDetectorBase,
                            feature_col: str = "pca_features",
                            output_col: str = "anomaly_score",
                            batch_size: int = 10000) -> DataFrame:
    """Apply model to DataFrame in batches (distributed approach).
    
    Args:
        spark: SparkSession instance
        df: Input DataFrame with features
        detector: Trained anomaly detector
        feature_col: Name of the feature column
        output_col: Name of the output column
        batch_size: Batch size for processing
        
    Returns:
        DataFrame with anomaly scores added
    """
    # Broadcast model (for small models) or use mapPartitions
    # For simplicity, collect features in batches
    
    partitions = df.rdd.glom().collect()
    all_scores = []
    
    for partition in partitions:
        if len(partition) == 0:
            continue
        
        # Extract features from partition
        features_list = []
        row_dicts = []
        
        for row in partition:
            row_dict = row.asDict()
            row_dicts.append(row_dict)
            features_list.append(row_dict[feature_col].toArray())
        
        # Predict
        if features_list:
            features_array = np.array(features_list)
            scores = detector.predict(features_array)
            all_scores.extend(scores.tolist())
    
    # Create result DataFrame
    result_rows = []
    all_rows = df.collect()
    
    for i, (row, score) in enumerate(zip(all_rows, all_scores)):
        row_dict = row.asDict()
        row_dict[output_col] = float(score)
        result_rows.append(row_dict)
    
    result_df = spark.createDataFrame(result_rows)
    
    return result_df



