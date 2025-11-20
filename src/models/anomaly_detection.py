"""
Anomaly Detection Models Implementation.
Implements Isolation Forest, One-Class SVM, and Local Outlier Factor (LOF).
"""
import os
import sys
import numpy as np
import pickle
from typing import Dict, List, Tuple, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, udf, when
from pyspark.sql.types import DoubleType, IntegerType
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import joblib


class AnomalyDetector:
    """Base class for anomaly detection models."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def train(self, X: np.ndarray):
        """Train the model."""
        raise NotImplementedError
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (1 = normal, -1 = anomaly)."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        raise NotImplementedError
        
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (higher = more anomalous)."""
        raise NotImplementedError
        
    def save_model(self, path: str):
        """Save trained model."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        model_dict = {
            'model': self.model,
            'scaler': self.scaler,
            'config': self.config
        }
        joblib.dump(model_dict, path)
        
    def load_model(self, path: str):
        """Load trained model."""
        model_dict = joblib.load(path)
        self.model = model_dict['model']
        self.scaler = model_dict['scaler']
        self.config = model_dict.get('config', {})
        self.is_trained = True


class IsolationForestDetector(AnomalyDetector):
    """Isolation Forest anomaly detector."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        model_config = config.get('isolation_forest', {})
        self.model = IsolationForest(
            n_estimators=model_config.get('n_estimators', 100),
            contamination=model_config.get('contamination', 0.1),
            max_samples=model_config.get('max_samples', 256),
            max_features=model_config.get('max_features', 1.0),
            bootstrap=model_config.get('bootstrap', False),
            random_state=model_config.get('random_state', 42),
            n_jobs=model_config.get('n_jobs', -1)
        )
        
    def train(self, X: np.ndarray):
        """Train Isolation Forest model."""
        print("Training Isolation Forest...")
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled)
        self.is_trained = True
        print("  Isolation Forest training complete")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (1 = normal, -1 = anomaly)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
        
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (negative = more anomalous)."""
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        # Convert to positive scores (higher = more anomalous)
        scores = -scores
        return scores


class OneClassSVMDetector(AnomalyDetector):
    """One-Class SVM anomaly detector."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        model_config = config.get('one_class_svm', {})
        self.model = OneClassSVM(
            nu=model_config.get('nu', 0.1),
            kernel=model_config.get('kernel', 'rbf'),
            gamma=model_config.get('gamma', 'scale'),
            tol=model_config.get('tol', 0.001)
        )
        
    def train(self, X: np.ndarray):
        """Train One-Class SVM model."""
        print("Training One-Class SVM...")
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled)
        self.is_trained = True
        print("  One-Class SVM training complete")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (1 = normal, -1 = anomaly)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
        
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (higher = more anomalous)."""
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        # Convert to positive scores (higher = more anomalous)
        scores = -scores
        return scores


class LOFDetector(AnomalyDetector):
    """Local Outlier Factor (LOF) anomaly detector."""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        model_config = config.get('local_outlier_factor', {})
        self.model = LocalOutlierFactor(
            n_neighbors=model_config.get('n_neighbors', 20),
            contamination=model_config.get('contamination', 0.1),
            algorithm=model_config.get('algorithm', 'auto'),
            leaf_size=model_config.get('leaf_size', 30),
            metric=model_config.get('metric', 'minkowski'),
            p=model_config.get('p', 2),
            novelty=True  # Enable prediction on new data
        )
        
    def train(self, X: np.ndarray):
        """Train LOF model."""
        print("Training Local Outlier Factor...")
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled)
        self.is_trained = True
        print("  Local Outlier Factor training complete")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies (1 = normal, -1 = anomaly)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
        
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (higher = more anomalous)."""
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        # Convert to positive scores (higher = more anomalous)
        scores = -scores
        return scores


class AnomalyDetectionModelFactory:
    """Factory class for creating anomaly detection models."""
    
    @staticmethod
    def create_model(model_name: str, config: Dict) -> AnomalyDetector:
        """Create an anomaly detection model by name."""
        model_name_lower = model_name.lower()
        
        if model_name_lower == 'isolation_forest':
            return IsolationForestDetector(config)
        elif model_name_lower == 'one_class_svm':
            return OneClassSVMDetector(config)
        elif model_name_lower == 'local_outlier_factor' or model_name_lower == 'lof':
            return LOFDetector(config)
        else:
            raise ValueError(f"Unknown model type: {model_name}")


def extract_features_from_spark_df(df: DataFrame, feature_col: str = 'pca_features') -> np.ndarray:
    """Extract feature vectors from Spark DataFrame to NumPy array."""
    print(f"Extracting features from column: {feature_col}")
    
    # Collect feature vectors
    feature_vectors = df.select(feature_col).rdd.map(
        lambda row: row[0].toArray() if hasattr(row[0], 'toArray') else row[0]
    ).collect()
    
    # Convert to NumPy array
    X = np.array(feature_vectors)
    print(f"  Extracted {X.shape[0]:,} samples with {X.shape[1]} features")
    
    return X

