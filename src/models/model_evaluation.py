"""Model Evaluation and Threshold Optimization.

This module implements evaluation metrics and threshold optimization
for anomaly detection models.
"""

import numpy as np
from sklearn.metrics import (
    precision_recall_curve, average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc
)
from typing import Dict, List, Tuple, Optional
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class ModelEvaluator:
    """Evaluate anomaly detection models and optimize thresholds."""
    
    def __init__(self, 
                 y_true: np.ndarray,
                 y_scores: np.ndarray,
                 model_name: str = "model"):
        """Initialize the evaluator.
        
        Args:
            y_true: True binary labels (0 = normal, 1 = anomaly)
            y_scores: Predicted anomaly scores (higher = more anomalous)
            model_name: Name of the model for reporting
        """
        self.y_true = y_true
        self.y_scores = y_scores
        self.model_name = model_name
        self.metrics = {}
        
    def compute_metrics(self, threshold: float = None) -> Dict:
        """Compute evaluation metrics.
        
        Args:
            threshold: Anomaly score threshold (if None, uses optimal threshold)
            
        Returns:
            Dictionary of metrics
        """
        if threshold is None:
            threshold = self.find_optimal_threshold()
        
        y_pred = (self.y_scores >= threshold).astype(int)
        
        metrics = {
            'threshold': threshold,
            'precision': precision_score(self.y_true, y_pred, zero_division=0),
            'recall': recall_score(self.y_true, y_pred, zero_division=0),
            'f1_score': f1_score(self.y_true, y_pred, zero_division=0),
            'true_positives': np.sum((y_pred == 1) & (self.y_true == 1)),
            'false_positives': np.sum((y_pred == 1) & (self.y_true == 0)),
            'false_negatives': np.sum((y_pred == 0) & (self.y_true == 1)),
            'true_negatives': np.sum((y_pred == 0) & (self.y_true == 0)),
        }
        
        # Calculate rates
        if metrics['true_positives'] + metrics['false_positives'] > 0:
            metrics['false_positive_rate'] = metrics['false_positives'] / (
                metrics['false_positives'] + metrics['true_negatives'])
        else:
            metrics['false_positive_rate'] = 0.0
        
        if metrics['false_negatives'] + metrics['true_positives'] > 0:
            metrics['false_negative_rate'] = metrics['false_negatives'] / (
                metrics['false_negatives'] + metrics['true_positives'])
        else:
            metrics['false_negative_rate'] = 0.0
        
        # Precision-Recall AUC
        try:
            metrics['precision_recall_auc'] = average_precision_score(
                self.y_true, self.y_scores)
        except:
            metrics['precision_recall_auc'] = 0.0
        
        # ROC AUC
        try:
            metrics['roc_auc'] = roc_auc_score(self.y_true, self.y_scores)
        except:
            metrics['roc_auc'] = 0.0
        
        self.metrics = metrics
        return metrics
    
    def find_optimal_threshold(self, 
                              metric: str = 'f1_score',
                              search_range: Tuple[float, float] = (0.1, 0.9),
                          n_steps: int = 100) -> float:
        """Find optimal threshold for a given metric.
        
        Args:
            metric: Metric to optimize ('f1_score', 'precision', 'recall', 'f1_score')
            search_range: Range of percentiles to search (min, max)
            n_steps: Number of steps in search
        
        Returns:
            Optimal threshold value
        """
        # Convert percentile range to actual score range
        min_score = np.percentile(self.y_scores, search_range[0] * 100)
        max_score = np.percentile(self.y_scores, search_range[1] * 100)
        
        thresholds = np.linspace(min_score, max_score, n_steps)
        best_threshold = None
        best_score = -np.inf
        
        for threshold in thresholds:
            y_pred = (self.y_scores >= threshold).astype(int)
            
            if metric == 'f1_score':
                score = f1_score(self.y_true, y_pred, zero_division=0)
            elif metric == 'precision':
                score = precision_score(self.y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(self.y_true, y_pred, zero_division=0)
            elif metric == 'precision_recall_auc':
                # Use PR AUC with this threshold
                precision, recall, _ = precision_recall_curve(self.y_true, y_pred)
                score = auc(recall, precision) if len(precision) > 1 else 0.0
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        return best_threshold
    
    def find_threshold_by_cost(self,
                              cost_fp: float = 1.0,
                              cost_fn: float = 1.0,
                              search_range: Tuple[float, float] = (0.1, 0.9),
                              n_steps: int = 100) -> float:
        """Find threshold that minimizes total cost.
        
        Args:
            cost_fp: Cost of false positive
            cost_fn: Cost of false negative
            search_range: Range of percentiles to search
            n_steps: Number of steps in search
        
        Returns:
            Optimal threshold value
        """
        min_score = np.percentile(self.y_scores, search_range[0] * 100)
        max_score = np.percentile(self.y_scores, search_range[1] * 100)
        
        thresholds = np.linspace(min_score, max_score, n_steps)
        best_threshold = None
        best_cost = np.inf
        
        for threshold in thresholds:
            y_pred = (self.y_scores >= threshold).astype(int)
            
            fp = np.sum((y_pred == 1) & (self.y_true == 0))
            fn = np.sum((y_pred == 0) & (self.y_true == 1))
            
            total_cost = cost_fp * fp + cost_fn * fn
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_threshold = threshold
        
        return best_threshold
    
    def plot_precision_recall_curve(self, save_path: Optional[str] = None):
        """Plot Precision-Recall curve.
        
        Args:
            save_path: Path to save the plot
        """
        precision, recall, thresholds = precision_recall_curve(
            self.y_true, self.y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'{self.model_name} (AUC = {self.metrics.get("precision_recall_auc", 0):.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.model_name}')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curve(self, save_path: Optional[str] = None):
        """Plot ROC curve.
        
        Args:
            save_path: Path to save the plot
        """
        fpr, tpr, thresholds = roc_curve(self.y_true, self.y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{self.model_name} (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_score_distribution(self, save_path: Optional[str] = None):
        """Plot distribution of anomaly scores by class.
        
        Args:
            save_path: Path to save the plot
        """
        plt.figure(figsize=(10, 6))
        
        normal_scores = self.y_scores[self.y_true == 0]
        anomaly_scores = self.y_scores[self.y_true == 1]
        
        plt.hist(normal_scores, bins=50, alpha=0.5, label='Normal', density=True)
        plt.hist(anomaly_scores, bins=50, alpha=0.5, label='Anomaly', density=True)
        
        if 'threshold' in self.metrics:
            plt.axvline(self.metrics['threshold'], color='r', 
                       linestyle='--', label=f"Threshold = {self.metrics['threshold']:.3f}")
        
        plt.xlabel('Anomaly Score')
        plt.ylabel('Density')
        plt.title(f'Anomaly Score Distribution - {self.model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


class ModelComparison:
    """Compare multiple anomaly detection models."""
    
    def __init__(self, y_true: np.ndarray):
        """Initialize model comparison.
        
        Args:
            y_true: True binary labels
        """
        self.y_true = y_true
        self.models = {}
        self.evaluators = {}
    
    def add_model(self, model_name: str, y_scores: np.ndarray):
        """Add a model for comparison.
        
        Args:
            model_name: Name of the model
            y_scores: Predicted anomaly scores
        """
        self.models[model_name] = y_scores
        self.evaluators[model_name] = ModelEvaluator(
            self.y_true, y_scores, model_name)
    
    def compare_models(self, 
                      metric: str = 'f1_score',
                      optimize_threshold: bool = True) -> pd.DataFrame:
        """Compare all models.
        
        Args:
            metric: Metric to compare
            optimize_threshold: Whether to optimize threshold for each model
        
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for model_name, evaluator in self.evaluators.items():
            if optimize_threshold:
                threshold = evaluator.find_optimal_threshold(metric=metric)
            else:
                threshold = np.percentile(evaluator.y_scores, 90)  # Use 90th percentile
            
            metrics = evaluator.compute_metrics(threshold=threshold)
            metrics['model_name'] = model_name
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def select_best_model(self, 
                         metric: str = 'f1_score',
                         min_score: float = 0.0) -> Tuple[str, Dict]:
        """Select the best performing model.
        
        Args:
            metric: Metric to use for selection
            min_score: Minimum acceptable score
        
        Returns:
            Tuple of (best_model_name, best_model_metrics)
        """
        comparison_df = self.compare_models(metric=metric)
        
        # Filter by minimum score
        comparison_df = comparison_df[comparison_df[metric] >= min_score]
        
        if len(comparison_df) == 0:
            raise ValueError(f"No model meets minimum {metric} of {min_score}")
        
        # Select best model
        best_idx = comparison_df[metric].idxmax()
        best_row = comparison_df.loc[best_idx]
        
        best_model_name = best_row['model_name']
        best_metrics = best_row.to_dict()
        
        return best_model_name, best_metrics
