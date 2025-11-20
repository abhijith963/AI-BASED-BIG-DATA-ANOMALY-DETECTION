"""Anomaly Visualization and Reporting Module.

This module provides visualization and reporting capabilities for
detected anomalies using Matplotlib, Seaborn, and Plotly.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class AnomalyReporter:
    """Generate anomaly detection reports and visualizations."""
    
    def __init__(self, df: pd.DataFrame):
        """Initialize the reporter.
        
        Args:
            df: DataFrame with anomaly predictions
        """
        self.df = df
        self.output_dir = Path("reports")
        self.output_dir.mkdir(exist_ok=True)
    
    def plot_anomaly_distribution(self, save_path: Optional[str] = None):
        """Plot distribution of anomaly scores.
        
        Args:
            save_path: Path to save the plot
        """
        if 'anomaly_score' not in self.df.columns:
            print("Warning: 'anomaly_score' column not found")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Score distribution
        axes[0].hist(self.df['anomaly_score'], bins=50, alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Anomaly Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Anomaly Scores')
        axes[0].grid(True, alpha=0.3)
        
        # If threshold exists, add vertical line
        if 'threshold' in self.df.columns.unique():
            threshold = self.df['threshold'].iloc[0]
            axes[0].axvline(threshold, color='r', linestyle='--', 
                           label=f'Threshold = {threshold:.3f}')
            axes[0].legend()
        
        # Distribution by predicted class
        if 'is_anomaly_predicted' in self.df.columns:
            normal_scores = self.df[self.df['is_anomaly_predicted'] == False]['anomaly_score']
            anomaly_scores = self.df[self.df['is_anomaly_predicted'] == True]['anomaly_score']
            
            axes[1].hist(normal_scores, bins=30, alpha=0.5, label='Normal', 
                        color='blue', edgecolor='black')
            axes[1].hist(anomaly_scores, bins=30, alpha=0.5, label='Anomaly', 
                        color='red', edgecolor='black')
            axes[1].set_xlabel('Anomaly Score')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Anomaly Score Distribution by Class')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = self.output_dir / "anomaly_distribution.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        print(f"Saved distribution plot to {save_path}")
    
    def plot_time_series_anomalies(self, 
                                   time_col: str = "timestamp",
                                   value_col: str = "amount",
                                   save_path: Optional[str] = None):
        """Plot time series with anomalies highlighted.
        
        Args:
            time_col: Name of the time column
            value_col: Name of the value column to plot
            save_path: Path to save the plot
        """
        if time_col not in self.df.columns or value_col not in self.df.columns:
            print(f"Warning: Required columns not found: {time_col}, {value_col}")
            return
        
        # Sample data if too large
        df_plot = self.df.sample(min(10000, len(self.df))) if len(self.df) > 10000 else self.df.copy()
        
        # Sort by time
        df_plot = df_plot.sort_values(time_col)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot normal points
        normal_mask = df_plot.get('is_anomaly_predicted', pd.Series([False] * len(df_plot))) == False
        if normal_mask.any():
            ax.scatter(df_plot.loc[normal_mask, time_col], 
                      df_plot.loc[normal_mask, value_col],
                      alpha=0.5, s=10, color='blue', label='Normal')
        
        # Plot anomalies
        anomaly_mask = df_plot.get('is_anomaly_predicted', pd.Series([False] * len(df_plot))) == True
        if anomaly_mask.any():
            ax.scatter(df_plot.loc[anomaly_mask, time_col], 
                      df_plot.loc[anomaly_mask, value_col],
                      alpha=0.8, s=50, color='red', marker='x', label='Anomaly')
        
        ax.set_xlabel('Time')
        ax.set_ylabel(value_col.title())
        ax.set_title('Time Series with Detected Anomalies')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = self.output_dir / "time_series_anomalies.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        print(f"Saved time series plot to {save_path}")
    
    def plot_feature_importance(self, feature_cols: List[str], save_path: Optional[str] = None):
        """Plot feature importance for anomalies (if available).
        
        Args:
            feature_cols: List of feature column names
            save_path: Path to save the plot
        """
        # This is a simplified version - full implementation would use SHAP or similar
        if not feature_cols or not all(col in self.df.columns for col in feature_cols):
            print("Warning: Feature columns not found")
            return
        
        if 'is_anomaly_predicted' not in self.df.columns:
            print("Warning: Anomaly predictions not found")
            return
        
        # Compute mean values by anomaly status
        normal_df = self.df[self.df['is_anomaly_predicted'] == False][feature_cols]
        anomaly_df = self.df[self.df['is_anomaly_predicted'] == True][feature_cols]
        
        normal_means = normal_df.mean()
        anomaly_means = anomaly_df.mean()
        
        # Compute differences
        differences = (anomaly_means - normal_means).abs().sort_values(ascending=True)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, max(8, len(feature_cols) * 0.3)))
        
        y_pos = np.arange(len(differences))
        ax.barh(y_pos, differences.values)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(differences.index)
        ax.set_xlabel('Absolute Difference in Mean Value')
        ax.set_title('Feature Importance for Anomaly Detection')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = self.output_dir / "feature_importance.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        print(f"Saved feature importance plot to {save_path}")
    
    def plot_anomaly_heatmap(self, 
                            categorical_cols: List[str],
                            save_path: Optional[str] = None):
        """Plot heatmap of anomaly rates by categorical features.
        
        Args:
            categorical_cols: List of categorical column names
            save_path: Path to save the plot
        """
        if not categorical_cols or not all(col in self.df.columns for col in categorical_cols):
            print("Warning: Categorical columns not found")
            return
        
        if 'is_anomaly_predicted' not in self.df.columns:
            print("Warning: Anomaly predictions not found")
            return
        
        # Compute anomaly rates by category
        heatmap_data = []
        
        for col_name in categorical_cols[:4]:  # Limit to 4 columns
            if col_name in self.df.columns:
                rates = self.df.groupby(col_name)['is_anomaly_predicted'].mean()
                heatmap_data.append(rates)
        
        if heatmap_data:
            heatmap_df = pd.DataFrame(heatmap_data).T
            
            fig, ax = plt.subplots(figsize=(12, max(8, len(heatmap_df) * 0.3)))
            
            sns.heatmap(heatmap_df, annot=True, fmt='.2%', cmap='YlOrRd', 
                       cbar_kws={'label': 'Anomaly Rate'}, ax=ax)
            ax.set_title('Anomaly Rate by Category')
            ax.set_xlabel('Category')
            ax.set_ylabel('Values')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            else:
                save_path = self.output_dir / "anomaly_heatmap.png"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
            plt.close()
            print(f"Saved heatmap to {save_path}")
    
    def generate_report(self, output_path: Optional[str] = None):
        """Generate comprehensive anomaly detection report.
        
        Args:
            output_path: Path to save the report
        """
        print("Generating anomaly detection report...")
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("Anomaly Detection Report")
        report_lines.append("=" * 60)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Summary statistics
        report_lines.append("Summary Statistics")
        report_lines.append("-" * 60)
        total_records = len(self.df)
        report_lines.append(f"Total records: {total_records:,}")
        
        if 'is_anomaly_predicted' in self.df.columns:
            n_anomalies = self.df['is_anomaly_predicted'].sum()
            anomaly_rate = n_anomalies / total_records * 100
            report_lines.append(f"Anomalies detected: {n_anomalies:,} ({anomaly_rate:.2f}%)")
            report_lines.append(f"Normal records: {total_records - n_anomalies:,} ({100 - anomaly_rate:.2f}%)")
        
        report_lines.append("")
        
        # Anomaly score statistics
        if 'anomaly_score' in self.df.columns:
            report_lines.append("Anomaly Score Statistics")
            report_lines.append("-" * 60)
            score_stats = self.df['anomaly_score'].describe()
            for stat, value in score_stats.items():
                report_lines.append(f"{stat:15s}: {value:>10.4f}")
            report_lines.append("")
        
        # Top anomalies
        if 'anomaly_score' in self.df.columns and 'is_anomaly_predicted' in self.df.columns:
            top_anomalies = self.df.nlargest(10, 'anomaly_score')[
                ['anomaly_score', 'is_anomaly_predicted'] + 
                [c for c in self.df.columns if c not in ['anomaly_score', 'is_anomaly_predicted']][:5]
            ]
            
            report_lines.append("Top 10 Anomalies (by score)")
            report_lines.append("-" * 60)
            report_lines.append(top_anomalies.to_string(index=False))
            report_lines.append("")
        
        report_lines.append("=" * 60)
        
        report_text = "\n".join(report_lines)
        
        # Save report
        if output_path is None:
            output_path = self.output_dir / f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(f"Report saved to {output_path}")
        print("\n" + report_text)
        
        return report_text
    
    def create_interactive_dashboard(self, output_path: Optional[str] = None):
        """Create interactive Plotly dashboard.
        
        Args:
            output_path: Path to save the HTML dashboard
        """
        if 'anomaly_score' not in self.df.columns:
            print("Warning: 'anomaly_score' column not found")
            return
        
        # Sample data for dashboard (if too large)
        df_dash = self.df.sample(min(5000, len(self.df))) if len(self.df) > 5000 else self.df.copy()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Anomaly Score Distribution', 
                          'Anomalies Over Time',
                          'Anomaly Rate by Category',
                          'Score vs Amount'),
            specs=[[{"type": "histogram"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # Histogram
        if 'is_anomaly_predicted' in df_dash.columns:
            normal_scores = df_dash[df_dash['is_anomaly_predicted'] == False]['anomaly_score']
            anomaly_scores = df_dash[df_dash['is_anomaly_predicted'] == True]['anomaly_score']
            
            fig.add_trace(go.Histogram(x=normal_scores, name='Normal', opacity=0.7), row=1, col=1)
            fig.add_trace(go.Histogram(x=anomaly_scores, name='Anomaly', opacity=0.7), row=1, col=1)
        else:
            fig.add_trace(go.Histogram(x=df_dash['anomaly_score'], name='All'), row=1, col=1)
        
        # Time series (if timestamp available)
        if 'timestamp' in df_dash.columns:
            if 'is_anomaly_predicted' in df_dash.columns:
                normal_df = df_dash[df_dash['is_anomaly_predicted'] == False]
                anomaly_df = df_dash[df_dash['is_anomaly_predicted'] == True]
                
                fig.add_trace(go.Scatter(x=normal_df['timestamp'], y=normal_df['anomaly_score'],
                                        mode='markers', name='Normal', opacity=0.5), row=1, col=2)
                fig.add_trace(go.Scatter(x=anomaly_df['timestamp'], y=anomaly_df['anomaly_score'],
                                        mode='markers', name='Anomaly', opacity=0.8), row=1, col=2)
        
        # Category bar chart
        if 'customer_segment' in df_dash.columns and 'is_anomaly_predicted' in df_dash.columns:
            rates = df_dash.groupby('customer_segment')['is_anomaly_predicted'].mean()
            fig.add_trace(go.Bar(x=rates.index, y=rates.values, name='Anomaly Rate'), row=2, col=1)
        
        # Scatter plot
        if 'amount' in df_dash.columns:
            fig.add_trace(go.Scatter(x=df_dash['amount'], y=df_dash['anomaly_score'],
                                    mode='markers', name='All', opacity=0.5), row=2, col=2)
        
        fig.update_layout(height=800, title_text="Anomaly Detection Dashboard", showlegend=True)
        
        # Save
        if output_path is None:
            output_path = self.output_dir / f"anomaly_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
        
        print(f"Interactive dashboard saved to {output_path}")
