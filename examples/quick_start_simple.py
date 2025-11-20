"""Quick Start Example - Simple Version (No Spark Required).

This is the simplest deployment option - uses scikit-learn directly
without Spark, perfect for quick testing and small datasets.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# Add parent directory to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

print("=" * 60)
print("Quick Start: Anomaly Detection (Simple Version)")
print("=" * 60)

# Step 1: Generate sample data
print("\nStep 1: Generating sample data...")
from data.simulated.generate_dataset import TransactionDataGenerator

generator = TransactionDataGenerator(
    n_customers=1000,
    n_merchants=100,
    anomaly_rate=0.05
)

# Generate small dataset
df_sample = generator.generate_transactions(10000)
print(f"  Generated {len(df_sample):,} transactions")
print(f"  Anomalies in dataset: {df_sample['is_anomaly'].sum():,} ({df_sample['is_anomaly'].mean()*100:.2f}%)")

# Step 2: Prepare features (simple feature engineering)
print("\nStep 2: Preparing features...")

# Select numerical features
feature_cols = [
    'amount', 'amount_usd', 'customer_lifetime_value', 'account_age_days',
    'days_since_last_transaction', 'hour_of_day', 'day_of_week', 'month',
    'customer_age', 'latitude', 'longitude'
]

# Filter to columns that exist
available_features = [col for col in feature_cols if col in df_sample.columns]
X = df_sample[available_features].fillna(0).values
y = df_sample['is_anomaly'].values

print(f"  Using {len(available_features)} features")
print(f"  Feature columns: {', '.join(available_features[:5])}...")

# Step 3: Normalize features
print("\nStep 3: Normalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("  Features normalized")

# Step 4: Train Isolation Forest model
print("\nStep 4: Training Isolation Forest model...")
print("  This may take a minute...")

model = IsolationForest(
    n_estimators=100,
    contamination=0.1,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)
print("  Model trained successfully!")

# Step 5: Predict anomalies
print("\nStep 5: Detecting anomalies...")
anomaly_scores = -model.score_samples(X_scaled)  # Negative because lower = more anomalous

# Use 90th percentile as threshold
threshold = np.percentile(anomaly_scores, 90)
predictions = (anomaly_scores >= threshold).astype(int)

n_anomalies = predictions.sum()
print(f"  Detected {n_anomalies:,} anomalies ({n_anomalies/len(predictions)*100:.2f}%)")

# Step 6: Evaluate results
print("\nStep 6: Evaluating results...")
print("\nPerformance Metrics:")
print(classification_report(
    y, predictions,
    target_names=['Normal', 'Anomaly'],
    zero_division=0
))

# Add results to dataframe
df_results = df_sample.copy()
df_results['anomaly_score'] = anomaly_scores
df_results['is_anomaly_predicted'] = predictions.astype(bool)

# Step 7: Save results
print("\nStep 7: Saving results...")
output_dir = Path("data/demo")
output_dir.mkdir(parents=True, exist_ok=True)

# Save to CSV (easier to open)
output_path = output_dir / "results.csv"
df_results.to_csv(output_path, index=False)
print(f"  Results saved to: {output_path}")

# Step 8: Generate summary report
print("\n" + "=" * 60)
print("Summary Report")
print("=" * 60)
print(f"Total records: {len(df_results):,}")
print(f"True anomalies: {df_results['is_anomaly'].sum():,}")
print(f"Detected anomalies: {df_results['is_anomaly_predicted'].sum():,}")
print(f"Average anomaly score: {df_results['anomaly_score'].mean():.4f}")
print(f"Threshold used: {threshold:.4f}")

# Show top anomalies
print("\nTop 10 Anomalies (by score):")
top_anomalies = df_results.nlargest(10, 'anomaly_score')[
    ['transaction_id', 'amount', 'anomaly_score', 'is_anomaly', 'is_anomaly_predicted']
]
print(top_anomalies.to_string(index=False))

print("\n" + "=" * 60)
print("Quick Start Complete!")
print("=" * 60)
print(f"\nResults saved to: {output_path}")
print("\nTo view results:")
print(f"  import pandas as pd")
print(f"  df = pd.read_csv('{output_path}')")
print(f"  print(df.head())")


