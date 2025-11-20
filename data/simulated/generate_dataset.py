"""Dataset simulation script for Big Data Anomaly Detection System.

This script generates realistic financial transaction data with injected anomalies
for training and testing anomaly detection models.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import Dict, List, Tuple
import argparse
import os
from pathlib import Path

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)


class TransactionDataGenerator:
    """Generate realistic financial transaction data with anomalies."""
    
    def __init__(self, 
                 n_customers: int = 1000000,
                 n_merchants: int = 50000,
                 anomaly_rate: float = 0.05,
                 start_date: str = "2022-01-01",
                 end_date: str = "2024-01-01"):
        """Initialize the data generator.
        
        Args:
            n_customers: Number of unique customers
            n_merchants: Number of unique merchants
            anomaly_rate: Proportion of transactions that are anomalies
            start_date: Start date for transactions
            end_date: End date for transactions
        """
        self.n_customers = n_customers
        self.n_merchants = n_merchants
        self.anomaly_rate = anomaly_rate
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.end_date = datetime.strptime(end_date, "%Y-%m-%d")
        self.date_range = (self.end_date - self.start_date).days
        
        # Customer segments
        self.segments = ["retail", "premium", "enterprise"]
        self.segment_probs = [0.70, 0.25, 0.05]
        
        # Initialize customer profiles
        self.customer_profiles = self._generate_customer_profiles()
        self.merchant_profiles = self._generate_merchant_profiles()
        
    def _generate_customer_profiles(self) -> Dict:
        """Generate customer profiles with different characteristics."""
        profiles = {}
        
        for i in range(self.n_customers):
            segment = np.random.choice(self.segments, p=self.segment_probs)
            
            # Segment-specific parameters
            if segment == "retail":
                base_amount_mean = 50
                base_amount_std = 100
                transaction_freq = np.random.poisson(5)  # transactions per month
            elif segment == "premium":
                base_amount_mean = 200
                base_amount_std = 500
                transaction_freq = np.random.poisson(10)
            else:  # enterprise
                base_amount_mean = 5000
                base_amount_std = 10000
                transaction_freq = np.random.poisson(20)
            
            # Geographic location
            countries = ["US", "GB", "DE", "FR", "CA", "AU", "JP", "IN", "CN", "BR"]
            country_probs = [0.40, 0.15, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02]
            country = np.random.choice(countries, p=country_probs)
            
            # Payment preferences
            payment_methods = ["credit_card", "debit_card", "cash", "wire_transfer"]
            primary_payment = np.random.choice(payment_methods, p=[0.50, 0.30, 0.15, 0.05])
            
            profiles[f"CUST_{i:06d}"] = {
                "segment": segment,
                "base_amount_mean": base_amount_mean,
                "base_amount_std": base_amount_std,
                "transaction_freq": transaction_freq,
                "country": country,
                "primary_payment": primary_payment,
                "merchant_categories": set(np.random.choice(range(100), size=10)),  # Preferred categories
                "transaction_history": []  # Will store transaction locations for anomaly detection
            }
        
        return profiles
    
    def _generate_merchant_profiles(self) -> Dict:
        """Generate merchant profiles."""
        profiles = {}
        merchant_categories = [f"MCC_{i:03d}" for i in range(100)]
        
        for i in range(self.n_merchants):
            profiles[f"MERCH_{i:05d}"] = {
                "category": np.random.choice(merchant_categories),
                "country": np.random.choice(["US", "GB", "DE", "FR", "CA", "AU", "JP"]),
            }
        
        return profiles
    
    def _generate_transaction_amount(self, customer_id: str) -> float:
        """Generate transaction amount based on customer profile."""
        profile = self.customer_profiles[customer_id]
        mean = profile["base_amount_mean"]
        std = profile["base_amount_std"]
        
        # Use log-normal distribution for realistic amounts
        amount = np.random.lognormal(np.log(mean), np.log(1 + std/mean))
        return max(0.01, round(amount, 2))
    
    def _generate_timestamp(self, customer_id: str) -> datetime:
        """Generate transaction timestamp with realistic patterns."""
        profile = self.customer_profiles[customer_id]
        
        # Generate random day within date range
        days_offset = random.randint(0, self.date_range)
        date = self.start_date + timedelta(days=days_offset)
        
        # Generate hour with realistic shopping patterns
        # Peak hours: 9 AM - 8 PM (higher probability)
        hour_weights = [0.02, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03, 0.04, 0.06, 0.07, 0.07,  # 0-10
                       0.08, 0.08, 0.07, 0.08, 0.09, 0.10, 0.09, 0.08, 0.07, 0.05, 0.03, 0.02, 0.01]  # 11-23
        
        # Normalize weights to sum to 1
        hour_weights = np.array(hour_weights)
        hour_weights = hour_weights / hour_weights.sum()
        
        hour = np.random.choice(24, p=hour_weights)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        
        return date.replace(hour=hour, minute=minute, second=second)
    
    def _inject_anomaly(self, transaction: Dict, customer_id: str) -> Tuple[Dict, str]:
        """Inject anomaly into transaction based on anomaly type.
        
        Returns:
            Tuple of (modified_transaction, anomaly_type)
        """
        anomaly_type = np.random.choice(
            ["extreme_amount", "temporal", "geographic", "behavioral", "statistical"],
            p=[0.30, 0.25, 0.20, 0.15, 0.10]
        )
        
        profile = self.customer_profiles[customer_id]
        
        if anomaly_type == "extreme_amount":
            # Extreme high-value transaction
            transaction["amount"] = profile["base_amount_mean"] * np.random.uniform(10, 50)
            transaction["amount_usd"] = transaction["amount"]
            transaction["anomaly_severity"] = min(1.0, transaction["amount"] / (profile["base_amount_mean"] * 100))
            
        elif anomaly_type == "temporal":
            # Off-hours transaction (especially for enterprise customers)
            if profile["segment"] == "enterprise":
                transaction["hour_of_day"] = random.choice([0, 1, 2, 3, 4])
            else:
                transaction["hour_of_day"] = random.choice([0, 1, 2, 3, 4, 5, 6])
            transaction["is_weekend"] = True if transaction["day_of_week"] in [6, 7] else False
            transaction["anomaly_severity"] = 0.7
            
        elif anomaly_type == "geographic":
            # Unusual country
            unusual_countries = ["RU", "CN", "TR", "SA", "AE", "SG"]
            transaction["country_code"] = random.choice(unusual_countries)
            if customer_id not in profile["transaction_history"]:
                profile["transaction_history"] = []
            transaction["anomaly_severity"] = 0.8
            
        elif anomaly_type == "behavioral":
            # Unusual merchant category or payment method
            if random.random() < 0.5:
                # Unusual merchant category
                unusual_categories = set(range(100)) - profile["merchant_categories"]
                if unusual_categories:
                    unusual_category = random.choice(list(unusual_categories))
                    merchant_id = random.choice(list(self.merchant_profiles.keys()))
                    transaction["merchant_category"] = f"MCC_{unusual_category:03d}"
            else:
                # Unusual payment method
                payment_methods = ["credit_card", "debit_card", "cash", "wire_transfer"]
                unusual_payments = [p for p in payment_methods if p != profile["primary_payment"]]
                transaction["payment_method"] = random.choice(unusual_payments)
            transaction["anomaly_severity"] = 0.6
            
        else:  # statistical
            # Statistical outlier (Z-score > 3)
            transaction["amount"] = profile["base_amount_mean"] + (4 * profile["base_amount_std"])
            transaction["amount_usd"] = transaction["amount"]
            transaction["anomaly_severity"] = 0.9
        
        transaction["is_anomaly"] = True
        transaction["anomaly_type"] = anomaly_type
        return transaction, anomaly_type
    
    def generate_transactions(self, n_transactions: int) -> pd.DataFrame:
        """Generate batch of transactions.
        
        Args:
            n_transactions: Number of transactions to generate
            
        Returns:
            DataFrame with transaction data
        """
        transactions = []
        n_anomalies = int(n_transactions * self.anomaly_rate)
        
        customer_ids = list(self.customer_profiles.keys())
        merchant_ids = list(self.merchant_profiles.keys())
        
        for i in range(n_transactions):
            # Select customer and merchant
            customer_id = random.choice(customer_ids)
            merchant_id = random.choice(merchant_ids)
            profile = self.customer_profiles[customer_id]
            merchant = self.merchant_profiles[merchant_id]
            
            # Generate timestamp
            timestamp = self._generate_timestamp(customer_id)
            
            # Generate transaction
            transaction = {
                "transaction_id": f"TXN_{i:010d}",
                "customer_id": customer_id,
                "merchant_id": merchant_id,
                "account_id": f"ACC_{customer_id}",
                "timestamp": timestamp,
                "date": timestamp.date(),
                "transaction_type": np.random.choice(["purchase", "withdrawal", "deposit", "transfer"], 
                                                    p=[0.70, 0.15, 0.10, 0.05]),
                "payment_method": profile["primary_payment"] if random.random() > 0.2 else np.random.choice(
                    ["credit_card", "debit_card", "cash", "wire_transfer"]),
                "currency": "USD",
                "amount": self._generate_transaction_amount(customer_id),
                "amount_usd": 0,  # Will be set same as amount for USD
                "country_code": profile["country"] if random.random() > 0.1 else merchant["country"],
                "city": f"City_{random.randint(1, 1000)}",
                "latitude": np.random.uniform(-90, 90),
                "longitude": np.random.uniform(-180, 180),
                "ip_address": f"{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}",
                "customer_age": np.random.randint(18, 80),
                "customer_segment": profile["segment"],
                "customer_lifetime_value": profile["base_amount_mean"] * np.random.uniform(100, 1000),
                "account_age_days": np.random.randint(30, 3650),
                "hour_of_day": timestamp.hour,
                "day_of_week": timestamp.weekday() + 1,
                "month": timestamp.month,
                "is_weekend": timestamp.weekday() >= 5,
                "days_since_last_transaction": np.random.randint(0, 30),
                "merchant_category": merchant["category"],
                "device_type": np.random.choice(["mobile", "desktop", "tablet", "ATM"], 
                                               p=[0.50, 0.30, 0.15, 0.05]),
                "channel": np.random.choice(["online", "in_store", "phone", "ATM"],
                                           p=[0.60, 0.30, 0.08, 0.02]),
                "is_anomaly": False,
                "anomaly_type": None,
                "anomaly_severity": 0.0,
                "created_at": datetime.now(),
                "source": "simulated"
            }
            
            transaction["amount_usd"] = transaction["amount"]
            
            # Inject anomaly if needed
            if i < n_anomalies or random.random() < self.anomaly_rate:
                transaction, _ = self._inject_anomaly(transaction, customer_id)
            
            transactions.append(transaction)
            
            # Update customer history for geographic anomaly detection
            if transaction["is_anomaly"] or random.random() < 0.1:
                if len(profile["transaction_history"]) < 10:
                    profile["transaction_history"].append({
                        "country": transaction["country_code"],
                        "timestamp": timestamp
                    })
        
        df = pd.DataFrame(transactions)
        
        # Add derived features
        df["time_of_day_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["time_of_day_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        
        return df


def save_to_parquet(df: pd.DataFrame, output_path: str, partition_by: str = "date"):
    """Save DataFrame to Parquet format, optionally partitioned.
    
    Args:
        df: DataFrame to save
        output_path: Output directory path
        partition_by: Column to partition by (e.g., 'date')
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if partition_by:
        for date, group in df.groupby(partition_by):
            date_str = str(date) if isinstance(date, pd.Timestamp) else str(date)
            partition_path = output_path / f"{partition_by}={date_str}"
            partition_path.mkdir(parents=True, exist_ok=True)
            group.drop(columns=[partition_by]).to_parquet(
                partition_path / "data.parquet",
                index=False,
                compression="snappy"
            )
    else:
        df.to_parquet(output_path / "data.parquet", index=False, compression="snappy")


def main():
    """Main function to generate dataset."""
    parser = argparse.ArgumentParser(description="Generate simulated transaction dataset")
    parser.add_argument("--records", type=int, default=1000000, help="Number of records to generate")
    parser.add_argument("--output", type=str, default="data/simulated", help="Output directory")
    parser.add_argument("--format", type=str, default="parquet", choices=["parquet", "csv"], help="Output format")
    parser.add_argument("--compression", type=str, default="snappy", help="Compression algorithm")
    parser.add_argument("--partitions", type=int, default=10, help="Number of date partitions")
    parser.add_argument("--customers", type=int, default=1000000, help="Number of unique customers")
    parser.add_argument("--merchants", type=int, default=50000, help="Number of unique merchants")
    parser.add_argument("--anomaly-rate", type=float, default=0.05, help="Anomaly rate (0.0-1.0)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Big Data Anomaly Detection - Dataset Generator")
    print("=" * 60)
    print(f"Generating {args.records:,} transactions...")
    print(f"Customers: {args.customers:,}")
    print(f"Merchants: {args.merchants:,}")
    print(f"Anomaly rate: {args.anomaly_rate:.1%}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    # Initialize generator
    generator = TransactionDataGenerator(
        n_customers=args.customers,
        n_merchants=args.merchants,
        anomaly_rate=args.anomaly_rate
    )
    
    # Generate transactions in batches to manage memory
    batch_size = min(100000, args.records)
    all_transactions = []
    
    for batch_num in range(0, args.records, batch_size):
        batch_size_actual = min(batch_size, args.records - batch_num)
        print(f"Generating batch {batch_num // batch_size + 1} ({batch_size_actual:,} transactions)...")
        
        batch_df = generator.generate_transactions(batch_size_actual)
        all_transactions.append(batch_df)
        
        # Save intermediate batches if dataset is large
        if args.records > 1000000 and len(all_transactions) % 10 == 0:
            combined_df = pd.concat(all_transactions, ignore_index=True)
            save_to_parquet(combined_df, args.output, partition_by="date")
            all_transactions = []
            print(f"  Saved intermediate batch to {args.output}")
    
    # Combine all transactions
    print("Combining all transactions...")
    df = pd.concat(all_transactions, ignore_index=True)
    
    # Save final dataset
    print(f"Saving dataset to {args.output}...")
    if args.format == "parquet":
        save_to_parquet(df, args.output, partition_by="date")
    else:
        df.to_csv(f"{args.output}/data.csv", index=False)
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"Total transactions: {len(df):,}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Anomalies: {df['is_anomaly'].sum():,} ({df['is_anomaly'].mean():.2%})")
    print(f"Average amount: ${df['amount'].mean():.2f}")
    print(f"Median amount: ${df['amount'].median():.2f}")
    print("\nAnomaly distribution:")
    print(df[df['is_anomaly']]['anomaly_type'].value_counts())
    print("=" * 60)
    print("Dataset generation complete!")


if __name__ == "__main__":
    main()
