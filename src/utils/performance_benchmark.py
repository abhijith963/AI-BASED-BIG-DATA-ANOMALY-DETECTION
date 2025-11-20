"""Performance Benchmarking Script.

This module benchmarks the performance of the anomaly detection system
including processing speed, scalability, and model inference time.
"""

import argparse
import time
import numpy as np
from pyspark.sql import SparkSession
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from etl.feature_engineering import FeatureEngineeringPipeline
from models.anomaly_detector import prepare_features_for_training, load_model
import yaml


class PerformanceBenchmark:
    """Benchmark performance metrics for the anomaly detection system."""
    
    def __init__(self, spark: SparkSession):
        """Initialize benchmarker.
        
        Args:
            spark: SparkSession instance
        """
        self.spark = spark
        self.results = {}
    
    def benchmark_data_loading(self, input_path: str, iterations: int = 3):
        """Benchmark data loading performance.
        
        Args:
            input_path: Path to input data
            iterations: Number of iterations to average
        """
        print("\n" + "="*60)
        print("Benchmarking Data Loading")
        print("="*60)
        
        times = []
        record_counts = []
        
        for i in range(iterations):
            start_time = time.time()
            df = self.spark.read.parquet(input_path)
            count = df.count()
            end_time = time.time()
            
            elapsed = end_time - start_time
            times.append(elapsed)
            record_counts.append(count)
            
            print(f"Iteration {i+1}: {count:,} records in {elapsed:.2f}s")
        
        avg_time = np.mean(times)
        avg_records = np.mean(record_counts)
        records_per_second = avg_records / avg_time
        
        self.results['data_loading'] = {
            'avg_time_seconds': avg_time,
            'avg_records': avg_records,
            'records_per_second': records_per_second
        }
        
        print(f"\nAverage: {avg_records:,.0f} records in {avg_time:.2f}s")
        print(f"Processing rate: {records_per_second:,.0f} records/second")
        
        return records_per_second
    
    def benchmark_feature_engineering(self, input_path: str, config_path: str, iterations: int = 2):
        """Benchmark feature engineering performance.
        
        Args:
            input_path: Path to input data
            config_path: Path to configuration file
            iterations: Number of iterations
        """
        print("\n" + "="*60)
        print("Benchmarking Feature Engineering")
        print("="*60)
        
        times = []
        record_counts = []
        
        feature_pipeline = FeatureEngineeringPipeline(self.spark, config_path)
        
        for i in range(iterations):
            start_time = time.time()
            df = feature_pipeline.transform(input_path, cache=False)
            count = df.count()
            end_time = time.time()
            
            elapsed = end_time - start_time
            times.append(elapsed)
            record_counts.append(count)
            
            print(f"Iteration {i+1}: {count:,} records in {elapsed:.2f}s")
        
        avg_time = np.mean(times)
        avg_records = np.mean(record_counts)
        records_per_second = avg_records / avg_time
        
        self.results['feature_engineering'] = {
            'avg_time_seconds': avg_time,
            'avg_records': avg_records,
            'records_per_second': records_per_second
        }
        
        print(f"\nAverage: {avg_records:,.0f} records in {avg_time:.2f}s")
        print(f"Processing rate: {records_per_second:,.0f} records/second")
        
        return records_per_second
    
    def benchmark_model_inference(self, 
                                 model_path: str,
                                 features: np.ndarray,
                                 iterations: int = 5):
        """Benchmark model inference performance.
        
        Args:
            model_path: Path to trained model
            features: Test features array
            iterations: Number of iterations
        """
        print("\n" + "="*60)
        print("Benchmarking Model Inference")
        print("="*60)
        
        # Load model
        detector = load_model(model_path)
        
        times = []
        n_samples = features.shape[0]
        
        for i in range(iterations):
            start_time = time.time()
            scores = detector.predict(features)
            end_time = time.time()
            
            elapsed = end_time - start_time
            times.append(elapsed)
            
            samples_per_second = n_samples / elapsed
            print(f"Iteration {i+1}: {n_samples:,} samples in {elapsed:.4f}s ({samples_per_second:,.0f} samples/s)")
        
        avg_time = np.mean(times)
        samples_per_second = n_samples / avg_time
        
        self.results['model_inference'] = {
            'avg_time_seconds': avg_time,
            'n_samples': n_samples,
            'samples_per_second': samples_per_second
        }
        
        print(f"\nAverage: {n_samples:,} samples in {avg_time:.4f}s")
        print(f"Inference rate: {samples_per_second:,.0f} samples/second")
        
        return samples_per_second
    
    def benchmark_end_to_end(self, 
                            input_path: str,
                            model_path: str,
                            config_path: str):
        """Benchmark end-to-end pipeline performance.
        
        Args:
            input_path: Path to input data
            model_path: Path to trained model
            config_path: Path to configuration file
        """
        print("\n" + "="*60)
        print("Benchmarking End-to-End Pipeline")
        print("="*60)
        
        start_time = time.time()
        
        # Feature engineering
        feature_pipeline = FeatureEngineeringPipeline(self.spark, config_path)
        df = feature_pipeline.transform(input_path, cache=True)
        
        # Extract features
        features = prepare_features_for_training(df, "pca_features")
        
        # Model inference
        detector = load_model(model_path)
        scores = detector.predict(features)
        
        end_time = time.time()
        
        total_time = end_time - start_time
        n_records = df.count()
        records_per_second = n_records / total_time
        
        self.results['end_to_end'] = {
            'total_time_seconds': total_time,
            'n_records': n_records,
            'records_per_second': records_per_second
        }
        
        print(f"Total time: {total_time:.2f}s")
        print(f"Records processed: {n_records:,}")
        print(f"Processing rate: {records_per_second:,.0f} records/second")
        
        # Check if target is met
        target_rate = 100000  # 100k records/second
        if records_per_second >= target_rate:
            print(f"✓ Target rate met: {records_per_second:,.0f} >= {target_rate:,} records/second")
        else:
            print(f"⚠ Target rate not met: {records_per_second:,.0f} < {target_rate:,} records/second")
        
        return records_per_second
    
    def test_scalability(self, input_paths: list, config_path: str):
        """Test scalability with different data sizes.
        
        Args:
            input_paths: List of input paths with increasing data sizes
            config_path: Path to configuration file
        """
        print("\n" + "="*60)
        print("Scalability Test")
        print("="*60)
        
        scalability_results = []
        
        for input_path in input_paths:
            print(f"\nTesting with: {input_path}")
            
            start_time = time.time()
            
            feature_pipeline = FeatureEngineeringPipeline(self.spark, config_path)
            df = feature_pipeline.transform(input_path, cache=False)
            count = df.count()
            
            end_time = time.time()
            
            elapsed = end_time - start_time
            records_per_second = count / elapsed
            
            scalability_results.append({
                'input_path': input_path,
                'n_records': count,
                'time_seconds': elapsed,
                'records_per_second': records_per_second
            })
            
            print(f"  Records: {count:,}, Time: {elapsed:.2f}s, Rate: {records_per_second:,.0f} rec/s")
        
        self.results['scalability'] = scalability_results
        
        # Check linear scalability
        if len(scalability_results) >= 2:
            rates = [r['records_per_second'] for r in scalability_results]
            if np.std(rates) / np.mean(rates) < 0.2:  # Within 20% variance
                print("\n✓ Scalability appears linear (rates are consistent)")
            else:
                print("\n⚠ Scalability may not be linear (rates vary significantly)")
        
        return scalability_results
    
    def generate_report(self, output_path: str):
        """Generate benchmark report.
        
        Args:
            output_path: Path to save the report
        """
        import json
        
        report = {
            'benchmark_results': self.results,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nBenchmark report saved to {output_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("Benchmark Summary")
        print("="*60)
        
        if 'data_loading' in self.results:
            r = self.results['data_loading']
            print(f"Data Loading: {r['records_per_second']:,.0f} records/sec")
        
        if 'feature_engineering' in self.results:
            r = self.results['feature_engineering']
            print(f"Feature Engineering: {r['records_per_second']:,.0f} records/sec")
        
        if 'model_inference' in self.results:
            r = self.results['model_inference']
            print(f"Model Inference: {r['samples_per_second']:,.0f} samples/sec")
        
        if 'end_to_end' in self.results:
            r = self.results['end_to_end']
            print(f"End-to-End: {r['records_per_second']:,.0f} records/sec")
            target_rate = 100000
            if r['records_per_second'] >= target_rate:
                print(f"✓ Performance target met: >= {target_rate:,} records/sec")
            else:
                print(f"⚠ Performance target not met: < {target_rate:,} records/sec")


def main():
    """Main benchmarking function."""
    parser = argparse.ArgumentParser(description="Performance Benchmarking")
    parser.add_argument("--input", type=str, required=True,
                       help="Path to input data")
    parser.add_argument("--model", type=str,
                       help="Path to trained model (for inference benchmark)")
    parser.add_argument("--config", type=str, default="config/model-config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output", type=str, default="reports/benchmark_results.json",
                       help="Output path for benchmark report")
    parser.add_argument("--benchmark", type=str, nargs="+",
                       choices=["data_loading", "feature_engineering", "inference", 
                               "end_to_end", "scalability", "all"],
                       default=["all"],
                       help="Benchmarks to run")
    
    args = parser.parse_args()
    
    # Create Spark session
    spark = SparkSession.builder.appName("PerformanceBenchmark").getOrCreate()
    
    benchmark = PerformanceBenchmark(spark)
    
    # Run benchmarks
    if "all" in args.benchmark or "data_loading" in args.benchmark:
        benchmark.benchmark_data_loading(args.input)
    
    if "all" in args.benchmark or "feature_engineering" in args.benchmark:
        benchmark.benchmark_feature_engineering(args.input, args.config)
    
    if ("all" in args.benchmark or "inference" in args.benchmark) and args.model:
        from etl.feature_engineering import FeatureEngineeringPipeline
        feature_pipeline = FeatureEngineeringPipeline(spark, args.config)
        df = feature_pipeline.transform(args.input, cache=True)
        features = prepare_features_for_training(df, "pca_features")
        benchmark.benchmark_model_inference(args.model, features)
    
    if ("all" in args.benchmark or "end_to_end" in args.benchmark) and args.model:
        benchmark.benchmark_end_to_end(args.input, args.model, args.config)
    
    # Generate report
    benchmark.generate_report(args.output)
    
    spark.stop()


if __name__ == "__main__":
    main()



