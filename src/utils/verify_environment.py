"""Environment verification script for Big Data Anomaly Detection System."""
import sys
import importlib

def check_python_version():
    """Check Python version compatibility."""
    version = sys.version_info
    if version.major == 3 and 8 <= version.minor <= 10:
        print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python version {version.major}.{version.minor}.{version.micro} not supported (require 3.8-3.10)")
        return False

def check_libraries():
    """Check required Python libraries."""
    libraries = {
        'pyspark': 'pyspark',
        'sklearn': 'scikit-learn',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'yaml': 'pyyaml',
        'plotly': 'plotly'
    }
    
    print("\nChecking required libraries:")
    all_ok = True
    for module, package in libraries.items():
        try:
            lib = __import__(module)
            version = getattr(lib, '__version__', 'unknown')
            print(f"  ✓ {package}: {version}")
        except ImportError:
            print(f"  ✗ {package}: MISSING")
            all_ok = False
    return all_ok

def check_spark():
    """Check Spark/PySpark installation."""
    try:
        import pyspark
        from pyspark.sql import SparkSession
        
        print(f"\n✓ PySpark version: {pyspark.__version__}")
        
        # Try to create a Spark session
        try:
            spark = SparkSession.builder \
                .appName("Environment Verification") \
                .master("local[*]") \
                .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse") \
                .getOrCreate()
            
            print(f"✓ Spark version: {spark.version}")
            print(f"✓ Spark master: {spark.sparkContext.master}")
            
            # Test basic Spark functionality
            test_df = spark.range(100)
            count = test_df.count()
            if count == 100:
                print("✓ Spark functionality test: PASSED")
            else:
                print(f"✗ Spark functionality test: FAILED (expected 100, got {count})")
                spark.stop()
                return False
            
            spark.stop()
            return True
            
        except Exception as e:
            print(f"✗ Spark initialization failed: {e}")
            return False
            
    except ImportError:
        print("✗ PySpark not installed")
        return False

def check_hdfs_connection():
    """Check HDFS connection (optional)."""
    try:
        from pyspark.sql import SparkSession
        
        spark = SparkSession.builder \
            .appName("HDFS Check") \
            .master("local[*]") \
            .getOrCreate()
        
        try:
            # Try to read from HDFS
            test_path = "hdfs://localhost:9000/test"
            df = spark.read.parquet(test_path)
            df.limit(1).count()
            print("✓ HDFS connection: OK")
            spark.stop()
            return True
        except Exception as e:
            # HDFS might not be available in local development
            print(f"⚠ HDFS connection: Not available ({e})")
            print("  (This is OK for local development without HDFS)")
            spark.stop()
            return True  # Not a failure for local dev
            
    except Exception as e:
        print(f"⚠ HDFS check skipped: {e}")
        return True  # Not critical for verification

def check_config_files():
    """Check if configuration files exist."""
    import os
    
    config_files = [
        'config/model-config.yaml',
        'config/spark-config/spark-defaults.conf',
        'config/hadoop-config/core-site.xml',
        'config/hadoop-config/hdfs-site.xml'
    ]
    
    print("\nChecking configuration files:")
    all_ok = True
    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"  ✓ {config_file}")
        else:
            print(f"  ✗ {config_file}: MISSING")
            all_ok = False
    return all_ok

def main():
    """Run all verification checks."""
    print("=" * 60)
    print("Environment Verification - Big Data Anomaly Detection System")
    print("=" * 60)
    
    checks = {
        "Python Version": check_python_version(),
        "Python Libraries": check_libraries(),
        "Spark/PySpark": check_spark(),
        "HDFS Connection": check_hdfs_connection(),
        "Configuration Files": check_config_files()
    }
    
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    
    all_passed = True
    for check_name, result in checks.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{check_name}: {status}")
        if not result:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("✓ Environment verification completed successfully!")
        print("=" * 60)
        return 0
    else:
        print("✗ Some checks failed. Please review the errors above.")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    sys.exit(main())

