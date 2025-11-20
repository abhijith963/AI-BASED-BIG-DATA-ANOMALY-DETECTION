#!/bin/bash
# Deployment script for Big Data Anomaly Detection System

set -e  # Exit on error

echo "========================================="
echo "Big Data Anomaly Detection - Deployment"
echo "========================================="

# Configuration
SPARK_MASTER="${SPARK_MASTER:-spark://localhost:7077}"
MODEL_PATH="${MODEL_PATH:-models}"
DEPLOYMENT_ENV="${DEPLOYMENT_ENV:-production}"

# Check prerequisites
echo "Checking prerequisites..."
command -v spark-submit >/dev/null 2>&1 || { echo "Error: spark-submit not found"; exit 1; }

# Create deployment directories
echo "Creating deployment directories..."
mkdir -p logs
mkdir -p models
mkdir -p deployment/scripts

# Copy configuration files
echo "Copying configuration files..."
cp config/model-config.yaml deployment/ 2>/dev/null || true
cp config/spark-config/spark-defaults.conf deployment/ 2>/dev/null || true

# Deploy training script
echo "Deploying training pipeline..."
spark-submit \
    --master "$SPARK_MASTER" \
    --py-files src/etl/feature_engineering.py,src/models/anomaly_detector.py \
    src/models/train.py \
    --input "${INPUT_DATA_PATH:-data/processed}" \
    --config config/model-config.yaml \
    --output "$MODEL_PATH" \
    --models isolation_forest one_class_svm lof

echo "Deployment complete!"
echo "========================================="



