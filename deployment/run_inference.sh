#!/bin/bash
# Inference pipeline deployment script

set -e

echo "========================================="
echo "Anomaly Detection Inference Pipeline"
echo "========================================="

# Configuration
SPARK_MASTER="${SPARK_MASTER:-spark://localhost:7077}"
MODEL_PATH="${MODEL_PATH:-models}"
INPUT_PATH="${INPUT_PATH:-data/raw}"
OUTPUT_PATH="${OUTPUT_PATH:-data/results}"

# Check if model exists
if [ ! -d "$MODEL_PATH" ] && [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi

# Run inference
echo "Running inference..."
spark-submit \
    --master "$SPARK_MASTER" \
    --py-files src/etl/feature_engineering.py,src/models/anomaly_detector.py \
    src/models/inference.py \
    --input "$INPUT_PATH" \
    --model "$MODEL_PATH" \
    --config config/model-config.yaml \
    --output "$OUTPUT_PATH" \
    --format parquet

echo "Inference complete!"
echo "Results saved to: $OUTPUT_PATH"
echo "========================================="



