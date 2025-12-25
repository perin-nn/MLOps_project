#!/bin/bash
# Convert ONNX model to TensorRT engine
# Note: TensorRT requires NVIDIA GPU and TensorRT SDK installed

set -e

# Default values
ONNX_PATH="models/AAPL.onnx"
OUTPUT_PATH="models/AAPL.trt"
PRECISION="fp16"  # fp32, fp16, int8
MAX_BATCH_SIZE=32
WORKSPACE_SIZE=1024  # MB

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --onnx_path)
            ONNX_PATH="$2"
            shift 2
            ;;
        --output_path)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --max_batch_size)
            MAX_BATCH_SIZE="$2"
            shift 2
            ;;
        --workspace_size)
            WORKSPACE_SIZE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "========================================="
echo "TensorRT Conversion"
echo "========================================="
echo "ONNX Path: $ONNX_PATH"
echo "Output Path: $OUTPUT_PATH"
echo "Precision: $PRECISION"
echo "Max Batch Size: $MAX_BATCH_SIZE"
echo "Workspace Size: ${WORKSPACE_SIZE}MB"
echo "========================================="
echo

# Check if trtexec is available
if ! command -v trtexec &> /dev/null; then
    echo "❌ Error: trtexec not found"
    echo
    echo "TensorRT SDK is required for this conversion."
    echo "Please install TensorRT from: https://developer.nvidia.com/tensorrt"
    echo
    echo "Alternatively, use the Python API (see convert_to_tensorrt.py)"
    exit 1
fi

# Build precision flags
PRECISION_FLAGS=""
if [ "$PRECISION" = "fp16" ]; then
    PRECISION_FLAGS="--fp16"
elif [ "$PRECISION" = "int8" ]; then
    PRECISION_FLAGS="--int8"
fi

# Convert ONNX to TensorRT
echo "Converting ONNX to TensorRT..."
trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$OUTPUT_PATH" \
    $PRECISION_FLAGS \
    --maxBatch=$MAX_BATCH_SIZE \
    --workspace=$WORKSPACE_SIZE \
    --verbose

if [ $? -eq 0 ]; then
    echo
    echo "✅ TensorRT engine saved to: $OUTPUT_PATH"
    echo
    # Show file size
    ls -lh "$OUTPUT_PATH"
else
    echo
    echo "❌ TensorRT conversion failed"
    exit 1
fi
