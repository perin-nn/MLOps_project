#!/bin/bash
# Start Triton Inference Server with Docker

set -e

MODEL_REPO="$(pwd)/triton_models"
TRITON_PORT=8000
HTTP_PORT=8001
METRICS_PORT=8002

echo "========================================="
echo "Triton Inference Server Launcher"
echo "========================================="
echo "Model Repository: $MODEL_REPO"
echo "gRPC Port: $TRITON_PORT"
echo "HTTP Port: $HTTP_PORT"
echo "Metrics Port: $METRICS_PORT"
echo "========================================="
echo

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Error: Docker is not installed"
    echo
    echo "Please install Docker:"
    echo "  https://docs.docker.com/get-docker/"
    exit 1
fi

# Check if model repository exists
if [ ! -d "$MODEL_REPO" ]; then
    echo "❌ Error: Model repository not found: $MODEL_REPO"
    exit 1
fi

# Pull Triton image (if not exists)
echo "Checking Triton Docker image..."
if ! docker images | grep -q "nvcr.io/nvidia/tritonserver"; then
    echo "Pulling Triton Inference Server image..."
    docker pull nvcr.io/nvidia/tritonserver:24.12-py3
fi

echo
echo "Starting Triton Inference Server..."
echo

# Run Triton Server
docker run --rm \
    --name triton_server \
    -p $TRITON_PORT:8000 \
    -p $HTTP_PORT:8001 \
    -p $METRICS_PORT:8002 \
    -v "$MODEL_REPO:/models" \
    nvcr.io/nvidia/tritonserver:24.12-py3 \
    tritonserver --model-repository=/models

echo
echo "✅ Triton Server started successfully!"
echo
echo "Endpoints:"
echo "  - gRPC: localhost:$TRITON_PORT"
echo "  - HTTP: localhost:$HTTP_PORT"
echo "  - Metrics: localhost:$METRICS_PORT"
