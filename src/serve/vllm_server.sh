#!/usr/bin/env bash
# ==============================================================================
# Production vLLM Server Runner
# Launches the vLLM high-throughput inference engine with:
# - Continuous batching
# - PagedAttention KV-cache management
# - Automatic Prefix Caching (reuse system prompts across requests)
# - GPU memory optimization
# ==============================================================================

set -euo pipefail

MODEL_PATH="${1:-outputs/merged-v1}"
SERVED_NAME="${2:-my-llm}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_LEN="${MAX_MODEL_LEN:-4096}"
TENSOR_PARALLEL="${TENSOR_PARALLEL_SIZE:-1}"

echo "======================================================"
echo " 🚀 Launching vLLM Inference Engine"
echo " Model:                   $MODEL_PATH"
echo " Served Model Name:       $SERVED_NAME"
echo " Port:                    $PORT"
echo " GPU Memory Utilization:  $GPU_UTIL"
echo " Max Context Length:      $MAX_LEN"
echo " Tensor Parallel Size:    $TENSOR_PARALLEL"
echo "======================================================"

if ! command -v vllm &> /dev/null; then
    echo "Notice: vllm binary not found on local PATH."
    echo "For Mac/local development, you can use the lightweight mock engine:"
    echo "  python3 -m src.serve.mock_engine --port 8000"
    echo ""
    echo "To run with Docker:"
    echo "  docker run --gpus all -v \$(pwd)/$MODEL_PATH:/model -p 8000:8000 \\"
    echo "    vllm/vllm-openai:latest --model /model --served-model-name $SERVED_NAME"
    exit 1
fi

vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --tensor-parallel-size "$TENSOR_PARALLEL" \
  --enable-prefix-caching \
  --trust-remote-code
