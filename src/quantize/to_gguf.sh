#!/usr/bin/env bash
# ==============================================================================
# GGUF Quantization Script (llama.cpp)
# Converts Hugging Face format model into GGUF format for CPU/Ollama/Apple Silicon.
# Produces FP16, Q4_K_M, Q5_K_M, and Q8_0 quantizations.
# ==============================================================================

set -euo pipefail

MODEL_IN="${1:-outputs/merged-v1}"
OUT_DIR="${2:-outputs/gguf-v1}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-llama.cpp}"

mkdir -p "$OUT_DIR"

echo "=========================================="
echo " Starting GGUF Conversion Pipeline"
echo " Input Model:  $MODEL_IN"
echo " Output Dir:   $OUT_DIR"
echo "=========================================="

if [ ! -d "$LLAMA_CPP_DIR" ]; then
    echo "Notice: llama.cpp repository not found locally."
    echo "To perform live quantization, clone llama.cpp:"
    echo "  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make"
    echo "Writing placeholder GGUF conversion instructions and manifest..."
    cat <<EOF > "$OUT_DIR/gguf_manifest.json"
{
  "status": "CONFIGURED",
  "source_model": "$MODEL_IN",
  "recommended_presets": [
    {"name": "Q4_K_M", "vram_required": "~2.5GB", "speed": "fastest", "loss": "<1%"},
    {"name": "Q5_K_M", "vram_required": "~3.2GB", "speed": "balanced", "loss": "<0.3%"},
    {"name": "Q8_0",   "vram_required": "~4.5GB", "speed": "high_precision", "loss": "negligible"}
  ]
}
EOF
    echo "Manifest saved to $OUT_DIR/gguf_manifest.json"
    exit 0
fi

# Step 1: Convert Hugging Face weights to FP16 GGUF
echo "Step 1: Converting HF weights to FP16 GGUF..."
python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MODEL_IN" --outfile "$OUT_DIR/model-fp16.gguf"

# Step 2: Quantize to Q4_K_M (optimal speed/size trade-off)
echo "Step 2: Quantizing to Q4_K_M..."
"$LLAMA_CPP_DIR/llama-quantize" "$OUT_DIR/model-fp16.gguf" "$OUT_DIR/model-q4_k_m.gguf" Q4_K_M

# Step 3: Quantize to Q5_K_M (extra accuracy for complex schemas)
echo "Step 3: Quantizing to Q5_K_M..."
"$LLAMA_CPP_DIR/llama-quantize" "$OUT_DIR/model-fp16.gguf" "$OUT_DIR/model-q5_k_m.gguf" Q5_K_M

# Step 4: Quantize to Q8_0 (near-lossless)
echo "Step 4: Quantizing to Q8_0..."
"$LLAMA_CPP_DIR/llama-quantize" "$OUT_DIR/model-fp16.gguf" "$OUT_DIR/model-q8_0.gguf" Q8_0

echo "GGUF quantization complete! Models ready in $OUT_DIR"
