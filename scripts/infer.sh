#!/bin/bash
# Usage: bash scripts/infer.sh <metadata.jsonl> [output_dir] [infer.py options]

set -e
METADATA="${1:?usage: bash scripts/infer.sh <metadata.jsonl> [output_dir] [infer.py options]}"
OUTPUT_DIR="${2:-results}"

python infer.py \
    --model_path "${MODEL_PATH:-checkpoints/pretrained_model/Wan2.1-I2V-14B-480P-Diffusers}" \
    --lora_path "${LORA_PATH:-checkpoints/OmniShowcase}" \
    --metadata "$METADATA" \
    --output_dir "$OUTPUT_DIR" \
    "${@:3}"
