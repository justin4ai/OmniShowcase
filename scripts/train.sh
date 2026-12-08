#!/bin/bash
# Usage: bash scripts/train.sh [metadata.jsonl] [output_dir] [finetune.py options]

set -e
METADATA="${1:-data/showcase4k/metadata.jsonl}"
OUTPUT_DIR="${2:-results/OmniShowcase}"
NUM_GPUS="${NUM_GPUS:-4}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LAUNCH="--num_machines 1 --num_processes $NUM_GPUS --mixed_precision bf16 --dynamo_backend no --main_process_port ${PORT:-29500}"
[ "$NUM_GPUS" -gt 1 ] && LAUNCH="--multi_gpu $LAUNCH"

accelerate launch $LAUNCH finetune.py \
    --model_path "${MODEL_PATH:-checkpoints/pretrained_model/Wan2.1-I2V-14B-480P-Diffusers}" \
    --metadata "$METADATA" \
    --output_dir "$OUTPUT_DIR" \
    --cache_dir "${CACHE_DIR:-./cache}" \
    --train_steps 33000 \
    --batch_size 1 \
    --learning_rate 2e-5 \
    --lr_warmup_steps 100 \
    --rank 128 \
    --lora_alpha 128 \
    --ref_dropout 0.1 \
    --mixed_precision bf16 \
    --checkpointing_steps 1500 \
    --resume_from latest \
    --seed 42 \
    "${@:3}"
