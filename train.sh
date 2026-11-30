#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-/mnt/wh_intern/Public/zrx/projects/.venv/bin/python}"
OUTPUT_DIR="outputs/dinov3-vl-cmu-reference-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUTPUT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

"$PYTHON" -u -m segment.demo \
  --backbone ../../hf_cache/facebook/dinov3-vitb16-pretrain-lvd1689m \
  --init_model outputs/dinov3-vl-cmu-reference-20261130-094451/checkpoint-54015 \
  --dataset vl-cmu-cd \
  --data-root data_/VL-CMU-CD2 \
  --bf16 \
  --image-size 512 \
  --per-device-train-batch-size 4 \
  --per-device-eval-batch-size 4 \
  --dataloader-num-workers 4 \
  --dataloader-persistent-workers \
  --num-train-epochs 100 \
  --learning-rate 1e-4 \
  --weight-decay 0 \
  --optim adamw_torch \
  --class-weights 0.025 0.975 \
  --hflip-prob 0.5 \
  --lr-scheduler-type cosine \
  --warmup-ratio 0.1 \
  --eval-strategy epoch \
  --save-strategy epoch \
  --save-total-limit 2 \
  --logging-steps 10 \
  --report-to none \
  --load-best-model-at-end \
  --metric-for-best-model f1_score \
  --evaluate-test \
  --seed 123 \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/train.log"
