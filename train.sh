#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-/mnt/wh_intern/Public/zrx/projects/.venv/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/dinov3-mixed-$(date +%Y%m%d-%H%M%S)}"
INIT_MODEL="${INIT_MODEL-outputs/dinov3-mixed-20261203-131530_decoder_diceloss/checkpoint-3578}"
mkdir -p "$OUTPUT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

init_args=()
if [[ -n "$INIT_MODEL" ]]; then
  init_args=(--init-model "$INIT_MODEL")
fi


#bash train.sh --dataset btad mvtec pscd vl-cmu-cd visa sd1 --sd1-fraction 0.4
# bash train.sh --dataset btad mvtec pscd vl-cmu-cd visa sd1 --sd1-fraction 0.4 --hflip-prob 0.5 --vflip-prob 0.5 --color-jitter-prob 0.2 --color-jitter-brightness 0.2 --color-jitter-contrast 0.1 --gaussian-blur-prob 0.2
#
# Mixed training: use --dataset btad mvtec pscd vl-cmu-cd sd1 visa.
"$PYTHON" -u -m segment.demo \
  --backbone ../../hf_cache/facebook/dinov3-vitb16-pretrain-lvd1689m \
  --decoder-type pixelshuffle \
  "${init_args[@]}" \
  --dataset sd1 \
  --bf16 \
  --image-size 1024 \
  --per-device-train-batch-size 16 \
  --per-device-eval-batch-size 4 \
  --dataloader-num-workers 8 \
  --dataloader-persistent-workers \
  --num-train-epochs 2 \
  --learning-rate 1e-6 \
  --weight-decay 0 \
  --optim adamw_torch \
  --loss-type ce_dice \
  --class-weights 0.1 0.9 \
  --hflip-prob 0.5 \
  --lr-scheduler-type cosine \
  --warmup-ratio 0.1 \
  --eval-strategy steps \
  --eval-steps 100 \
  --save-strategy steps \
  --save-steps 100 \
  --save-total-limit 2 \
  --logging-steps 10 \
  --report-to none \
  --load-best-model-at-end \
  --metric-for-best-model f1_score \
  --seed 123 \
  --output-dir "$OUTPUT_DIR" \
  "$@" \
  2>&1 | tee "$OUTPUT_DIR/train.log"
