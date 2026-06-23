#!/usr/bin/env bash
# HSFM on Waterbirds with paper defaults (Table 11).
source "$(dirname "$0")/common_env.sh"

python train_hsfm.py \
  --dataset waterbirds \
  --waterbirds_root_dir "${WATERBIRDS_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${RESNET_WATERBIRDS_CKPT}}" \
  --seed "${SEED:-60}" \
  "$@"
