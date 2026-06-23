#!/usr/bin/env bash
# HSFM with ViT-B/16 on Waterbirds (Table 12).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_vit.py \
  --dataset waterbirds \
  --waterbirds_root_dir "${WATERBIRDS_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${VIT_WATERBIRDS_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
