#!/usr/bin/env bash
# HSFM with ViT-B/16 on Dominoes (Table 12).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_vit.py \
  --dataset dominoes \
  --dominoes_data_dir "${DOMINOES_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${VIT_DOMINOES_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
