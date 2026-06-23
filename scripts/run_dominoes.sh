#!/usr/bin/env bash
# HSFM on Dominoes with paper defaults (Table 11).
source "$(dirname "$0")/common_env.sh"

python train_hsfm.py \
  --dataset dominoes \
  --dominoes_data_dir "${DOMINOES_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${RESNET_DOMINOES_CKPT}}" \
  --seed "${SEED:-60}" \
  "$@"
