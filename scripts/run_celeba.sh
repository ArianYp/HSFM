#!/usr/bin/env bash
# HSFM on CelebA with paper defaults (Table 11).
source "$(dirname "$0")/common_env.sh"

python train_hsfm.py \
  --dataset celeba \
  --celeba_root_dir "${CELEBA_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${RESNET_CELEBA_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
