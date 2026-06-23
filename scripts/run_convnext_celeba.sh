#!/usr/bin/env bash
# HSFM with ConvNeXt-Base on CelebA (Table 13).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_convnext.py \
  --dataset celeba \
  --celeba_root_dir "${CELEBA_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${CONVNEXT_CELEBA_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
