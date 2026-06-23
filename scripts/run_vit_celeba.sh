#!/usr/bin/env bash
# HSFM with ViT-B/16 on CelebA (Table 12).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_vit.py \
  --dataset celeba \
  --celeba_root_dir "${CELEBA_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${VIT_CELEBA_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
