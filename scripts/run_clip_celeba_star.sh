#!/usr/bin/env bash
# HSFM with CLIP embeddings on CelebA* (balanced subsample, Sec. 7.2).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_clip.py \
  --dataset celeba \
  --celeba_star \
  --celeba_root_dir "${CELEBA_ROOT}" \
  --clip_model "${UNCLIP_MODEL}" \
  --classifier_checkpoint "${CLASSIFIER_CHECKPOINT:-${CLIP_CELEBA_STAR_CKPT}}" \
  --seed "${SEED:-0}" \
  "$@"
