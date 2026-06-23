#!/usr/bin/env bash
# HSFM with CLIP vision embeddings on Waterbirds (Table 4b).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_clip.py \
  --dataset waterbirds \
  --waterbirds_root_dir "${WATERBIRDS_ROOT}" \
  --clip_model "${UNCLIP_MODEL}" \
  --classifier_checkpoint "${CLASSIFIER_CHECKPOINT:-${CLIP_WATERBIRDS_CKPT}}" \
  --seed "${SEED:-0}" \
  "$@"
