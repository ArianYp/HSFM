#!/usr/bin/env bash
# HSFM with ViT-B/16 on MetaShift (Table 12).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_vit.py \
  --dataset metashift \
  --metashift_data_dir "${METASHIFT_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${VIT_METASHIFT_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
