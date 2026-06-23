#!/usr/bin/env bash
# HSFM with ConvNeXt-Base on Waterbirds (Table 13).
source "$(dirname "$0")/common_env.sh"

python train_hsfm_convnext.py \
  --dataset waterbirds \
  --waterbirds_root_dir "${WATERBIRDS_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${CONVNEXT_WATERBIRDS_CKPT}}" \
  --seed "${SEED:-10}" \
  "$@"
