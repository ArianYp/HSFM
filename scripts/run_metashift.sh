#!/usr/bin/env bash
# HSFM on MetaShift with paper defaults (Table 11).
source "$(dirname "$0")/common_env.sh"

python train_hsfm.py \
  --dataset metashift \
  --metashift_data_dir "${METASHIFT_ROOT}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-${RESNET_METASHIFT_CKPT}}" \
  --seed "${SEED:-60}" \
  "$@"
