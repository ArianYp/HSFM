#!/usr/bin/env bash
# HSFM with ConvNeXt-Base (Table 4a / Table 13).
set -euo pipefail
cd "$(dirname "$0")/.."

export TORCH_HOME="$(pwd)/cache/torch"
export HF_HOME="$(pwd)/cache/huggingface"
export XDG_CACHE_HOME="$(pwd)/cache/xdg"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

python train_hsfm_convnext.py \
  --dataset "${DATASET:-waterbirds}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-checkpoints/waterbirds_convnext_b.pt}" \
  --seed "${SEED:-10}" \
  "$@"
