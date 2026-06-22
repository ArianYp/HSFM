#!/usr/bin/env bash
# HSFM with ViT-B/16 (Table 2 / Table 12).
set -euo pipefail
cd "$(dirname "$0")/.."

export TORCH_HOME="$(pwd)/cache/torch"
export HF_HOME="$(pwd)/cache/huggingface"
export XDG_CACHE_HOME="$(pwd)/cache/xdg"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

python train_hsfm_vit.py \
  --dataset "${DATASET:-waterbirds}" \
  --model_checkpoint "${MODEL_CHECKPOINT:-checkpoints/waterbirds_vit_b16.pt}" \
  --seed "${SEED:-10}" \
  "$@"
