#!/usr/bin/env bash
# HSFM with CLIP vision embeddings (Table 4b / Sec. 5.3).
set -euo pipefail
cd "$(dirname "$0")/.."

export TORCH_HOME="$(pwd)/cache/torch"
export HF_HOME="$(pwd)/cache/huggingface"
export XDG_CACHE_HOME="$(pwd)/cache/xdg"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

python train_hsfm_clip.py \
  --dataset "${DATASET:-waterbirds}" \
  --classifier_checkpoint "${CLASSIFIER_CHECKPOINT:-checkpoints/clip_linear_classifier.pt}" \
  --seed "${SEED:-0}" \
  "$@"
