# Optional local overrides (copy to paths_local.sh; that file is gitignored).
#
#   cp scripts/paths_local.example.sh scripts/paths_local.sh
#   # edit paths_local.sh with your machine-specific paths

# Example: point datasets at an existing DaC / research checkout
# DAC_ROOT=/path/to/DaC
# META_ROOT=/path/to/Meta-learning-latent
#
# export WATERBIRDS_ROOT="${WATERBIRDS_ROOT:-${DAC_ROOT}/waterbird_complete95_forest2water2}"
# export CELEBA_ROOT="${CELEBA_ROOT:-${DAC_ROOT}/celeba}"
# export DOMINOES_ROOT="${DOMINOES_ROOT:-${META_ROOT}/Dominoes_SP90 2}"
# export METASHIFT_ROOT="${METASHIFT_ROOT:-${META_ROOT}/metashifts/MetaDatasetCatDog}"
#
# export VIT_WATERBIRDS_CKPT="${VIT_WATERBIRDS_CKPT:-${META_ROOT}/checkpoints_waterbirds_vit_b16_test/best_worst_group_acc.pt}"
# export CLIP_WATERBIRDS_CKPT="${CLIP_WATERBIRDS_CKPT:-${META_ROOT}/clip_linear_classifier_waterbirds.pt}"
