# Default dataset and checkpoint paths for a fresh HSFM checkout.
# Override any variable here, in paths_local.sh, or on the command line.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export WATERBIRDS_ROOT="${WATERBIRDS_ROOT:-${REPO_ROOT}/data/waterbird_complete95_forest2water2}"
export CELEBA_ROOT="${CELEBA_ROOT:-${REPO_ROOT}/data/celeba}"
export DOMINOES_ROOT="${DOMINOES_ROOT:-${REPO_ROOT}/data/Dominoes_SP90}"
export METASHIFT_ROOT="${METASHIFT_ROOT:-${REPO_ROOT}/data/MetaDatasetCatDog}"

CKPT="${REPO_ROOT}/checkpoints"

export RESNET_WATERBIRDS_CKPT="${RESNET_WATERBIRDS_CKPT:-${CKPT}/waterbirds_erm.pt}"
export RESNET_CELEBA_CKPT="${RESNET_CELEBA_CKPT:-${CKPT}/celeba_erm.pt}"
export RESNET_DOMINOES_CKPT="${RESNET_DOMINOES_CKPT:-${CKPT}/dominoes_erm.pt}"
export RESNET_METASHIFT_CKPT="${RESNET_METASHIFT_CKPT:-${CKPT}/metashift_erm.pt}"

export VIT_WATERBIRDS_CKPT="${VIT_WATERBIRDS_CKPT:-${CKPT}/waterbirds_vit_b16_test.pt}"
export VIT_CELEBA_CKPT="${VIT_CELEBA_CKPT:-${CKPT}/celeba_vit_b16.pt}"
export VIT_DOMINOES_CKPT="${VIT_DOMINOES_CKPT:-${CKPT}/dominoes_vit_b16.pt}"
export VIT_METASHIFT_CKPT="${VIT_METASHIFT_CKPT:-${CKPT}/metashift_vit_b16.pt}"

export CONVNEXT_WATERBIRDS_CKPT="${CONVNEXT_WATERBIRDS_CKPT:-${CKPT}/waterbirds_convnext_b.pt}"
export CONVNEXT_CELEBA_CKPT="${CONVNEXT_CELEBA_CKPT:-${CKPT}/celeba_convnext_b.pt}"

export CLIP_WATERBIRDS_CKPT="${CLIP_WATERBIRDS_CKPT:-${CKPT}/clip_linear_classifier_waterbirds.pt}"
export CLIP_CELEBA_STAR_CKPT="${CLIP_CELEBA_STAR_CKPT:-${CKPT}/clip_linear_classifier_celeba_star.pt}"

export UNCLIP_MODEL="${UNCLIP_MODEL:-sudoparsa/stable-diffusion-2-1-unclip}"
