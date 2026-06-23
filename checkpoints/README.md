# ERM checkpoint layout

Place trained ERM weights here before running HSFM. These files are **not** included in the repository.

Expected filenames (defaults in `scripts/paths_defaults.sh`):

| File | Used by |
|------|---------|
| `waterbirds_erm.pt` | ResNet-50 / Waterbirds |
| `celeba_erm.pt` | ResNet-50 / CelebA |
| `dominoes_erm.pt` | ResNet-50 / Dominoes |
| `metashift_erm.pt` | ResNet-50 / MetaShift |
| `waterbirds_vit_b16_test.pt` | ViT-B/16 / Waterbirds (val WGA-selected ERM) |
| `celeba_vit_b16.pt` | ViT-B/16 / CelebA |
| `dominoes_vit_b16.pt` | ViT-B/16 / Dominoes |
| `metashift_vit_b16.pt` | ViT-B/16 / MetaShift |
| `waterbirds_convnext_b.pt` | ConvNeXt-Base / Waterbirds |
| `celeba_convnext_b.pt` | ConvNeXt-Base / CelebA |
| `clip_linear_classifier_waterbirds.pt` | CLIP / Waterbirds |
| `clip_linear_classifier_celeba_star.pt` | CLIP / CelebA* |

Each file should be a PyTorch checkpoint containing either a raw `state_dict` or a dict with a `model_state_dict` key (see `hsfm_core.extract_model_state_dict`).

Override paths via `scripts/paths_local.sh` or `--model_checkpoint` / `--classifier_checkpoint`.
