# HSFM: Hard-Set-Guided Feature-Space Meta-Learning

Official PyTorch implementation of **HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations** (ECCV 2026).

Paper: [arXiv:2603.29313](https://arxiv.org/abs/2603.29313)

## Overview

HSFM improves robustness under spurious correlations by optimizing a class-balanced support set of feature embeddings while keeping a pretrained backbone frozen. A linear head is adapted on the support set in an inner loop; support embeddings are updated in an outer loop to reduce loss on hard validation examples (top-K highest loss per class).

## Setup

```bash
pip install -r requirements.txt
```

CLIP experiments additionally require Hugging Face model access for the unCLIP image encoder (`diffusers`, `transformers`, `accelerate`).

## Project structure

```
HSFM/
├── hsfm_core.py              # Shared HSFM training loop and utilities
├── train_hsfm.py             # ResNet-50 (Table 1)
├── train_hsfm_vit.py         # ViT-B/16 (Table 2)
├── train_hsfm_convnext.py    # ConvNeXt-Base (Table 4a)
├── train_hsfm_clip.py        # CLIP embeddings / unCLIP (Table 4b, Sec. 5.3)
├── Waterbirds.py, CelebA.py, dominoes.py, Metashift.py
└── scripts/                  # Example launch scripts
```

Each backbone has its own entry script, matching the layout of the research codebase. Hyperparameter defaults follow the paper appendix (Tables 11–13).

## Data and ERM checkpoints

HSFM expects a dataset-specific ERM checkpoint for each backbone:

| Backbone   | Script                  | Default checkpoint                         | Paper table |
|------------|-------------------------|--------------------------------------------|-------------|
| ResNet-50  | `train_hsfm.py`         | `checkpoints/waterbirds_erm.pt`            | Table 1     |
| ViT-B/16   | `train_hsfm_vit.py`     | `checkpoints/waterbirds_vit_b16.pt`        | Table 2     |
| ConvNeXt-B | `train_hsfm_convnext.py`| `checkpoints/waterbirds_convnext_b.pt`     | Table 4a    |
| CLIP       | `train_hsfm_clip.py`    | `checkpoints/clip_linear_classifier.pt`    | Table 4b    |

Dataset paths can be overridden via CLI flags; see `python train_hsfm.py --help`.

## Training

```bash
# ResNet-50 (Waterbirds defaults from Table 11)
bash scripts/run_waterbirds.sh

# ViT-B/16
bash scripts/run_vit_waterbirds.sh

# ConvNeXt-Base (Waterbirds / CelebA only)
bash scripts/run_convnext_waterbirds.sh

# CLIP vision embeddings
bash scripts/run_clip_waterbirds.sh

# CelebA* subsample for CLIP (Sec. 7.2)
python train_hsfm_clip.py --dataset celeba --celeba_star
```

### Main hyperparameters

| Flag | Paper symbol | Description |
|------|--------------|-------------|
| `--support_size_per_class` | \|S\| per class | Class-balanced support set size |
| `--T` | T | Inner-loop and head update steps |
| `--inner_lr` | α | Inner-loop learning rate |
| `--outer_lr` | η | Meta learning rate |
| `--KH` | K_H | Support embedding updates per epoch |
| `--K_hard` | K_hard | Hard validation samples per class |
| `--epochs` | epochs | Number of training epochs |

Defaults are set automatically per dataset and backbone. Validation worst-group accuracy is logged each epoch; test metrics are reported once for the best validation model.

To save optimized support embeddings for unCLIP visualization (Sec. 5.3):

```bash
python train_hsfm.py --dataset waterbirds --save_repr_checkpoints
python train_hsfm_clip.py --dataset waterbirds --save_repr_checkpoints
```

## Citation

```bibtex
@inproceedings{parast2026hsfm,
  title={HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations},
  author={Parast, Aryan Yazdan and Islam, Khawar and Won, Soyoun and Azam, Basim and Akhtar, Naveed},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## License

This code is released for research purposes. See the paper for dataset licenses and usage terms.
