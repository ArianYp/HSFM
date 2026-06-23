# HSFM: Hard-Set-Guided Feature-Space Meta-Learning

Official PyTorch implementation of **HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations** (ECCV 2026).

Paper: [arXiv:2603.29313](https://arxiv.org/abs/2603.29313)

## Overview

HSFM improves robustness under spurious correlations by optimizing a class-balanced support set of feature embeddings while keeping a pretrained backbone frozen. A linear head is adapted on the support set in an inner loop; support embeddings are updated in an outer loop to reduce loss on hard validation examples (top-K highest loss per class).

## Quick start

```bash
git clone https://github.com/ArianYp/HSFM.git
cd HSFM

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# Prepare datasets under data/ (see below) and ERM checkpoints under checkpoints/
bash scripts/run_waterbirds.sh
```

All launch scripts under `scripts/` activate the shared environment via `scripts/common_env.sh`, which sets cache directories and loads path defaults.

### Local path overrides (optional)

For machine-specific dataset or checkpoint locations, copy the example file:

```bash
cp scripts/paths_local.example.sh scripts/paths_local.sh
# edit scripts/paths_local.sh — this file is gitignored
```

## Requirements

- Python 3.9+
- PyTorch 2.0+, torchvision, diffusers (CLIP / unCLIP backbone only)
- See `requirements.txt` for pinned minimum versions

```bash
pip install -r requirements.txt
```

Model weights (ImageNet backbones, Hugging Face unCLIP encoder) are downloaded automatically on first run into `cache/`.

## Datasets

Supported benchmarks: **Waterbirds**, **CelebA**, **Dominoes**, and **MetaShift**.

We follow the same dataset preparation instructions as [DaC](https://github.com/fhn98/DaC) (CVPR 2024).

### Waterbirds

Download from [Stanford DRO](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz) and extract to `data/waterbird_complete95_forest2water2/` (must contain `metadata.csv`).

### CelebA

Download from the [Kaggle CelebA dataset](https://www.kaggle.com/jessicali9530/celeba-dataset). HSFM expects:

- `data/celeba/celeba_split.csv`
- `data/celeba/img_align_celeba/img_align_celeba/`

See also the [DFR data instructions](https://github.com/PolinaKirichenko/deep_feature_reweighting#data-access).

### Dominoes

Use the [Agree-to-Disagree](https://github.com/mpagli/Agree-to-Disagree/tree/main) preparation code or the saved instance on [Google Drive](https://drive.google.com/drive/folders/1iXOFqxA6IAWTS_MD9xy3SD7FMTGChC2t?usp=sharing). Expected files: `X_train.npy`, `y_train.npy`, `env_train.npy`, and val/test counterparts under `data/Dominoes_SP90/`.

### MetaShift

Use the [DISC](https://github.com/Wuyxin/DISC) cat/dog split. Download from [Google Drive](https://drive.usercontent.google.com/download?id=1WySOxBRkxAUlSokgZrC-0JaWZwcG5UMT&authuser=0) and extract to `data/MetaDatasetCatDog/` with `train/` and `test/` subfolders.

### Recommended layout

```text
HSFM/
├── data/
│   ├── waterbird_complete95_forest2water2/
│   ├── celeba/
│   ├── Dominoes_SP90/
│   └── MetaDatasetCatDog/
├── checkpoints/          # ERM checkpoints (not included; train separately)
├── cache/                # auto-created (torch / huggingface caches)
├── logs/                 # auto-created training logs
└── outputs/              # auto-created checkpoints from HSFM runs
```

## ERM checkpoints

HSFM meta-trains on top of a **frozen ERM backbone** (or linear CLIP head). Train ERM models on each dataset first, then place weights under `checkpoints/` or set paths in `scripts/paths_local.sh`.

| Backbone   | Script                   | Default checkpoint path                         | Paper table |
|------------|--------------------------|-------------------------------------------------|-------------|
| ResNet-50  | `train_hsfm.py`          | `checkpoints/waterbirds_erm.pt`                 | Table 1     |
| ViT-B/16   | `train_hsfm_vit.py`      | `checkpoints/waterbirds_vit_b16_test.pt`        | Table 2     |
| ConvNeXt-B | `train_hsfm_convnext.py` | `checkpoints/waterbirds_convnext_b.pt`          | Table 4a    |
| CLIP       | `train_hsfm_clip.py`     | `checkpoints/clip_linear_classifier_*.pt`       | Table 4b    |

Notes:

- **ViT Waterbirds**: use the ERM checkpoint selected by worst-group validation on the val set (we name this `waterbirds_vit_b16_test.pt` in our experiments).
- **CLIP**: embeddings come from the unCLIP image encoder [`sudoparsa/stable-diffusion-2-1-unclip`](https://huggingface.co/sudoparsa/stable-diffusion-2-1-unclip) (downloaded automatically). You still need a trained linear classifier checkpoint per dataset.
- **CelebA\*** (CLIP): balanced CelebA subsample; pass `--celeba_star` (see `scripts/run_clip_celeba_star.sh`).

Checkpoint files are gitignored. Pass a custom path with `--model_checkpoint` or `--classifier_checkpoint`.

## Project structure

```text
HSFM/
├── hsfm_core.py              # Shared HSFM training loop
├── train_hsfm.py             # ResNet-50
├── train_hsfm_vit.py         # ViT-B/16
├── train_hsfm_convnext.py    # ConvNeXt-Base
├── train_hsfm_clip.py        # CLIP / unCLIP embeddings
├── Waterbirds.py, CelebA.py, dominoes.py, Metashift.py
└── scripts/
    ├── common_env.sh         # env + cache dirs
    ├── paths_defaults.sh     # default data/checkpoint paths
    ├── paths_local.example.sh
    ├── run_*.sh              # launch scripts
    └── slurm/HSFM.example.slurm
```

## Training

Each backbone has launch scripts under `scripts/`. Dataset coverage matches the paper:

| Backbone   | Waterbirds | CelebA | Dominoes | MetaShift |
|------------|:----------:|:------:|:--------:|:---------:|
| ResNet-50  | ✓ | ✓ | ✓ | ✓ |
| ViT-B/16   | ✓ | ✓ | ✓ | ✓ |
| ConvNeXt-B | ✓ | ✓ | — | — |
| CLIP       | ✓ | ✓* | — | — |

Examples:

```bash
# ResNet-50 on Waterbirds (Table 11 defaults)
bash scripts/run_waterbirds.sh

# ViT-B/16 on Waterbirds — refresh feature cache if needed
bash scripts/run_vit_waterbirds.sh --refresh_val_cache --refresh_test_cache

# ConvNeXt-Base on Waterbirds
bash scripts/run_convnext_waterbirds.sh

# CLIP on Waterbirds
bash scripts/run_clip_waterbirds.sh --refresh_cache

# CLIP on CelebA* (balanced subsample)
bash scripts/run_clip_celeba_star.sh --refresh_cache
```

Override paths on the CLI:

```bash
python train_hsfm.py \
  --dataset waterbirds \
  --waterbirds_root_dir /path/to/waterbird_complete95_forest2water2 \
  --model_checkpoint checkpoints/waterbirds_erm.pt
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

Defaults are set automatically per dataset and backbone in each `train_hsfm_*.py` file.

### Representation checkpoints (unCLIP visualization)

To save optimized support embeddings for Sec. 5.3 visualizations:

```bash
python train_hsfm.py --dataset waterbirds --save_repr_checkpoints
python train_hsfm_clip.py --dataset waterbirds --save_repr_checkpoints
```

### Cluster jobs

See `scripts/slurm/HSFM.example.slurm` for a minimal SLURM template.

## Citation

If you use this code, please cite:

```bibtex
@article{parast2026hsfm,
  title={HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations},
  author={Parast, Aryan Yazdan and Islam, Khawar and Won, Soyoun and Azam, Basim and Akhtar, Naveed},
  journal={arXiv preprint arXiv:2603.29313},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

Dataset and third-party model weights remain subject to their respective terms (Waterbirds, CelebA, Dominoes, MetaShift, PyTorch/torchvision, Hugging Face unCLIP, etc.).
