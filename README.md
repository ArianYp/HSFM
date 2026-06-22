# HSFM: Hard-Set-Guided Feature-Space Meta-Learning

Official PyTorch implementation of **HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations** (ECCV 2026).

Paper: [arXiv:2603.29313](https://arxiv.org/abs/2603.29313)

## Overview

HSFM improves robustness under spurious correlations by optimizing a class-balanced support set of feature embeddings while keeping a pretrained backbone frozen. A linear head is adapted on the support set in an inner loop; support embeddings are updated in an outer loop to reduce loss on hard validation examples (top-K highest loss per class).

## Requirements

Python 3.9+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

CLIP experiments additionally require Hugging Face model access for the unCLIP image encoder (`diffusers`, `transformers`, `accelerate`).

## Datasets

The following datasets are supported: **Waterbirds**, **CelebA**, **Dominoes**, and **MetaShift**.

We follow the same dataset preparation instructions as [DaC](https://github.com/fhn98/DaC) (CVPR 2024), which we also use for our spurious-correlation benchmarks.

### Waterbirds and CelebA

Follow the instructions in the [DFR repo](https://github.com/PolinaKirichenko/deep_feature_reweighting#data-access) to prepare the Waterbirds and CelebA datasets.

### CelebA

Download the raw CelebA files from the [Kaggle CelebA dataset](https://www.kaggle.com/jessicali9530/celeba-dataset).

After DFR preprocessing, HSFM expects the following under `data/celeba/`:

- `celeba_split.csv`
- `img_align_celeba/img_align_celeba/`

Pass the root directory with `--celeba_root_dir data/celeba` (default).

### Waterbirds

Download the Waterbirds tarball from [Stanford DRO](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz) and extract it to `data/waterbird_complete95_forest2water2/`.

HSFM expects `metadata.csv` inside that folder. Pass the directory with `--waterbirds_root_dir data/waterbird_complete95_forest2water2` (default).

### Dominoes

Preparation code is provided in the [Agree-to-Disagree repo](https://github.com/mpagli/Agree-to-Disagree/tree/main). A saved instance can be downloaded from [this Google Drive folder](https://drive.google.com/drive/folders/1iXOFqxA6IAWTS_MD9xy3SD7FMTGChC2t?usp=sharing).

HSFM expects a directory containing `X_train.npy`, `y_train.npy`, `env_train.npy`, and the corresponding `val` / `test` files. Default path: `data/Dominoes_SP90` (`--dominoes_data_dir`).

### MetaShift

We use the [DISC](https://github.com/Wuyxin/DISC) MetaShift cat/dog split. Download the dataset from [Google Drive](https://drive.usercontent.google.com/download?id=1WySOxBRkxAUlSokgZrC-0JaWZwcG5UMT&authuser=0) and extract it to `data/MetaDatasetCatDog/` with `train/` and `test/` subfolders.

Default path: `--metashift_data_dir data/MetaDatasetCatDog`.

### Recommended layout

```text
HSFM/
├── data/
│   ├── waterbird_complete95_forest2water2/
│   │   └── metadata.csv
│   ├── celeba/
│   │   ├── celeba_split.csv
│   │   └── img_align_celeba/img_align_celeba/
│   ├── Dominoes_SP90/
│   │   ├── X_train.npy
│   │   ├── y_train.npy
│   │   └── ...
│   └── MetaDatasetCatDog/
│       ├── train/
│       └── test/
├── checkpoints/          # ERM checkpoints (not included)
└── ...
```

The `data/` directory is git-ignored. Do not commit datasets or large `.pt` / `.npy` files.

## ERM checkpoints

HSFM requires a dataset-specific **ERM-trained checkpoint** for each backbone before running feature-space meta-learning:

| Backbone   | Script                   | Default checkpoint                      | Paper table |
|------------|--------------------------|-----------------------------------------|-------------|
| ResNet-50  | `train_hsfm.py`          | `checkpoints/waterbirds_erm.pt`         | Table 1     |
| ViT-B/16   | `train_hsfm_vit.py`      | `checkpoints/waterbirds_vit_b16.pt`     | Table 2     |
| ConvNeXt-B | `train_hsfm_convnext.py` | `checkpoints/waterbirds_convnext_b.pt`  | Table 4a    |
| CLIP       | `train_hsfm_clip.py`     | `checkpoints/clip_linear_classifier.pt` | Table 4b    |

Train ERM models on each dataset first, then point `--model_checkpoint` (or `--classifier_checkpoint` for CLIP) to the saved weights.

## Project structure

```text
HSFM/
├── hsfm_core.py              # Shared HSFM training loop and utilities
├── train_hsfm.py             # ResNet-50 (Table 1)
├── train_hsfm_vit.py         # ViT-B/16 (Table 2)
├── train_hsfm_convnext.py    # ConvNeXt-Base (Table 4a)
├── train_hsfm_clip.py        # CLIP embeddings / unCLIP (Table 4b, Sec. 5.3)
├── Waterbirds.py, CelebA.py, dominoes.py, Metashift.py
└── scripts/                  # Example launch scripts
```

Each backbone has its own entry script. Hyperparameter defaults follow the paper appendix (Tables 11–13).

## Training

```bash
# ResNet-50 on Waterbirds (Table 11 defaults)
bash scripts/run_waterbirds.sh

# CelebA
bash scripts/run_celeba.sh

# Dominoes
bash scripts/run_dominoes.sh

# MetaShift
bash scripts/run_metashift.sh

# ViT-B/16
bash scripts/run_vit_waterbirds.sh

# ConvNeXt-Base
bash scripts/run_convnext_waterbirds.sh

# CLIP vision embeddings
bash scripts/run_clip_waterbirds.sh

# CelebA* subsample for CLIP (Sec. 7.2)
python train_hsfm_clip.py --dataset celeba --celeba_star
```

Override dataset locations with CLI flags, for example:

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

Defaults are set automatically per dataset and backbone. Validation worst-group accuracy is logged each epoch; test metrics are reported once for the best validation model.

To save optimized support embeddings for unCLIP visualization (Sec. 5.3):

```bash
python train_hsfm.py --dataset waterbirds --save_repr_checkpoints
python train_hsfm_clip.py --dataset waterbirds --save_repr_checkpoints
```

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{parast2026hsfm,
  title={HSFM: Hard-Set-Guided Feature-Space Meta-Learning for Robust Classification under Spurious Correlations},
  author={Parast, Aryan Yazdan and Islam, Khawar and Won, Soyoun and Azam, Basim and Akhtar, Naveed},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## License

This code is released for research purposes. See the paper and the linked dataset sources for usage terms.
