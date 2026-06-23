"""HSFM with a frozen ERM ViT-B/16 backbone (Table 2 / Table 12)."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from hsfm_core import BackboneSpec, DatasetConfig, add_common_args, ensure_repo_cache_env, run_hsfm


# Table 12 / meta_vit_backbone_optimization.py defaults (incl. per-dataset batch size).
VIT_DATASET_CONFIGS = {
    "celeba": DatasetConfig(1024, 10, 1e-4, 1.0, 15, 256, 50, 1),
    "waterbirds": DatasetConfig(128, 10, 1e-4, 1.0, 15, 32, 40, 256),
    "metashift": DatasetConfig(64, 10, 1e-5, 1e-2, 10, 8, 10, 1),
    "dominoes": DatasetConfig(128, 10, 1e-4, 1.0, 15, 256, 40, 256),
}


class ERMViTB16(nn.Module):
    def __init__(self, always_normalize: bool = False) -> None:
        super().__init__()
        self.always_normalize = always_normalize
        try:
            weights = tv_models.ViT_B_16_Weights.IMAGENET1K_V1
            self.model = tv_models.vit_b_16(weights=weights)
        except AttributeError:
            self.model = tv_models.vit_b_16(pretrained=True)
        d = self.model.heads.head.in_features
        self.model.heads.head = nn.Linear(d, 2)
        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.min().item() >= 0.0 and x.max().item() > 1.0:
            x = x / 255.0
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        # Dominoes ERM re-applies ImageNet norm to already-normalized .npy tensors.
        if self.always_normalize:
            x = (x - self.pixel_mean) / self.pixel_std
        elif x.min().item() >= 0.0 and x.max().item() <= 1.0:
            x = (x - self.pixel_mean) / self.pixel_std
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x)
        x = self.model._process_input(x)
        n = x.shape[0]
        class_tokens = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([class_tokens, x], dim=1)
        x = self.model.encoder(x)
        return x[:, 0]

    def forward(self, x):
        return self.model.heads(self.extract_features(x))


class ViTFeatureBackbone(nn.Module):
    def __init__(self, erm_model: ERMViTB16):
        super().__init__()
        self.erm_model = erm_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.erm_model.extract_features(x)


def build_erm_model(dataset: str | None = None) -> ERMViTB16:
    return ERMViTB16(always_normalize=(dataset == "dominoes"))


def build_backbone(model: ERMViTB16) -> nn.Module:
    return ViTFeatureBackbone(model)


def load_head_into_linear(model: ERMViTB16, linear: nn.Linear) -> None:
    linear.load_state_dict(model.model.heads.head.state_dict())


VIT_SPEC = BackboneSpec(
    name="vit_b16",
    dataset_configs=VIT_DATASET_CONFIGS,
    default_batch_size=32,
    default_checkpoint="checkpoints/waterbirds_vit_b16_test.pt",
    build_erm_model=build_erm_model,
    build_backbone=build_backbone,
    load_head_into_linear=load_head_into_linear,
    cache_val_filename="vit_val_features.pt",
    cache_test_filename="vit_test_features.pt",
    default_cache_root="cache/vit_b16",
    checkpoint_help="Path to an ERM-trained ViT-B/16 checkpoint.",
)


def main() -> None:
    ensure_repo_cache_env()
    parser = argparse.ArgumentParser(description="HSFM with a frozen ERM ViT-B/16 backbone.")
    add_common_args(parser, VIT_SPEC, ["waterbirds", "celeba", "dominoes", "metashift"])
    run_hsfm(parser.parse_args(), VIT_SPEC)


if __name__ == "__main__":
    main()
