"""HSFM with a frozen ERM ResNet-50 backbone (Table 1 / Table 11)."""

from __future__ import annotations

import argparse

import torch.nn as nn
import torchvision.models as tv_models

from hsfm_core import BackboneSpec, DatasetConfig, add_common_args, ensure_repo_cache_env, run_hsfm


RESNET_DATASET_CONFIGS = {
    "celeba": DatasetConfig(1024, 10, 5e-5, 0.1, 5, 256, 20),
    "waterbirds": DatasetConfig(16, 15, 5e-5, 1.0, 15, 64, 40),
    "metashift": DatasetConfig(32, 15, 5e-5, 1e-2, 10, 64, 10),
    "dominoes": DatasetConfig(16, 10, 1e-4, 1.0, 15, 256, 40),
}


class ERMResNet50(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
        d = self.model.fc.in_features
        self.model.fc = nn.Linear(d, 2)

    def forward(self, x):
        return self.model(x)


def build_erm_model(_dataset: str | None = None) -> ERMResNet50:
    return ERMResNet50()


def build_backbone(model: ERMResNet50) -> nn.Module:
    return nn.Sequential(*list(model.model.children())[:-1])


def load_head_into_linear(model: ERMResNet50, linear: nn.Linear) -> None:
    linear.load_state_dict(model.model.fc.state_dict())


RESNET_SPEC = BackboneSpec(
    name="resnet50",
    dataset_configs=RESNET_DATASET_CONFIGS,
    default_batch_size=256,
    default_checkpoint="checkpoints/waterbirds_erm.pt",
    build_erm_model=build_erm_model,
    build_backbone=build_backbone,
    load_head_into_linear=load_head_into_linear,
    cache_val_filename="resnet_val_features.pt",
    cache_test_filename="resnet_test_features.pt",
    default_cache_root="cache/resnet50",
    checkpoint_help="Path to an ERM-trained ResNet-50 checkpoint.",
)


def main() -> None:
    ensure_repo_cache_env()
    parser = argparse.ArgumentParser(description="HSFM with a frozen ERM ResNet-50 backbone.")
    add_common_args(parser, RESNET_SPEC, ["waterbirds", "celeba", "dominoes", "metashift"])
    run_hsfm(parser.parse_args(), RESNET_SPEC)


if __name__ == "__main__":
    main()
