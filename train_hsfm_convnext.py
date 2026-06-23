"""HSFM with a frozen ERM ConvNeXt-Base backbone (Table 4a / Table 13)."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from hsfm_core import BackboneSpec, DatasetConfig, add_common_args, ensure_repo_cache_env, run_hsfm


# Table 13 / meta_convnext_backbone_optimization.py defaults:
# n_latents_per_class=32, hard_k=8 (CelebA) or 16 (Waterbirds).
CONVNEXT_DATASET_CONFIGS = {
    "celeba": DatasetConfig(32, 10, 1e-4, 1.0, 15, 8, 40),
    "waterbirds": DatasetConfig(256, 10, 1e-4, 1.0, 15, 64, 40),
}


class ERMConvNeXtB(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        try:
            weights = tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1
            self.model = tv_models.convnext_base(weights=weights)
        except AttributeError:
            self.model = tv_models.convnext_base(pretrained=True)

        linear_idx = None
        for i in range(len(self.model.classifier) - 1, -1, -1):
            if isinstance(self.model.classifier[i], nn.Linear):
                linear_idx = i
                break
        if linear_idx is None:
            raise RuntimeError("Could not find classifier Linear layer in ConvNeXt model.")
        self.classifier_linear_idx = linear_idx
        d = self.model.classifier[linear_idx].in_features
        self.model.classifier[linear_idx] = nn.Linear(d, 2)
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
        if x.min().item() >= 0.0 and x.max().item() <= 1.0:
            x = (x - self.pixel_mean) / self.pixel_std
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x)
        x = self.model.features(x)
        x = self.model.avgpool(x)
        for i, layer in enumerate(self.model.classifier):
            if i == int(self.classifier_linear_idx):
                break
            x = layer(x)
        return x

    def forward(self, x):
        return self.model.classifier(self.extract_features(x))


class ConvNeXtFeatureBackbone(nn.Module):
    def __init__(self, erm_model: ERMConvNeXtB):
        super().__init__()
        self.erm_model = erm_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.erm_model.extract_features(x)


def build_erm_model(_dataset: str | None = None) -> ERMConvNeXtB:
    return ERMConvNeXtB()


def build_backbone(model: ERMConvNeXtB) -> nn.Module:
    return ConvNeXtFeatureBackbone(model)


def load_head_into_linear(model: ERMConvNeXtB, linear: nn.Linear) -> None:
    head = model.model.classifier[int(model.classifier_linear_idx)]
    if isinstance(head, nn.Linear):
        linear.load_state_dict(head.state_dict())


CONVNEXT_SPEC = BackboneSpec(
    name="convnext_b",
    dataset_configs=CONVNEXT_DATASET_CONFIGS,
    default_batch_size=256,
    default_checkpoint="checkpoints/waterbirds_convnext_b.pt",
    build_erm_model=build_erm_model,
    build_backbone=build_backbone,
    load_head_into_linear=load_head_into_linear,
    cache_val_filename="convnext_val_features.pt",
    cache_test_filename="convnext_test_features.pt",
    default_cache_root="cache/convnext_b",
    checkpoint_help="Path to an ERM-trained ConvNeXt-Base checkpoint.",
)


def main() -> None:
    ensure_repo_cache_env()
    parser = argparse.ArgumentParser(description="HSFM with a frozen ERM ConvNeXt-Base backbone.")
    add_common_args(parser, CONVNEXT_SPEC, ["waterbirds", "celeba"])
    run_hsfm(parser.parse_args(), CONVNEXT_SPEC)


if __name__ == "__main__":
    main()
