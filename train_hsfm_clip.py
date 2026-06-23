"""HSFM in CLIP image-embedding space (Table 4b / Sec. 5.3).

Optimizes support embeddings from a frozen CLIP vision encoder (via Stable Diffusion
unCLIP image encoder). Supports Waterbirds and CelebA* (balanced CelebA subsample).
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.transforms.functional import to_pil_image

from types import SimpleNamespace

from diffusers import StableUnCLIPImg2ImgPipeline
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from CelebA import CelebADataset
from Waterbirds import get_waterbird_dataset
from hsfm_core import (
    DatasetConfig,
    TeeIO,
    apply_dataset_defaults,
    ensure_repo_cache_env,
    eval_worst_group_accuracy,
    extract_model_state_dict,
    format_group_values,
    forward_linear,
    inner_loop_adapt_head,
    preferred_device,
    select_hard_set,
)


CLIP_DATASET_CONFIGS = {
    "waterbirds": DatasetConfig(32, 10, 1e-4, 5e-1, 30, 64, 30),
    "celeba": DatasetConfig(32, 10, 1e-4, 5e-1, 30, 64, 30),
}


class IdentityTransform:
    def __call__(self, x):
        return x


def pil_collate(batch):
    img_list, label_list, env_list = [], [], []
    for sample in batch:
        if len(sample) == 4:
            img1, _img2, label_onehot, env_onehot = sample
        elif len(sample) == 3:
            img1, label_onehot, env_onehot = sample
        else:
            raise ValueError(f"Unexpected sample format with {len(sample)} fields.")
        img_list.append(img1)
        label_list.append(label_onehot)
        env_list.append(env_onehot)
    labels = torch.stack(label_list, dim=0)
    envs = torch.stack(env_list, dim=0)
    return img_list, labels, envs


def tensor_to_pil(img):
    if torch.is_tensor(img):
        return to_pil_image(img.detach().cpu().clamp(0, 1))
    return img


def extract_image_and_class_id(sample):
    if len(sample) == 4:
        img1, _img2, label_onehot, _env = sample
    elif len(sample) == 3:
        img1, label_onehot, _env = sample
    else:
        raise ValueError(f"Unexpected sample format with {len(sample)} fields.")
    class_id = int(label_onehot.argmax().item()) if torch.is_tensor(label_onehot) else int(label_onehot)
    return img1, class_id


def load_unclip_pipe(model_id: str, device: torch.device):
    """Load only the unCLIP vision encoder + preprocessor (not the full SD pipeline)."""
    print(f"Loading unCLIP image encoder from {model_id} ...")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        model_id, subfolder="image_encoder"
    ).to(device)
    image_encoder.eval()
    processor = CLIPImageProcessor.from_pretrained(model_id, subfolder="feature_extractor")
    return SimpleNamespace(
        image_encoder=image_encoder,
        feature_extractor=processor,
        image_processor=processor,
    )


def load_unclip_pipe_full(model_id: str, device: torch.device) -> StableUnCLIPImg2ImgPipeline:
    """Full StableUnCLIPImg2ImgPipeline (needed only for image generation / visualization)."""
    return StableUnCLIPImg2ImgPipeline.from_pretrained(model_id).to(device)


def get_pipe_processor(pipe):
    if hasattr(pipe, "feature_extractor") and pipe.feature_extractor is not None:
        return pipe.feature_extractor
    if hasattr(pipe, "image_processor") and pipe.image_processor is not None:
        return pipe.image_processor
    raise RuntimeError("UnCLIP pipeline is missing feature_extractor/image_processor.")


@torch.no_grad()
def compute_pipe_embeddings(loader: DataLoader, pipe, device: torch.device):
    all_embeds, all_labels, all_envs = [], [], []
    processor = get_pipe_processor(pipe)
    for img_list, label_onehot, env_onehot in loader:
        labels = label_onehot.argmax(dim=1)
        envs = env_onehot.argmax(dim=1)
        inputs = processor(images=img_list, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(device=device, dtype=pipe.image_encoder.dtype)
        embeds = pipe.image_encoder(pixel_values).image_embeds
        all_embeds.append(embeds.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_envs.append(envs.detach().cpu())
    return torch.cat(all_embeds, dim=0), torch.cat(all_labels, dim=0), torch.cat(all_envs, dim=0)


@torch.no_grad()
def compute_dataset_embeds_for_indices(
    dataset,
    indices: list[int],
    pipe,
    device: torch.device,
) -> torch.Tensor:
    images = []
    for idx in indices:
        sample = dataset[int(idx)]
        img, _class_id = extract_image_and_class_id(sample)
        images.append(tensor_to_pil(img))
    processor = get_pipe_processor(pipe)
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs.pixel_values.to(device=device, dtype=pipe.image_encoder.dtype)
    return pipe.image_encoder(pixel_values).image_embeds


def dataset_class_index_tensors(dataset):
    class0, class1 = [], []
    for idx in range(len(dataset)):
        _img, class_id = extract_image_and_class_id(dataset[idx])
        if class_id == 0:
            class0.append(idx)
        elif class_id == 1:
            class1.append(idx)
        else:
            raise ValueError(f"Expected binary labels, got class_id={class_id} at idx {idx}.")
    return torch.tensor(class0, dtype=torch.long), torch.tensor(class1, dtype=torch.long)


def subsample_celeba_by_group(dataset: CelebADataset, group_counts: dict[tuple[int, int], int], seed: int) -> Subset:
    y = torch.tensor(dataset.y_array)
    gender = torch.tensor(dataset.gender_array)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    selected = []
    for (blond, male), n in group_counts.items():
        idx = torch.where((y == int(blond)) & (gender == int(male)))[0]
        if idx.numel() < int(n):
            raise ValueError(
                f"Not enough CelebA samples for group (blond={blond}, male={male}). "
                f"Requested {n}, found {int(idx.numel())}."
            )
        perm = torch.randperm(idx.numel(), generator=g)[: int(n)]
        selected.append(idx[perm])

    all_idx = torch.cat(selected, dim=0)
    all_idx = all_idx[torch.randperm(all_idx.numel(), generator=g)]
    return Subset(dataset, all_idx.tolist())


def load_datasets(args):
    t_identity = IdentityTransform()
    if args.dataset == "waterbirds":
        train_dataset = get_waterbird_dataset("train", t_identity, t_identity, root_dir=args.waterbirds_root_dir)
        val_dataset = get_waterbird_dataset("val", t_identity, t_identity, root_dir=args.waterbirds_root_dir)
        test_dataset = get_waterbird_dataset("test", t_identity, t_identity, root_dir=args.waterbirds_root_dir)
    elif args.dataset == "celeba":
        if not args.celeba_star:
            raise ValueError("CLIP experiments use CelebA* only; pass --celeba_star.")
        train_base = CelebADataset("train", root_dir=args.celeba_root_dir, transform=t_identity)
        val_base = CelebADataset("val", root_dir=args.celeba_root_dir, transform=t_identity)
        test_base = CelebADataset("test", root_dir=args.celeba_root_dir, transform=t_identity)
        train_counts = {(1, 0): 5000, (0, 1): 5000, (1, 1): 100, (0, 0): 100}
        eval_counts = {(1, 0): 100, (0, 1): 100, (1, 1): 100, (0, 0): 100}
        train_dataset = subsample_celeba_by_group(train_base, train_counts, seed=int(args.seed))
        val_dataset = subsample_celeba_by_group(val_base, eval_counts, seed=int(args.seed) + 1)
        test_dataset = subsample_celeba_by_group(test_base, eval_counts, seed=int(args.seed) + 2)
    else:
        raise ValueError(f"Unsupported CLIP dataset: {args.dataset}")
    return train_dataset, val_dataset, test_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="HSFM with frozen CLIP vision embeddings.")
    parser.add_argument("--dataset", type=str, default="waterbirds", choices=["waterbirds", "celeba"])
    parser.add_argument("--waterbirds_root_dir", type=str, default="data/waterbird_complete95_forest2water2")
    parser.add_argument("--celeba_root_dir", type=str, default="data/celeba")
    parser.add_argument(
        "--celeba_star",
        action="store_true",
        help="Required for CelebA: balanced CelebA* subsample (Sec. 7.2 / Table 7).",
    )
    parser.add_argument(
        "--clip_model",
        type=str,
        default="sudoparsa/stable-diffusion-2-1-unclip",
        help="Hugging Face repo for StableUnCLIPImg2ImgPipeline (paper / Meta-learning-latent default).",
    )
    parser.add_argument(
        "--classifier_checkpoint",
        type=str,
        default="checkpoints/clip_linear_classifier_waterbirds.pt",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--support_size_per_class", type=int, default=None)
    parser.add_argument("--T", type=int, default=None)
    parser.add_argument("--inner_lr", type=float, default=None)
    parser.add_argument("--outer_lr", type=float, default=None)
    parser.add_argument("--KH", type=int, default=None)
    parser.add_argument("--K_hard", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--cache_root_dir", type=str, default="cache/clip")
    parser.add_argument("--refresh_cache", action="store_true")
    parser.add_argument("--save_path", type=str, default="outputs/hsfm_clip_final.pt")
    parser.add_argument("--best_save_path", type=str, default="outputs/hsfm_clip_best.pt")
    parser.add_argument("--save_repr_checkpoints", action="store_true")
    parser.add_argument("--repr_checkpoint_root", type=str, default="outputs/repr_checkpoints")
    return parser.parse_args()


def main() -> None:
    ensure_repo_cache_env()
    args = parse_args()
    apply_dataset_defaults(args, CLIP_DATASET_CONFIGS)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"hsfm_clip_{args.dataset}_{ts}.log"
    log_fh = open(log_file, "a", encoding="utf-8")
    sys.stdout = TeeIO(sys.__stdout__, log_fh)
    sys.stderr = TeeIO(sys.__stderr__, log_fh)

    print(f"Logging to: {log_file}")
    print("HSFM CLIP training configuration:")
    for key, value in sorted(vars(args).items()):
        print(f"  {key}={value}")

    torch.manual_seed(int(args.seed))
    device = preferred_device()
    print(f"Device: {device}")

    train_dataset, val_dataset, test_dataset = load_datasets(args)
    train_loader = DataLoader(
        train_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=4, collate_fn=pil_collate
    )
    val_loader = DataLoader(
        val_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=4, collate_fn=pil_collate
    )
    test_loader = DataLoader(
        test_dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=4, collate_fn=pil_collate
    )

    cache_dir = Path(args.cache_root_dir) / args.dataset
    if args.celeba_star and args.dataset == "celeba":
        cache_dir = cache_dir / "celeba_star"
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_cache = cache_dir / "val_embeddings.pt"
    test_cache = cache_dir / "test_embeddings.pt"

    if val_cache.exists() and test_cache.exists() and not args.refresh_cache:
        val_feats, val_labels, val_envs = torch.load(val_cache, map_location="cpu")
        test_feats, test_labels, test_envs = torch.load(test_cache, map_location="cpu")
    else:
        pipe = load_unclip_pipe(args.clip_model, device)
        print("Caching validation CLIP embeddings...")
        val_feats, val_labels, val_envs = compute_pipe_embeddings(val_loader, pipe, device)
        print("Caching test CLIP embeddings...")
        test_feats, test_labels, test_envs = compute_pipe_embeddings(test_loader, pipe, device)
        torch.save((val_feats, val_labels, val_envs), val_cache)
        torch.save((test_feats, test_labels, test_envs), test_cache)

    pipe = load_unclip_pipe(args.clip_model, device)
    class0_idx, class1_idx = dataset_class_index_tensors(train_dataset)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(args.seed))

    embed_dim = int(val_feats.shape[1])
    base_clf = nn.Linear(embed_dim, 2).to(device)
    ckpt_path = Path(args.classifier_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Linear CLIP classifier checkpoint not found: {ckpt_path}")
    ckpt_obj = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    base_clf.load_state_dict(extract_model_state_dict(ckpt_obj))
    base_init_state = {k: v.detach().clone() for k, v in base_clf.state_dict().items()}
    theta_0 = {"weight": base_clf.weight.detach().clone(), "bias": base_clf.bias.detach().clone()}

    eval_n_groups = 4
    val_avg, val_wga, val_groups = eval_worst_group_accuracy(
        val_feats, val_labels, val_envs, theta_0, device, n_groups=eval_n_groups
    )
    print(
        f"ERM baseline (validation): avg_acc={val_avg:.2f}% "
        f"worst_group_acc={val_wga:.2f}% groups={format_group_values(val_groups)}"
    )

    n_support = int(args.support_size_per_class)
    idx0 = class0_idx[torch.randperm(len(class0_idx), generator=g)[:n_support]]
    idx1 = class1_idx[torch.randperm(len(class1_idx), generator=g)[:n_support]]
    init_indices = [int(i) for i in torch.cat([idx0, idx1], dim=0).tolist()]

    support_init = compute_dataset_embeds_for_indices(train_dataset, init_indices, pipe, device)
    support_emb = nn.Parameter(support_init.clone())
    support_labels = torch.cat(
        [torch.zeros((n_support,), dtype=torch.long), torch.ones((n_support,), dtype=torch.long)],
        dim=0,
    ).to(device)

    base_clf.load_state_dict(base_init_state)
    theta_0 = {"weight": base_clf.weight.detach().clone(), "bias": base_clf.bias.detach().clone()}
    head_opt = torch.optim.Adam(base_clf.parameters(), lr=float(args.inner_lr))
    support_opt = torch.optim.Adam([support_emb], lr=float(args.outer_lr))

    best_worst_group = -1.0
    best_state = None

    for epoch in range(int(args.epochs)):
        hard_x, hard_y = select_hard_set(val_feats, val_labels, theta_0, int(args.K_hard), device)
        last_outer_loss = None
        for _ in range(int(args.KH)):
            theta = inner_loop_adapt_head(
                support_emb, support_labels, theta_0, int(args.T), float(args.inner_lr)
            )
            logits_outer = forward_linear(hard_x, theta)
            loss_outer = nn.CrossEntropyLoss()(logits_outer, hard_y)
            support_opt.zero_grad(set_to_none=True)
            loss_outer.backward()
            torch.nn.utils.clip_grad_norm_([support_emb], max_norm=10.0)
            support_opt.step()
            last_outer_loss = float(loss_outer.item())

        for _ in range(int(args.T)):
            head_opt.zero_grad(set_to_none=True)
            logits = base_clf(support_emb.detach())
            loss_head = nn.CrossEntropyLoss()(logits, support_labels)
            loss_head.backward()
            head_opt.step()

        theta_0 = {"weight": base_clf.weight.detach().clone(), "bias": base_clf.bias.detach().clone()}

        with torch.no_grad():
            val_avg, val_wga, val_groups = eval_worst_group_accuracy(
                val_feats, val_labels, val_envs, theta_0, device, n_groups=eval_n_groups
            )
            print(
                f"[epoch {epoch:03d}] outer_loss={last_outer_loss:.4f} "
                f"val_avg_acc={val_avg:.2f}% val_worst_group_acc={val_wga:.2f}% "
                f"groups={format_group_values(val_groups)}"
            )
            if val_wga >= best_worst_group:
                best_worst_group = val_wga
                best_state = {
                    "support_emb": support_emb.detach().cpu(),
                    "support_init": support_init.detach().cpu(),
                    "support_labels": support_labels.detach().cpu(),
                    "theta": {k: v.detach().cpu() for k, v in theta_0.items()},
                    "epoch": int(epoch),
                    "val_avg_acc": float(val_avg),
                    "val_worst_group_acc": float(val_wga),
                    "group_acc": val_groups,
                    "init_indices": init_indices,
                    "backbone": "clip",
                }

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "support_emb": support_emb.detach().cpu(),
            "support_labels": support_labels.detach().cpu(),
            "theta": theta_0,
            "dataset": args.dataset,
            "backbone": "clip",
        },
        save_path,
    )
    print(f"Saved final checkpoint: {save_path}")

    if best_state is None:
        return

    best_path = Path(args.best_save_path)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, best_path)
    print(
        f"Saved best checkpoint: {best_path} "
        f"(val_worst_group_acc={best_state['val_worst_group_acc']:.2f}% at epoch {best_state['epoch']})"
    )

    if args.save_repr_checkpoints:
        repr_dir = Path(args.repr_checkpoint_root) / "clip" / args.dataset
        if args.celeba_star and args.dataset == "celeba":
            repr_dir = repr_dir / "celeba_star"
        repr_dir.mkdir(parents=True, exist_ok=True)
        repr_path = repr_dir / "best_support_embeddings.pt"
        torch.save(
            {
                "dataset": args.dataset,
                "backbone": "clip",
                "best_epoch": int(best_state["epoch"]),
                "init_indices": best_state["init_indices"],
                "support_labels": best_state["support_labels"],
                "support_before": best_state["support_init"],
                "support_after": best_state["support_emb"],
                "val_worst_group_acc": float(best_state["val_worst_group_acc"]),
            },
            repr_path,
        )
        print(f"Saved representation checkpoint for unCLIP visualization: {repr_path}")

    best_theta = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in best_state["theta"].items()
    }
    with torch.no_grad():
        test_avg, test_wga, test_groups = eval_worst_group_accuracy(
            test_feats, test_labels, test_envs, best_theta, device, n_groups=eval_n_groups
        )
        print(
            f"Best model (test): avg_acc={test_avg:.2f}% "
            f"worst_group_acc={test_wga:.2f}% groups={format_group_values(test_groups)}"
        )


if __name__ == "__main__":
    main()
