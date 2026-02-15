#!/usr/bin/env python3
"""
JEPA training with frozen GMM supervision for vision.

Usage:
    # Single GPU (folder-based ImageNet)
    python train.py \
        --data_dir /path/to/imagenet/train \
        --output_dir ./checkpoints/jepa \
        --gmm_path ./checkpoints/gmm/gmm.pt

    # Single GPU (HuggingFace ImageNet)
    python train.py \
        --use_hf \
        --hf_token YOUR_HF_TOKEN \
        --output_dir ./checkpoints/jepa \
        --gmm_path ./checkpoints/gmm/gmm.pt

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train.py \
        --use_hf \
        --output_dir ./checkpoints/jepa \
        --gmm_path ./checkpoints/gmm/gmm.pt
"""

import argparse
import json
import os
from collections import deque

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from model import create_model, create_target_encoder, VisionEncoder
from dataset import create_jepa_dataloader
from masking import MaskGenerator
from utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_rank,
    get_world_size,
    ema_update,
    unwrap,
    count_parameters,
    save_checkpoint,
    load_checkpoint,
    AverageMeter,
    linear_scheduler,
)

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gmm import FrozenGMM
from gmm.feature_extractor import RawPatchExtractor
from data import create_hf_jepa_dataloader


def train(args):
    """Main training loop."""
    rank, local_rank, world_size = setup_distributed()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    if is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    online = create_model(
        args.model,
        img_size=args.img_size,
        k=args.K,
        drop_rate=args.drop_rate,
    )
    online = online.to(device)

    if is_main_process():
        params = count_parameters(online)
        print(f"[Model] {args.model}: {params['total_millions']:.1f}M params")

    target = create_target_encoder(online)
    target = target.to(device)

    optimizer = torch.optim.AdamW(
        online.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    global_step = 0

    if args.resume and os.path.exists(args.resume):
        checkpoint = load_checkpoint(args.resume, online, target, optimizer, device)
        global_step = checkpoint.get("step", 0)
        if is_main_process():
            print(f"[Resume] Starting from step {global_step}")
    else:
        ema_update(target, online, decay=0.0)

    if dist.is_initialized():
        online = DDP(online, device_ids=[local_rank], output_device=local_rank)

    if not os.path.exists(args.gmm_path):
        raise FileNotFoundError(f"GMM not found: {args.gmm_path}")

    gmm = FrozenGMM.load(args.gmm_path, device=device, temperature=args.cluster_temperature)
    if is_main_process():
        print(f"[GMM] Loaded K={gmm.k}, dim={gmm.dim}")

    # Create raw patch extractor if GMM was trained on raw patches
    raw_patch_extractor = None
    if args.gmm_on_raw_patches:
        raw_patch_extractor = RawPatchExtractor(
            patch_size=16,
            img_size=args.img_size,
            normalize=args.patch_normalize,
            device=device,
        )
        if is_main_process():
            print(f"[GMM] Using raw patches for cluster supervision")

    # Create dataloader from HuggingFace or folder
    if args.use_hf:
        dataloader = create_hf_jepa_dataloader(
            split="train",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            img_size=args.img_size,
            hf_token=args.hf_token,
            cache_dir=args.hf_cache_dir,
            max_samples=args.max_samples,
            distributed=dist.is_initialized(),
            rank=rank,
            world_size=world_size,
        )
    else:
        dataloader = create_jepa_dataloader(
            root=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            img_size=args.img_size,
            distributed=dist.is_initialized(),
            rank=rank,
            world_size=world_size,
        )

    num_patches = (args.img_size // 16) ** 2
    grid_size = args.img_size // 16
    mask_generator = MaskGenerator(
        num_patches=num_patches,
        grid_size=grid_size,
        mask_type=args.mask_type,
        mask_ratio=args.mask_ratio,
        num_blocks=args.num_mask_blocks,
    )

    if is_main_process():
        print_config(args, num_patches)

    metrics = {k: deque(maxlen=50) for k in ["jepa", "cluster", "cw"]}
    pbar = tqdm(
        total=args.max_steps,
        disable=not is_main_process(),
        initial=global_step,
        desc="Training",
    )

    epoch = 0
    while global_step < args.max_steps:
        if hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        for batch in dataloader:
            if global_step >= args.max_steps:
                break

            online_view, target_view = batch
            online_view = online_view.to(device)
            target_view = target_view.to(device)

            b = online_view.shape[0]
            mask = mask_generator(b, device)

            with torch.no_grad():
                z_target = target(target_view)

                # Compute soft cluster labels from GMM
                if raw_patch_extractor is not None:
                    # GMM was trained on raw normalized patches
                    raw_patches = raw_patch_extractor(target_view, return_patch_tokens=True)
                    raw_patches_flat = raw_patches.reshape(-1, raw_patches.shape[-1])
                    soft_labels = gmm.soft_assign(raw_patches_flat)
                elif gmm.dim == unwrap(online).embed_dim:
                    # GMM dim matches encoder dim - use encoder features
                    soft_labels = gmm.soft_assign(z_target)
                else:
                    # GMM dim differs - use patch embeddings
                    patches = unwrap(online).patch_embed(target_view)
                    patches_flat = patches.reshape(-1, patches.shape[-1])
                    soft_labels = gmm.soft_assign(patches_flat)

            z_agg, z_pred, cluster_logits = online(online_view, mask)

            masked_positions = (1 - mask).bool()
            masked_positions_3d = masked_positions.unsqueeze(-1)

            z_pred_masked = z_pred[masked_positions_3d.expand_as(z_pred)].view(-1, z_pred.shape[-1])
            z_target_masked = z_target[masked_positions_3d.expand_as(z_target)].view(-1, z_target.shape[-1])

            jepa_loss = F.mse_loss(z_pred_masked, z_target_masked.detach())

            cluster_logits_flat = cluster_logits.reshape(-1, args.K)
            masked_flat = masked_positions.reshape(-1)

            if masked_flat.any():
                pred_log_probs = F.log_softmax(cluster_logits_flat[masked_flat], dim=-1)
                soft_tgt = soft_labels.reshape(-1, args.K)[masked_flat]
                cluster_loss = F.kl_div(pred_log_probs, soft_tgt, reduction="batchmean")
            else:
                cluster_loss = torch.tensor(0.0, device=device)

            cluster_weight = linear_scheduler(
                args.cluster_weight_start,
                args.cluster_weight_end,
                global_step,
                args.max_steps,
            )
            loss = jepa_loss + cluster_weight * cluster_loss

            if torch.isnan(loss):
                if is_main_process():
                    print(f"[WARNING] NaN loss at step {global_step}, skipping")
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), args.grad_clip)
            optimizer.step()

            ema_update(target, unwrap(online), decay=args.ema_decay)

            metrics["jepa"].append(jepa_loss.item())
            metrics["cluster"].append(cluster_loss.item())
            metrics["cw"].append(cluster_weight)

            global_step += 1
            pbar.update(1)

            if global_step % args.log_every == 0 and is_main_process():
                avgs = {k: sum(v) / len(v) for k, v in metrics.items()}
                pbar.set_postfix(
                    jepa=f"{avgs['jepa']:.4f}",
                    cluster=f"{avgs['cluster']:.4f}",
                    cw=f"{avgs['cw']:.3f}",
                )

                log_path = os.path.join(args.output_dir, "log.txt")
                with open(log_path, "a") as f:
                    f.write(f"{global_step}\t{avgs['jepa']:.6f}\t{avgs['cluster']:.6f}\t{avgs['cw']:.4f}\n")

            if args.save_every > 0 and global_step % args.save_every == 0:
                if is_main_process():
                    ckpt_path = os.path.join(args.output_dir, f"checkpoint_{global_step}.pt")
                    save_checkpoint(ckpt_path, online, target, optimizer, global_step)

                if dist.is_initialized():
                    dist.barrier()

        epoch += 1

    pbar.close()

    if is_main_process():
        final_path = os.path.join(args.output_dir, "checkpoint_final.pt")
        save_checkpoint(final_path, online, target, optimizer, global_step)
        print(f"[Done] Training complete at step {global_step}")

    cleanup_distributed()


def print_config(args, num_patches: int):
    """Print training configuration."""
    print("=" * 60)
    print("[JEPA + GMM] Vision Training")
    print("=" * 60)
    if args.use_hf:
        print("  Data source: HuggingFace (ILSVRC/imagenet-1k)")
    else:
        print(f"  Data source: {args.data_dir}")
    print(f"  Model: {args.model}")
    print(f"  Image size: {args.img_size}")
    print(f"  Num patches: {num_patches}")
    print(f"  K (clusters): {args.K}")
    if args.gmm_on_raw_patches:
        print(f"  GMM features: Raw patches (normalize={args.patch_normalize})")
    else:
        print(f"  GMM features: Encoder/patch embeddings")
    print(f"  Mask type: {args.mask_type}")
    print(f"  Mask ratio: {args.mask_ratio}")
    print(f"  Batch size: {args.batch_size} x {get_world_size()} GPUs")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Cluster weight: {args.cluster_weight_start} -> {args.cluster_weight_end}")
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(
        description="JEPA training with GMM supervision",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data_dir", default=None, help="ImageNet train directory (required if not using --use_hf)")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--gmm_path", required=True, help="Path to GMM checkpoint")

    # HuggingFace dataset options
    parser.add_argument("--use_hf", action="store_true", help="Use HuggingFace ImageNet dataset")
    parser.add_argument("--hf_token", type=str, default=None, help="HuggingFace authentication token")
    parser.add_argument("--hf_cache_dir", type=str, default=None, help="HuggingFace dataset cache directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to use (for debugging)")

    parser.add_argument(
        "--model",
        default="vit_base_patch16",
        choices=["vit_small_patch16", "vit_base_patch16", "vit_large_patch16"],
        help="Model architecture",
    )
    parser.add_argument("--img_size", type=int, default=224, help="Input image size")
    parser.add_argument("--K", type=int, default=1024, help="Number of clusters")

    parser.add_argument("--mask_type", default="block", choices=["block", "random"])
    parser.add_argument("--mask_ratio", type=float, default=0.75, help="Mask ratio for random masking")
    parser.add_argument("--num_mask_blocks", type=int, default=4, help="Number of mask blocks")

    parser.add_argument("--batch_size", type=int, default=64, help="Batch size per GPU")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--max_steps", type=int, default=100000, help="Total training steps")

    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay")
    parser.add_argument("--drop_rate", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping")

    parser.add_argument("--ema_decay", type=float, default=0.996, help="EMA decay for target")
    parser.add_argument("--cluster_temperature", type=float, default=1.0, help="GMM temperature")
    parser.add_argument("--cluster_weight_start", type=float, default=1.0)
    parser.add_argument("--cluster_weight_end", type=float, default=0.01)

    # Raw patch GMM options
    parser.add_argument(
        "--gmm_on_raw_patches",
        action="store_true",
        help="GMM was trained on raw patches (use raw patches for cluster supervision)",
    )
    parser.add_argument(
        "--patch_normalize",
        type=str,
        default="per_patch",
        choices=["per_patch", "global", "none"],
        help="Normalization mode for raw patches (must match GMM training)",
    )

    parser.add_argument("--log_every", type=int, default=10, help="Log interval")
    parser.add_argument("--save_every", type=int, default=5000, help="Checkpoint interval")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate arguments
    if not args.use_hf and args.data_dir is None:
        raise ValueError("Either --data_dir or --use_hf must be specified")

    train(args)


if __name__ == "__main__":
    main()
