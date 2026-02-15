
#!/usr/bin/env python3
"""
Fit GMM on vision features.

Usage:
    # Using raw normalized patches (recommended - no pretrained model):
    python fit_gmm.py \
        --use_hf \
        --hf_token YOUR_HF_TOKEN \
        --output_dir ./checkpoints/gmm \
        --use_raw_patches \
        --K 1024

    # Using pretrained DINO features:
    python fit_gmm.py \
        --use_hf \
        --hf_token YOUR_HF_TOKEN \
        --output_dir ./checkpoints/gmm \
        --feature_extractor dinov2_vitb14 \
        --K 1024

    # From folder-based ImageNet:
    python fit_gmm.py \
        --data_dir /path/to/imagenet/train \
        --output_dir ./checkpoints/gmm \
        --use_raw_patches \
        --K 1024
"""

import argparse
import os
from collections import deque

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from gmm import GradientGMM, compute_gmm_metrics
from feature_extractor import FeatureExtractor, RawPatchExtractor
from dataset import ImageNetDataset, create_dataloader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.data import HuggingFaceImageNet


def setup_distributed():
    """Initialize distributed training if available."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if current process is main."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def all_gather_features(features: torch.Tensor, device: str) -> torch.Tensor:
    """Gather features from all ranks."""
    if not dist.is_initialized():
        return features

    world_size = dist.get_world_size()
    local_size = torch.tensor([features.shape[0]], device=device)
    sizes = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(sizes, local_size)
    sizes = [int(s.item()) for s in sizes]

    max_size = max(sizes)
    padded = torch.zeros(max_size, features.shape[1], device=device, dtype=features.dtype)
    padded[:features.shape[0]] = features

    gathered = [torch.zeros_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded)

    result = []
    for i, g in enumerate(gathered):
        result.append(g[:sizes[i]])

    return torch.cat(result, dim=0)


class GMMTrainer:
    """GMM fitting trainer."""

    def __init__(self, args):
        self.args = args

        self.rank, self.local_rank, self.world_size = setup_distributed()
        self.device = f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu"

        if is_main_process():
            os.makedirs(args.output_dir, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

        # Create feature extractor (raw patches or pretrained model)
        if args.use_raw_patches:
            self.extractor = RawPatchExtractor(
                patch_size=args.patch_size,
                img_size=args.img_size,
                normalize=args.patch_normalize,
                device=self.device,
            )
        else:
            self.extractor = FeatureExtractor(args.feature_extractor, device=self.device)
        self.feature_dim = self.extractor.feature_dim

        self.gmm = self._init_gmm()

        if dist.is_initialized():
            self.gmm = DDP(
                self.gmm,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )

        self.gmm_module = self.gmm.module if hasattr(self.gmm, "module") else self.gmm

        self.optimizer = torch.optim.Adam(self.gmm.parameters(), lr=args.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.n_sgd_steps,
            eta_min=args.lr * 0.01,
        )

    def _init_gmm(self) -> GradientGMM:
        """Initialize or load GMM."""
        if self.args.resume and os.path.exists(self.args.resume):
            gmm = GradientGMM.load(self.args.resume, device=self.device)
            if is_main_process():
                print(f"[Resume] Loaded GMM from {self.args.resume}")
        else:
            gmm = GradientGMM(self.args.K, self.feature_dim, device=self.device)
            if is_main_process():
                print(f"[Init] Created GMM with K={self.args.K}, dim={self.feature_dim}")
        return gmm

    def fit(self):
        """Run GMM fitting."""
        if is_main_process():
            self._print_config()

        # Create dataset from HuggingFace or folder
        if self.args.use_hf:
            dataset = HuggingFaceImageNet(
                split="train",
                transform=self.extractor.transform,
                hf_token=self.args.hf_token,
                cache_dir=self.args.hf_cache_dir,
                max_samples=self.args.max_images,
            )
        else:
            dataset = ImageNetDataset(
                self.args.data_dir,
                transform=self.extractor.transform,
                max_samples=self.args.max_images,
            )

        if dist.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=True)
            dataloader = DataLoader(
                dataset,
                batch_size=self.args.batch_size,
                sampler=sampler,
                num_workers=self.args.num_workers,
                pin_memory=True,
            )
        else:
            dataloader = create_dataloader(
                dataset,
                batch_size=self.args.batch_size,
                num_workers=self.args.num_workers,
                shuffle=True,
            )

        buffer = []
        buffer_tokens = 0
        total_images = 0
        n_updates = 0
        initialized = self.args.resume is not None

        metrics_history = {k: deque(maxlen=10) for k in ["loss", "alive", "nll"]}
        pbar = tqdm(dataloader, desc="Fitting GMM", disable=not is_main_process())

        for batch in pbar:
            if isinstance(batch, (tuple, list)):
                images = batch[0]
            else:
                images = batch

            images = images.to(self.device)

            with torch.no_grad():
                features = self.extractor(images, return_patch_tokens=True)
                features = features.reshape(-1, self.feature_dim)

            buffer.append(features)
            buffer_tokens += features.shape[0]
            total_images += images.shape[0]

            if buffer_tokens >= self.args.tokens_per_update // self.world_size:
                batch_features = torch.cat(buffer, dim=0)

                if dist.is_initialized():
                    batch_features = all_gather_features(batch_features, self.device)

                if batch_features.shape[0] > self.args.max_tokens_per_update:
                    indices = torch.randperm(batch_features.shape[0])[:self.args.max_tokens_per_update]
                    batch_features = batch_features[indices]

                if not initialized:
                    self.gmm_module.init_from_data(batch_features, method="kmeans++")
                    initialized = True

                avg_loss = self._sgd_update(batch_features)
                n_updates += 1

                if is_main_process():
                    metrics = compute_gmm_metrics(self.gmm_module, batch_features)
                    metrics_history["loss"].append(avg_loss)
                    metrics_history["alive"].append(metrics["alive"])
                    metrics_history["nll"].append(metrics["nll"])

                    pbar.set_postfix(
                        images=f"{total_images // 1000}k",
                        updates=n_updates,
                        loss=f"{avg_loss:.2f}",
                        alive=f"{metrics['alive']}/{self.args.K}",
                    )

                buffer = []
                buffer_tokens = 0

                if dist.is_initialized():
                    dist.barrier()

            if self.args.save_every > 0 and n_updates > 0 and n_updates % self.args.save_every == 0:
                if is_main_process():
                    ckpt_path = os.path.join(self.args.output_dir, f"gmm_update{n_updates}.pt")
                    self.gmm_module.save(ckpt_path)

            if self.args.max_updates > 0 and n_updates >= self.args.max_updates:
                break

        if buffer and is_main_process():
            batch_features = torch.cat(buffer, dim=0)
            self._sgd_update(batch_features)

        pbar.close()

        if is_main_process():
            gmm_path = os.path.join(self.args.output_dir, "gmm.pt")
            self.gmm_module.save(gmm_path)
            self._print_summary(total_images, n_updates, gmm_path)

        cleanup_distributed()

    def _sgd_update(self, features: torch.Tensor) -> float:
        """Run SGD steps on features."""
        self.gmm.train()
        losses = []

        for step in range(self.args.n_sgd_steps):
            indices = torch.randperm(features.shape[0], device=self.device)
            indices = indices[:self.args.sgd_batch_size]
            mini_batch = features[indices]

            self.optimizer.zero_grad()
            loss = self.gmm(mini_batch, chunk_size=self.args.chunk_size)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.gmm.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            losses.append(loss.item())

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.args.n_sgd_steps,
            eta_min=self.args.lr * 0.01,
        )

        return sum(losses) / len(losses)

    def _print_config(self):
        """Print training configuration."""
        print("=" * 60)
        print("[GMM Fitting] Vision Features")
        print("=" * 60)
        if self.args.use_hf:
            print("  Data source: HuggingFace (ILSVRC/imagenet-1k)")
        else:
            print(f"  Data source: {self.args.data_dir}")
        if self.args.use_raw_patches:
            print(f"  Feature extractor: Raw patches ({self.args.patch_size}x{self.args.patch_size})")
            print(f"  Patch normalization: {self.args.patch_normalize}")
        else:
            print(f"  Feature extractor: {self.args.feature_extractor}")
        print(f"  Feature dim: {self.feature_dim}")
        print(f"  K (clusters): {self.args.K}")
        print(f"  World size: {self.world_size}")
        print(f"  Device: {self.device}")
        print("=" * 60)

    def _print_summary(self, total_images: int, n_updates: int, gmm_path: str):
        """Print final summary."""
        print(f"\n[GMM] Processed {total_images} images, {n_updates} updates")
        print(f"\n[Done] GMM saved to: {gmm_path}")
        print("\nNext step - run JEPA training:")
        print(f"  python train/jepa/train.py --gmm_path {gmm_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit GMM on pretrained vision features",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data_dir",
        default=None,
        help="Path to ImageNet train directory (required if not using --use_hf)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for GMM checkpoint",
    )

    # HuggingFace dataset options
    parser.add_argument(
        "--use_hf",
        action="store_true",
        help="Use HuggingFace ImageNet dataset instead of folder-based",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="HuggingFace authentication token",
    )
    parser.add_argument(
        "--hf_cache_dir",
        type=str,
        default=None,
        help="HuggingFace dataset cache directory",
    )

    # Feature extraction options
    parser.add_argument(
        "--use_raw_patches",
        action="store_true",
        help="Use raw normalized patches instead of pretrained features (recommended)",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=16,
        help="Patch size for raw patch extraction",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Input image size",
    )
    parser.add_argument(
        "--patch_normalize",
        type=str,
        default="per_patch",
        choices=["per_patch", "global", "none"],
        help="Normalization mode for raw patches",
    )
    parser.add_argument(
        "--feature_extractor",
        default="dinov2_vitb14",
        choices=list(FeatureExtractor.SUPPORTED_MODELS.keys()),
        help="Pretrained feature extractor (ignored if --use_raw_patches)",
    )
    parser.add_argument("--K", type=int, default=1024, help="Number of GMM components")

    parser.add_argument("--batch_size", type=int, default=64, help="Image batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--max_images", type=int, default=None, help="Max images to use")

    parser.add_argument(
        "--tokens_per_update",
        type=int,
        default=5_000_000,
        help="Tokens to accumulate before GMM update",
    )
    parser.add_argument(
        "--max_tokens_per_update",
        type=int,
        default=10_000_000,
        help="Max tokens per GMM update",
    )

    parser.add_argument("--n_sgd_steps", type=int, default=1000, help="SGD steps per update")
    parser.add_argument("--sgd_batch_size", type=int, default=8192, help="SGD mini-batch size")
    parser.add_argument("--chunk_size", type=int, default=4096, help="Chunk size for log-prob")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")

    parser.add_argument("--max_updates", type=int, default=0, help="Max GMM updates (0=unlimited)")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N updates")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate arguments
    if not args.use_hf and args.data_dir is None:
        raise ValueError("Either --data_dir or --use_hf must be specified")

    trainer = GMMTrainer(args)
    trainer.fit()


if __name__ == "__main__":
    main()
