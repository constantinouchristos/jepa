"""Block masking utilities for vision JEPA."""

import math
import random
from typing import Tuple

import torch


def sample_block_mask(
    batch_size: int,
    num_patches: int,
    grid_size: int,
    num_blocks: int = 4,
    min_keep: float = 0.1,
    aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
    scale_range: Tuple[float, float] = (0.15, 0.4),
    device: str = "cuda",
) -> torch.Tensor:
    """
    Generate block masks for spatial masking (I-JEPA style).

    Args:
        batch_size: Batch size.
        num_patches: Total number of patches (grid_size^2).
        grid_size: Grid dimension (H = W).
        num_blocks: Number of blocks to mask.
        min_keep: Minimum fraction of patches to keep visible.
        aspect_ratio_range: (min, max) aspect ratio of mask blocks.
        scale_range: (min, max) scale of each block relative to image.
        device: Torch device.

    Returns:
        Binary mask [B, N] where 1 = visible, 0 = masked.
    """
    masks = []

    for _ in range(batch_size):
        mask = torch.ones(num_patches, device=device)

        for _ in range(num_blocks):
            aspect_ratio = random.uniform(*aspect_ratio_range)
            scale = random.uniform(*scale_range)

            target_area = num_patches * scale
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            w = int(round(math.sqrt(target_area * aspect_ratio)))

            h = min(h, grid_size)
            w = min(w, grid_size)

            top = random.randint(0, grid_size - h)
            left = random.randint(0, grid_size - w)

            for i in range(h):
                for j in range(w):
                    idx = (top + i) * grid_size + (left + j)
                    mask[idx] = 0

        visible = mask.sum().item()
        if visible < num_patches * min_keep:
            n_restore = int(num_patches * min_keep - visible)
            masked_indices = (mask == 0).nonzero(as_tuple=True)[0]
            restore_indices = masked_indices[torch.randperm(len(masked_indices))[:n_restore]]
            mask[restore_indices] = 1

        masks.append(mask)

    return torch.stack(masks)


def sample_random_mask(
    batch_size: int,
    num_patches: int,
    mask_ratio: float = 0.75,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Generate random patch masks (MAE style).

    Args:
        batch_size: Batch size.
        num_patches: Total number of patches.
        mask_ratio: Fraction of patches to mask.
        device: Torch device.

    Returns:
        Binary mask [B, N] where 1 = visible, 0 = masked.
    """
    num_mask = int(num_patches * mask_ratio)
    num_keep = num_patches - num_mask

    masks = []
    for _ in range(batch_size):
        noise = torch.rand(num_patches, device=device)
        ids_shuffle = torch.argsort(noise)
        ids_restore = torch.argsort(ids_shuffle)

        mask = torch.ones(num_patches, device=device)
        mask[:num_mask] = 0
        mask = mask[ids_restore]
        masks.append(mask)

    return torch.stack(masks)


def create_target_block_mask(
    batch_size: int,
    num_patches: int,
    grid_size: int,
    num_blocks: int = 4,
    aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
    scale_range: Tuple[float, float] = (0.15, 0.25),
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create context and target masks for JEPA.

    Target blocks are randomly sampled regions.
    Context is everything outside target blocks.

    Args:
        batch_size: Batch size.
        num_patches: Total number of patches.
        grid_size: Grid dimension.
        num_blocks: Number of target blocks.
        aspect_ratio_range: Aspect ratio range for blocks.
        scale_range: Scale range for blocks.
        device: Torch device.

    Returns:
        Tuple of (context_mask, target_mask) where:
        - context_mask: [B, N] with 1 = context visible
        - target_mask: [B, N] with 1 = target position
    """
    target_mask = 1 - sample_block_mask(
        batch_size=batch_size,
        num_patches=num_patches,
        grid_size=grid_size,
        num_blocks=num_blocks,
        min_keep=0.0,
        aspect_ratio_range=aspect_ratio_range,
        scale_range=scale_range,
        device=device,
    )

    context_mask = 1 - target_mask

    return context_mask, target_mask


class MaskGenerator:
    """
    Mask generator for JEPA training.

    Args:
        num_patches: Number of patches.
        grid_size: Grid dimension.
        mask_type: Type of masking ('block' or 'random').
        mask_ratio: Mask ratio for random masking.
        num_blocks: Number of blocks for block masking.
        aspect_ratio_range: Aspect ratio range for block masking.
        scale_range: Scale range for block masking.
    """

    def __init__(
        self,
        num_patches: int,
        grid_size: int,
        mask_type: str = "block",
        mask_ratio: float = 0.75,
        num_blocks: int = 4,
        aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
        scale_range: Tuple[float, float] = (0.15, 0.4),
    ):
        self.num_patches = num_patches
        self.grid_size = grid_size
        self.mask_type = mask_type
        self.mask_ratio = mask_ratio
        self.num_blocks = num_blocks
        self.aspect_ratio_range = aspect_ratio_range
        self.scale_range = scale_range

    def __call__(
        self,
        batch_size: int,
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        Generate masks for a batch.

        Args:
            batch_size: Batch size.
            device: Torch device.

        Returns:
            Binary mask [B, N] where 1 = visible, 0 = masked.
        """
        if self.mask_type == "block":
            return sample_block_mask(
                batch_size=batch_size,
                num_patches=self.num_patches,
                grid_size=self.grid_size,
                num_blocks=self.num_blocks,
                aspect_ratio_range=self.aspect_ratio_range,
                scale_range=self.scale_range,
                device=device,
            )
        elif self.mask_type == "random":
            return sample_random_mask(
                batch_size=batch_size,
                num_patches=self.num_patches,
                mask_ratio=self.mask_ratio,
                device=device,
            )
        else:
            raise ValueError(f"Unknown mask type: {self.mask_type}")
