"""Dataset utilities for JEPA training."""

from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from PIL import Image

from augment import JEPAAugmentation, SimpleAugmentation


class JEPADataset(Dataset):
    """
    Dataset for JEPA training with dual augmentation.

    Args:
        root: Path to ImageNet directory.
        transform: Augmentation pipeline (should return two views).
        return_path: Whether to return image path.
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        return_path: bool = False,
    ):
        self.dataset = ImageFolder(root)
        self.transform = transform or JEPAAugmentation()
        self.return_path = return_path

        print(f"[JEPADataset] Loaded {len(self.dataset)} images from {root}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple:
        path, _ = self.dataset.samples[idx]
        img = Image.open(path).convert("RGB")

        online_view, target_view = self.transform(img)

        if self.return_path:
            return online_view, target_view, path
        return online_view, target_view


class ImageNetDataset(Dataset):
    """
    Standard ImageNet dataset with single transform.

    Args:
        root: Path to ImageNet directory.
        transform: Image transform.
        is_training: Whether in training mode.
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        is_training: bool = True,
    ):
        self.dataset = ImageFolder(root)
        self.transform = transform or SimpleAugmentation(is_training=is_training)

        print(f"[ImageNetDataset] Loaded {len(self.dataset)} images from {root}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label


def create_jepa_dataloader(
    root: str,
    batch_size: int = 64,
    num_workers: int = 8,
    img_size: int = 224,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Create DataLoader for JEPA training.

    Args:
        root: Path to ImageNet train directory.
        batch_size: Batch size per GPU.
        num_workers: Number of data loading workers.
        img_size: Target image size.
        distributed: Whether using distributed training.
        rank: Process rank for distributed training.
        world_size: World size for distributed training.

    Returns:
        DataLoader instance.
    """
    transform = JEPAAugmentation(img_size=img_size)
    dataset = JEPADataset(root, transform=transform)

    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )

    return dataloader


def create_eval_dataloader(
    root: str,
    batch_size: int = 64,
    num_workers: int = 8,
    img_size: int = 224,
) -> DataLoader:
    """
    Create DataLoader for evaluation.

    Args:
        root: Path to ImageNet val directory.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        img_size: Target image size.

    Returns:
        DataLoader instance.
    """
    transform = SimpleAugmentation(img_size=img_size, is_training=False)
    dataset = ImageNetDataset(root, transform=transform, is_training=False)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return dataloader
