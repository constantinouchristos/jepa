"""Dataset utilities for GMM fitting."""

import os
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image


class ImageNetDataset(Dataset):
    """
    ImageNet dataset for feature extraction.

    Args:
        root: Path to ImageNet directory (train or val).
        transform: Image transforms.
        max_samples: Maximum number of samples to use.
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ):
        self.root = root
        self.transform = transform or self._default_transform()

        self.dataset = ImageFolder(root, transform=self.transform)

        if max_samples and max_samples < len(self.dataset):
            indices = torch.randperm(len(self.dataset))[:max_samples].tolist()
            self.indices = indices
        else:
            self.indices = list(range(len(self.dataset)))

        print(f"[ImageNetDataset] Loaded {len(self.indices)} images from {root}")

    def _default_transform(self) -> transforms.Compose:
        """Default transform for feature extraction."""
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        return self.dataset[real_idx]


class ImageFolderDataset(Dataset):
    """
    Generic image folder dataset.

    Args:
        root: Path to image directory.
        transform: Image transforms.
        extensions: Valid image file extensions.
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        extensions: Optional[set] = None,
    ):
        self.root = root
        self.transform = transform or self._default_transform()
        self.extensions = extensions or self.VALID_EXTENSIONS

        self.image_paths = self._collect_images()
        print(f"[ImageFolderDataset] Found {len(self.image_paths)} images in {root}")

    def _default_transform(self) -> transforms.Compose:
        """Default transform."""
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _collect_images(self) -> list:
        """Recursively collect image paths."""
        paths = []
        for dirpath, _, filenames in os.walk(self.root):
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in self.extensions:
                    paths.append(os.path.join(dirpath, fname))
        return sorted(paths)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 8,
    shuffle: bool = True,
) -> torch.utils.data.DataLoader:
    """
    Create DataLoader for feature extraction.

    Args:
        dataset: Dataset instance.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        shuffle: Whether to shuffle data.

    Returns:
        DataLoader instance.
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
