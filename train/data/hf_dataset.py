"""HuggingFace dataset wrappers for ImageNet."""

import os
import sys
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

try:
    from datasets import load_dataset, Dataset as HFDataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

# Add jepa directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'jepa'))
from augment import JEPAAugmentation, SimpleAugmentation


class HuggingFaceImageNet(Dataset):
    """
    ImageNet dataset loaded from HuggingFace.

    Args:
        split: Dataset split ('train' or 'validation').
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use (for debugging).
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError(
                "HuggingFace datasets not installed. "
                "Install with: pip install datasets"
            )

        self.split = split
        self.transform = transform or SimpleAugmentation(is_training=(split == "train"))

        # Login if token provided
        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        # Load dataset
        print(f"[HuggingFaceImageNet] Loading {split} split...")
        self.dataset = load_dataset(
            "ILSVRC/imagenet-1k",
            split=split,
            cache_dir=cache_dir,
        )

        # Limit samples if requested
        if max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

        print(f"[HuggingFaceImageNet] Loaded {len(self.dataset)} images")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        example = self.dataset[idx]
        image = example["image"]
        label = example["label"]

        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Apply transform
        if self.transform:
            image = self.transform(image)

        return image, label


class HuggingFaceJEPADataset(Dataset):
    """
    JEPA dataset with dual augmentation from HuggingFace ImageNet.

    Returns two views of each image (online and target).

    Args:
        split: Dataset split ('train' or 'validation').
        transform: JEPA augmentation pipeline.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use.
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError(
                "HuggingFace datasets not installed. "
                "Install with: pip install datasets"
            )

        self.split = split
        self.transform = transform or JEPAAugmentation()

        # Login if token provided
        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        # Load dataset
        print(f"[HuggingFaceJEPADataset] Loading {split} split...")
        self.dataset = load_dataset(
            "ILSVRC/imagenet-1k",
            split=split,
            cache_dir=cache_dir,
        )

        # Limit samples if requested
        if max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

        print(f"[HuggingFaceJEPADataset] Loaded {len(self.dataset)} images")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        example = self.dataset[idx]
        image = example["image"]

        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Apply dual augmentation
        online_view, target_view = self.transform(image)

        return online_view, target_view


def create_hf_dataloader(
    split: str = "train",
    batch_size: int = 64,
    num_workers: int = 8,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Create DataLoader for HuggingFace ImageNet.

    Args:
        split: Dataset split.
        batch_size: Batch size per GPU.
        num_workers: Number of data loading workers.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum samples to use.
        distributed: Whether using distributed training.
        rank: Process rank.
        world_size: World size.

    Returns:
        DataLoader instance.
    """
    dataset = HuggingFaceImageNet(
        split=split,
        hf_token=hf_token,
        cache_dir=cache_dir,
        max_samples=max_samples,
    )

    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=(split == "train"),
        )
        shuffle = False
    else:
        sampler = None
        shuffle = (split == "train")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )


def create_hf_jepa_dataloader(
    split: str = "train",
    batch_size: int = 64,
    num_workers: int = 8,
    img_size: int = 224,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Create DataLoader for JEPA training with HuggingFace ImageNet.

    Args:
        split: Dataset split.
        batch_size: Batch size per GPU.
        num_workers: Number of data loading workers.
        img_size: Target image size.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum samples to use.
        distributed: Whether using distributed training.
        rank: Process rank.
        world_size: World size.

    Returns:
        DataLoader instance.
    """
    transform = JEPAAugmentation(img_size=img_size)

    dataset = HuggingFaceJEPADataset(
        split=split,
        transform=transform,
        hf_token=hf_token,
        cache_dir=cache_dir,
        max_samples=max_samples,
    )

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

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )


def get_imagenet_from_cache(
    cache_dir: str = "/home/cconstantinou/.cache/huggingface/datasets/ILSVRC___imagenet-1k",
    split: str = "train",
) -> "HFDataset":
    """
    Load ImageNet directly from cached arrow files.

    Args:
        cache_dir: Path to cached dataset.
        split: Dataset split.

    Returns:
        HuggingFace Dataset object.
    """
    from datasets import load_from_disk

    # Find the versioned directory
    version_dirs = [d for d in os.listdir(cache_dir) if os.path.isdir(os.path.join(cache_dir, d))]
    if not version_dirs:
        raise FileNotFoundError(f"No dataset found in {cache_dir}")

    dataset_path = os.path.join(cache_dir, version_dirs[0])

    # Check for split-specific directory
    split_path = os.path.join(dataset_path, split)
    if os.path.exists(split_path):
        return load_from_disk(split_path)

    # Otherwise load full dataset and select split
    dataset = load_from_disk(dataset_path)
    if split in dataset:
        return dataset[split]

    return dataset
