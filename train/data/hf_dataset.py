"""HuggingFace dataset wrappers for ImageNet, Places365, COCO, and multi-dataset loading."""

import os
import sys
import random
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler

try:
    from datasets import load_dataset, Dataset as HFDataset, concatenate_datasets
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


# Dataset configurations
DATASET_CONFIGS = {
    "imagenet": {
        "hf_id": "ILSVRC/imagenet-1k",
        "split": "train",
        "image_key": "image",
        "label_key": "label",
        "description": "ImageNet-1K (1.28M images, 1000 classes)",
    },
    "imagenet21k": {
        "hf_id": "gmongaras/Imagenet21K",
        "split": "train",
        "image_key": "image",
        "label_key": "label",
        "description": "ImageNet-21K (14M images, 21841 classes)",
    },
    "places365": {
        "hf_id": "Andron00e/Places365-custom",
        "split": "train",
        "image_key": "image",
        "label_key": "label",
        "description": "Places365 (1.8M images, 365 scene classes)",
    },
    "coco": {
        "hf_id": "detection-datasets/coco",
        "split": "train",
        "image_key": "image",
        "label_key": "image_id",
        "description": "COCO (330K images, 80 object classes)",
    },
}

# Add jepa directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'jepa'))
print(os.path.join(os.path.dirname(os.path.abspath(__file__))))
from augment import JEPAAugmentation, SimpleAugmentation, GMMTrainingAugmentation


def filter_by_resolution(example, target_resolution: int = 224) -> bool:
    """
    Filter out images that would require upsampling.

    Only keeps images where min(width, height) >= target_resolution.
    This ensures we only downsample (preserves real image content),
    never upsample (which introduces interpolation artifacts).

    Args:
        example: Dataset example with 'image' field.
        target_resolution: Minimum required resolution.

    Returns:
        True if image should be kept, False otherwise.
    """
    img = example['image']
    min_dim = min(img.size)
    return min_dim >= target_resolution


class HuggingFaceImageNet(Dataset):
    """
    ImageNet dataset loaded from HuggingFace.

    Args:
        split: Dataset split ('train' or 'validation').
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use (for debugging).
        skip_upsampling: If True, filter out images requiring upsampling.
        target_resolution: Target resolution for skip_upsampling filter.
        num_proc: Number of processes for parallel loading/filtering.
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        skip_upsampling: bool = False,
        target_resolution: int = 224,
        num_proc: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError(
                "HuggingFace datasets not installed. "
                "Install with: pip install datasets"
            )

        self.split = split
        self.transform = transform or SimpleAugmentation(is_training=(split == "train"))
        self.skip_upsampling = skip_upsampling
        self.target_resolution = target_resolution

        # Default to number of CPUs if not specified
        if num_proc is None:
            num_proc = os.cpu_count() or 8

        # Login if token provided
        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        # Load dataset
        print(f"[HuggingFaceImageNet] Loading {split} split with {num_proc} processes...")
        self.dataset = load_dataset(
            "ILSVRC/imagenet-1k",
            split=split,
            cache_dir=cache_dir,
            num_proc=num_proc,
        )

        original_size = len(self.dataset)

        # Filter out images requiring upsampling
        if skip_upsampling:
            print(f"[HuggingFaceImageNet] Filtering images < {target_resolution}px with {num_proc} processes...")
            self.dataset = self.dataset.filter(
                lambda x: filter_by_resolution(x, target_resolution),
                num_proc=num_proc,
            )
            filtered_size = len(self.dataset)
            removed = original_size - filtered_size
            print(f"[HuggingFaceImageNet] Removed {removed} images ({removed/original_size*100:.1f}%) requiring upsampling")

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


class HuggingFaceImageNet21K(Dataset):
    """
    ImageNet-21K dataset loaded from HuggingFace (gmongaras/Imagenet21K).

    14M images across 21,841 classes - significantly more diverse than ImageNet-1K.

    Args:
        split: Dataset split ('train').
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use.
        skip_upsampling: If True, filter out images requiring upsampling.
        target_resolution: Target resolution for skip_upsampling filter.
        num_proc: Number of processes for parallel loading/filtering.
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        skip_upsampling: bool = False,
        target_resolution: int = 224,
        num_proc: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError("HuggingFace datasets not installed.")

        self.split = split
        self.transform = transform or SimpleAugmentation(is_training=(split == "train"))

        # Default to number of CPUs if not specified
        if num_proc is None:
            import os
            num_proc = os.cpu_count() or 8

        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        print(f"[HuggingFaceImageNet21K] Loading {split} split with {num_proc} processes...")
        self.dataset = load_dataset(
            "gmongaras/Imagenet21K",
            split=split,
            cache_dir=cache_dir,
            num_proc=num_proc,  # Parallel loading for sharded datasets
        )

        # Auto-detect image key
        self.image_key = "image"
        features = self.dataset.features
        for key in ["image", "jpg", "img"]:
            if key in features:
                self.image_key = key
                break
        print(f"[HuggingFaceImageNet21K] Using image key: '{self.image_key}'")

        original_size = len(self.dataset)

        if skip_upsampling:
            print(f"[HuggingFaceImageNet21K] Filtering images < {target_resolution}px with {num_proc} processes...")
            image_key = self.image_key
            self.dataset = self.dataset.filter(
                lambda x: min(x[image_key].size) >= target_resolution,
                num_proc=num_proc,
            )
            removed = original_size - len(self.dataset)
            print(f"[HuggingFaceImageNet21K] Removed {removed} images ({removed/original_size*100:.1f}%)")

        if max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

        print(f"[HuggingFaceImageNet21K] Loaded {len(self.dataset)} images")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        example = self.dataset[idx]
        image = example[self.image_key]
        label = example.get("label", 0)

        if image.mode != "RGB":
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


class HuggingFacePlaces365(Dataset):
    """
    Places365 dataset loaded from HuggingFace.

    Args:
        split: Dataset split ('train' or 'test').
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use.
        skip_upsampling: If True, filter out images requiring upsampling.
        target_resolution: Target resolution for skip_upsampling filter.
        num_proc: Number of processes for parallel loading/filtering.
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        skip_upsampling: bool = False,
        target_resolution: int = 224,
        num_proc: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError("HuggingFace datasets not installed.")

        self.split = split
        self.transform = transform or SimpleAugmentation(is_training=(split == "train"))
        self.image_key = "jpg"

        # Default to number of CPUs if not specified
        if num_proc is None:
            num_proc = os.cpu_count() or 8

        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        print(f"[HuggingFacePlaces365] Loading {split} split with {num_proc} processes...")
        try:
            self.dataset = load_dataset(
                "Andron00e/Places365-custom",
                split=split,
                cache_dir=cache_dir,
                num_proc=num_proc,
            )
        except Exception as e:
            print(f"[HuggingFacePlaces365] Failed to load Andron00e/Places365-custom: {e}")
            print("[HuggingFacePlaces365] Trying alternative: benjaminbeilharz/places365...")
            self.dataset = load_dataset(
                "benjaminbeilharz/places365",
                split=split,
                cache_dir=cache_dir,
                num_proc=num_proc,
            )

        # Auto-detect image key from dataset features
        features = self.dataset.features
        for key in ["image", "jpg", "img", "photo"]:
            if key in features:
                self.image_key = key
                break
        print(f"[HuggingFacePlaces365] Using image key: '{self.image_key}'")

        original_size = len(self.dataset)

        if skip_upsampling:
            print(f"[HuggingFacePlaces365] Filtering images < {target_resolution}px with {num_proc} processes...")
            image_key = self.image_key  # Capture for lambda
            self.dataset = self.dataset.filter(
                lambda x: min(x[image_key].size) >= target_resolution,
                num_proc=num_proc,
            )
            removed = original_size - len(self.dataset)
            print(f"[HuggingFacePlaces365] Removed {removed} images ({removed/original_size*100:.1f}%)")

        if max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

        print(f"[HuggingFacePlaces365] Loaded {len(self.dataset)} images")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        example = self.dataset[idx]
        image = example[self.image_key]
        label = example.get("cls", example.get("label", 0))

        if image.mode != "RGB":
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


class HuggingFaceCOCO(Dataset):
    """
    COCO dataset loaded from HuggingFace.

    Args:
        split: Dataset split ('train' or 'validation').
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum number of samples to use.
        skip_upsampling: If True, filter out images requiring upsampling.
        target_resolution: Target resolution for skip_upsampling filter.
        num_proc: Number of processes for parallel loading/filtering.
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        skip_upsampling: bool = False,
        target_resolution: int = 224,
        num_proc: Optional[int] = None,
    ):
        if not HF_AVAILABLE:
            raise ImportError("HuggingFace datasets not installed.")

        self.split = split
        self.transform = transform or SimpleAugmentation(is_training=(split == "train"))

        # Default to number of CPUs if not specified
        if num_proc is None:
            num_proc = os.cpu_count() or 8

        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

        print(f"[HuggingFaceCOCO] Loading {split} split with {num_proc} processes...")
        self.dataset = load_dataset(
            "detection-datasets/coco",
            split=split,
            cache_dir=cache_dir,
            num_proc=num_proc,
        )

        # Auto-detect image key
        self.image_key = "image"
        features = self.dataset.features
        for key in ["image", "jpg", "img", "photo"]:
            if key in features:
                self.image_key = key
                break
        print(f"[HuggingFaceCOCO] Using image key: '{self.image_key}'")

        original_size = len(self.dataset)

        if skip_upsampling:
            print(f"[HuggingFaceCOCO] Filtering images < {target_resolution}px with {num_proc} processes...")
            image_key = self.image_key  # Capture for lambda
            self.dataset = self.dataset.filter(
                lambda x: min(x[image_key].size) >= target_resolution,
                num_proc=num_proc,
            )
            removed = original_size - len(self.dataset)
            print(f"[HuggingFaceCOCO] Removed {removed} images ({removed/original_size*100:.1f}%)")

        if max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

        print(f"[HuggingFaceCOCO] Loaded {len(self.dataset)} images")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        example = self.dataset[idx]
        image = example[self.image_key]
        label = example.get("image_id", 0)

        if image.mode != "RGB":
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


class MultiDatasetWrapper(Dataset):
    """
    Wrapper to combine multiple HuggingFace datasets with balanced sampling.

    Args:
        datasets: Dictionary mapping dataset names to dataset objects.
        weights: Optional dictionary of sampling weights per dataset.
                 If None, uses proportional weighting by dataset size.
        max_samples: Maximum total samples to use.
    """

    def __init__(
        self,
        datasets: Dict[str, Dataset],
        weights: Optional[Dict[str, float]] = None,
        max_samples: Optional[int] = None,
    ):
        self.datasets = datasets
        self.dataset_names = list(datasets.keys())

        # Build combined index: list of (dataset_name, local_idx)
        self.index = []
        for name, dataset in datasets.items():
            for i in range(len(dataset)):
                self.index.append((name, i))

        # Shuffle the combined index
        random.shuffle(self.index)

        # Limit total samples if requested
        if max_samples and max_samples < len(self.index):
            self.index = self.index[:max_samples]

        # Compute statistics
        self.dataset_counts = {name: 0 for name in self.dataset_names}
        for name, _ in self.index:
            self.dataset_counts[name] += 1

        print(f"[MultiDatasetWrapper] Combined {len(self.index)} samples from {len(datasets)} datasets:")
        for name, count in self.dataset_counts.items():
            pct = count / len(self.index) * 100
            print(f"  - {name}: {count:,} samples ({pct:.1f}%)")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        dataset_name, local_idx = self.index[idx]
        return self.datasets[dataset_name][local_idx]


def create_multi_dataset(
    dataset_names: List[str],
    transform: Optional[Callable] = None,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    max_samples_per_dataset: Optional[int] = None,
    max_total_samples: Optional[int] = None,
    skip_upsampling: bool = True,
    target_resolution: int = 224,
    num_proc: Optional[int] = None,
) -> MultiDatasetWrapper:
    """
    Create a combined multi-dataset for GMM training.

    Args:
        dataset_names: List of dataset names ('imagenet', 'imagenet21k', 'places365', 'coco').
        transform: Transform to apply to all datasets.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache datasets.
        max_samples_per_dataset: Maximum samples per individual dataset.
        max_total_samples: Maximum total samples across all datasets.
        skip_upsampling: Filter out images requiring upsampling.
        target_resolution: Target resolution for filtering.
        num_proc: Number of processes for parallel loading/filtering.

    Returns:
        MultiDatasetWrapper combining all requested datasets.
    """
    datasets = {}

    for name in dataset_names:
        print(f"\n{'='*60}")
        print(f"Loading dataset: {name}")
        print(f"{'='*60}")

        if name == "imagenet":
            datasets[name] = HuggingFaceImageNet(
                split="train",
                transform=transform,
                hf_token=hf_token,
                cache_dir=cache_dir,
                max_samples=max_samples_per_dataset,
                skip_upsampling=skip_upsampling,
                target_resolution=target_resolution,
                num_proc=num_proc,
            )
        elif name == "places365":
            datasets[name] = HuggingFacePlaces365(
                split="train",
                transform=transform,
                hf_token=hf_token,
                cache_dir=cache_dir,
                max_samples=max_samples_per_dataset,
                skip_upsampling=skip_upsampling,
                target_resolution=target_resolution,
                num_proc=num_proc,
            )
        elif name == "coco":
            datasets[name] = HuggingFaceCOCO(
                split="train",
                transform=transform,
                hf_token=hf_token,
                cache_dir=cache_dir,
                max_samples=max_samples_per_dataset,
                skip_upsampling=skip_upsampling,
                target_resolution=target_resolution,
                num_proc=num_proc,
            )
        elif name == "imagenet21k":
            datasets[name] = HuggingFaceImageNet21K(
                split="train",
                transform=transform,
                hf_token=hf_token,
                cache_dir=cache_dir,
                max_samples=max_samples_per_dataset,
                skip_upsampling=skip_upsampling,
                target_resolution=target_resolution,
                num_proc=num_proc,
            )
        else:
            print(f"Unknown dataset: {name}, skipping...")
            continue

    return MultiDatasetWrapper(datasets, max_samples=max_total_samples)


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


def create_hf_gmm_dataloader(
    split: str = "train",
    batch_size: int = 64,
    num_workers: int = 8,
    img_size: int = 224,
    scale_range: Tuple[float, float] = (0.5, 1.0),
    color_jitter: bool = True,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    skip_upsampling: bool = True,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Create DataLoader for GMM fitting with HuggingFace ImageNet.

    Uses GMMTrainingAugmentation for maximum patch diversity without artifacts.

    Args:
        split: Dataset split.
        batch_size: Batch size per GPU.
        num_workers: Number of data loading workers.
        img_size: Target image size.
        scale_range: Random crop scale range.
        color_jitter: Whether to enable color jitter.
        hf_token: HuggingFace authentication token.
        cache_dir: Directory to cache the dataset.
        max_samples: Maximum samples to use.
        skip_upsampling: Filter out images requiring upsampling.
        distributed: Whether using distributed training.
        rank: Process rank.
        world_size: World size.

    Returns:
        DataLoader instance.
    """
    transform = GMMTrainingAugmentation(
        img_size=img_size,
        scale_range=scale_range,
        color_jitter=color_jitter,
    )

    dataset = HuggingFaceImageNet(
        split=split,
        transform=transform,
        hf_token=hf_token,
        cache_dir=cache_dir,
        max_samples=max_samples,
        skip_upsampling=skip_upsampling,
        target_resolution=img_size,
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


# =============================================================================
# STREAMING DATASET CLASSES
# =============================================================================
# These classes use HuggingFace streaming mode for instant startup.
# Data is loaded on-demand, no waiting for full dataset download.
# Supports distributed training with proper sharding.
# =============================================================================

from torch.utils.data import IterableDataset, get_worker_info
import torch.distributed as dist
import time

# Network-related exceptions for retry logic
try:
    from requests.exceptions import ReadTimeout, ConnectionError as RequestsConnectionError
    NETWORK_EXCEPTIONS = (ReadTimeout, RequestsConnectionError, TimeoutError, ConnectionError)
except ImportError:
    NETWORK_EXCEPTIONS = (TimeoutError, ConnectionError)


def _get_rank_and_world_size():
    """Get distributed rank and world size, handling non-distributed case."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


class StreamingHFDataset(IterableDataset):
    """
    Base streaming dataset for HuggingFace datasets.

    Uses streaming=True for instant startup - no need to download entire dataset.
    Filtering happens on-the-fly during iteration.
    Supports distributed training with automatic sharding.

    Args:
        hf_id: HuggingFace dataset ID.
        split: Dataset split.
        transform: Image transform to apply.
        hf_token: HuggingFace authentication token.
        image_key: Key for image in dataset examples.
        label_key: Key for label in dataset examples.
        skip_upsampling: Filter out images requiring upsampling.
        target_resolution: Target resolution for filtering.
        shuffle_buffer: Size of shuffle buffer (0 = no shuffle).
        rank: Distributed rank (auto-detected if None).
        world_size: Distributed world size (auto-detected if None).
    """

    def __init__(
        self,
        hf_id: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        image_key: str = "image",
        label_key: str = "label",
        skip_upsampling: bool = False,
        target_resolution: int = 224,
        shuffle_buffer: int = 10000,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        self.hf_id = hf_id
        self.split = split
        self.transform = transform
        self.hf_token = hf_token
        self.image_key = image_key
        self.label_key = label_key
        self.skip_upsampling = skip_upsampling
        self.target_resolution = target_resolution
        self.shuffle_buffer = shuffle_buffer

        # Get distributed info
        if rank is None or world_size is None:
            self.rank, self.world_size = _get_rank_and_world_size()
        else:
            self.rank, self.world_size = rank, world_size

        # Lazy initialization - don't load dataset until iteration
        self._dataset = None

        if self.rank == 0:
            print(f"[StreamingHFDataset] Will stream from: {hf_id} (image_key='{image_key}')")

    def _init_dataset(self):
        """Initialize the dataset lazily on first iteration."""
        if self._dataset is not None:
            return

        # Don't call login() - pass token directly to load_dataset
        self._dataset = load_dataset(
            self.hf_id,
            split=self.split,
            streaming=True,
            token=self.hf_token,
        )

        # Apply shuffle if requested
        if self.shuffle_buffer > 0:
            # Use different seed per rank for better diversity
            seed = 42 + self.rank
            self._dataset = self._dataset.shuffle(seed=seed, buffer_size=self.shuffle_buffer)

    def __iter__(self):
        self._init_dataset()

        # Handle DataLoader workers
        worker_info = get_worker_info()
        if worker_info is not None:
            # Multiple workers - each worker handles subset
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        # Calculate total shards (distributed ranks × workers)
        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        # Use manual iteration to catch decoding errors
        dataset_iter = iter(self._dataset)
        idx = 0
        max_retries = 5

        while True:
            # Get next example with retry logic for network errors
            example = None
            stop_iteration = False
            for retry in range(max_retries):
                try:
                    example = next(dataset_iter)
                    break  # Success
                except StopIteration:
                    stop_iteration = True
                    break
                except NETWORK_EXCEPTIONS as e:
                    # Network error - retry with exponential backoff
                    if retry < max_retries - 1:
                        wait_time = 2 ** retry  # 1, 2, 4, 8, 16 seconds
                        time.sleep(wait_time)
                        continue
                    # Max retries exceeded - skip this item
                    break
                except (ValueError, OSError, IOError, Exception) as e:
                    # Skip corrupted images that fail during HuggingFace decoding
                    break

            if stop_iteration:
                break  # End of dataset

            if example is None:
                # Unrecoverable error - skip this item
                idx += 1
                continue

            # Shard across distributed ranks and workers
            if idx % total_shards != shard_id:
                idx += 1
                continue

            idx += 1

            try:
                # Get image
                image = example.get(self.image_key)
                if image is None:
                    for key in ["image", "jpg", "img", "photo"]:
                        if key in example:
                            image = example[key]
                            break

                if image is None:
                    continue

                # Filter by resolution if requested
                if self.skip_upsampling:
                    if hasattr(image, 'size'):
                        if min(image.size) < self.target_resolution:
                            continue

                # Convert to RGB
                if hasattr(image, 'mode') and image.mode != "RGB":
                    image = image.convert("RGB")

                # Apply transform
                if self.transform:
                    image = self.transform(image)

                # Get label
                label = example.get(self.label_key, 0)
                if isinstance(label, dict):
                    label = 0

                yield image, label

            except (ValueError, OSError, IOError, Exception) as e:
                # Skip corrupted images during processing
                continue


class StreamingMultiDataset(IterableDataset):
    """
    Streaming multi-dataset that interleaves multiple HuggingFace datasets.

    Provides instant startup by using streaming mode for all datasets.
    Datasets are interleaved with configurable probabilities.
    Supports distributed training with automatic sharding.

    Args:
        dataset_names: List of dataset names to include.
        transform: Transform to apply to all datasets.
        hf_token: HuggingFace authentication token.
        skip_upsampling: Filter out images requiring upsampling.
        target_resolution: Target resolution for filtering.
        shuffle_buffer: Shuffle buffer size per dataset.
        probabilities: Optional dict of sampling probabilities per dataset.
        rank: Distributed rank (auto-detected if None).
        world_size: Distributed world size (auto-detected if None).
    """

    def __init__(
        self,
        dataset_names: List[str],
        transform: Optional[Callable] = None,
        hf_token: Optional[str] = None,
        skip_upsampling: bool = True,
        target_resolution: int = 224,
        shuffle_buffer: int = 10000,
        probabilities: Optional[Dict[str, float]] = None,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        self.dataset_names = dataset_names
        self.transform = transform
        self.hf_token = hf_token
        self.skip_upsampling = skip_upsampling
        self.target_resolution = target_resolution
        self.shuffle_buffer = shuffle_buffer

        # Get distributed info
        if rank is None or world_size is None:
            self.rank, self.world_size = _get_rank_and_world_size()
        else:
            self.rank, self.world_size = rank, world_size

        # Default equal probabilities
        if probabilities is None:
            probabilities = {name: 1.0 / len(dataset_names) for name in dataset_names}
        self.probabilities = probabilities

        # Build dataset configs (don't initialize yet - lazy loading)
        self.dataset_configs = {}
        for name in dataset_names:
            if name not in DATASET_CONFIGS:
                if self.rank == 0:
                    print(f"  Warning: Unknown dataset '{name}', skipping...")
                continue

            config = DATASET_CONFIGS[name]
            self.dataset_configs[name] = {
                "hf_id": config["hf_id"],
                "image_key": config["image_key"],
                "label_key": config["label_key"],
            }

        if self.rank == 0:
            print(f"[StreamingMultiDataset] Will stream from {len(self.dataset_configs)} datasets:")
            for name in self.dataset_configs:
                print(f"  - {name}")

    def _create_iterator(self, name: str, config: dict):
        """Create a streaming iterator for a single dataset."""
        # Don't call login() - it conflicts with HF_TOKEN env var
        # Just pass the token directly to load_dataset
        dataset = load_dataset(
            config["hf_id"],
            split="train",
            streaming=True,
            token=self.hf_token,
        )

        if self.shuffle_buffer > 0:
            # Use different seed per rank
            seed = 42 + self.rank + hash(name) % 1000
            dataset = dataset.shuffle(seed=seed, buffer_size=self.shuffle_buffer)

        return iter(dataset)

    def __iter__(self):
        # Handle DataLoader workers
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        # Calculate shard info
        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        # Create iterators for all datasets
        iterators = {}
        for name, config in self.dataset_configs.items():
            iterators[name] = self._create_iterator(name, config)

        dataset_names = list(iterators.keys())
        probs = [self.probabilities.get(name, 1.0 / len(dataset_names)) for name in dataset_names]

        # Normalize probabilities
        total_prob = sum(probs)
        probs = [p / total_prob for p in probs]

        exhausted = set()
        global_idx = 0

        while len(exhausted) < len(dataset_names):
            # Sample a dataset
            available = [i for i, name in enumerate(dataset_names) if name not in exhausted]
            if not available:
                break

            # Weighted random choice
            available_probs = [probs[i] for i in available]
            total_prob = sum(available_probs)
            available_probs = [p / total_prob for p in available_probs]

            idx = random.choices(available, weights=available_probs, k=1)[0]
            name = dataset_names[idx]
            config = self.dataset_configs[name]

            # Fetch next example with retry logic for network errors
            example = None
            max_retries = 5
            for retry in range(max_retries):
                try:
                    example = next(iterators[name])
                    break  # Success
                except StopIteration:
                    exhausted.add(name)
                    break
                except NETWORK_EXCEPTIONS as e:
                    # Network error - retry with exponential backoff
                    if retry < max_retries - 1:
                        wait_time = 2 ** retry  # 1, 2, 4, 8, 16 seconds
                        time.sleep(wait_time)
                        continue
                    # Max retries exceeded - skip this item
                    break
                except (ValueError, OSError, IOError, Exception) as e:
                    # Skip corrupted images that fail during HuggingFace decoding
                    # Common errors:
                    # - ValueError: Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK
                    # - OSError: image file is truncated
                    # - IOError: cannot identify image file
                    break

            if example is None or name in exhausted:
                continue

            # Shard across distributed ranks and workers
            global_idx += 1
            if global_idx % total_shards != shard_id:
                continue

            try:
                # Get image
                image = example.get(config["image_key"])
                if image is None:
                    for key in ["image", "jpg", "img", "photo"]:
                        if key in example:
                            image = example[key]
                            break

                if image is None:
                    continue

                # Filter by resolution
                if self.skip_upsampling:
                    if hasattr(image, 'size'):
                        if min(image.size) < self.target_resolution:
                            continue

                # Convert to RGB
                if hasattr(image, 'mode') and image.mode != "RGB":
                    image = image.convert("RGB")

                # Apply transform
                if self.transform:
                    image = self.transform(image)

                # Get label
                label = example.get(config["label_key"], 0)
                if isinstance(label, dict):
                    label = 0

                yield image, label

            except (ValueError, OSError, IOError, Exception) as e:
                # Skip corrupted images during processing
                continue


def create_streaming_dataloader(
    dataset_names: List[str],
    transform: Optional[Callable] = None,
    hf_token: Optional[str] = None,
    skip_upsampling: bool = True,
    target_resolution: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle_buffer: int = 10000,
    prefetch_factor: int = 2,
) -> DataLoader:
    """
    Create a streaming DataLoader for GMM training.

    Uses streaming mode for instant startup - no waiting for dataset download.

    Args:
        dataset_names: List of dataset names to include.
        transform: Transform to apply.
        hf_token: HuggingFace token.
        skip_upsampling: Filter low-res images.
        target_resolution: Minimum resolution.
        batch_size: Batch size.
        num_workers: Number of workers (keep low for streaming).
        shuffle_buffer: Per-dataset shuffle buffer size.
        prefetch_factor: Prefetch factor for DataLoader.

    Returns:
        DataLoader with streaming dataset.
    """
    dataset = StreamingMultiDataset(
        dataset_names=dataset_names,
        transform=transform,
        hf_token=hf_token,
        skip_upsampling=skip_upsampling,
        target_resolution=target_resolution,
        shuffle_buffer=shuffle_buffer,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
