"""Feature extraction using pretrained vision models or raw patches."""

from typing import Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms


class RawPatchExtractor(nn.Module):
    """
    Extract and normalize raw patches from images.

    No pretrained model - just extracts 16x16 patches and normalizes them.

    Args:
        patch_size: Size of patches to extract.
        img_size: Expected input image size.
        normalize: Normalization mode:
            - 'per_patch': Zero mean, unit variance per patch
            - 'global': Use ImageNet statistics
            - 'none': No normalization (just flatten)
        device: Torch device.
    """

    def __init__(
        self,
        patch_size: int = 16,
        img_size: int = 224,
        normalize: Literal["per_patch", "global", "none"] = "per_patch",
        device: str = "cuda",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.normalize_mode = normalize
        self.device = device

        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.feature_dim = patch_size * patch_size * 3  # 768 for 16x16 RGB

        # ImageNet statistics for global normalization
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # Transform: resize and convert to tensor (no normalization here)
        self.transform = transforms.Compose([
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),  # Converts to [0, 1]
        ])

        print(f"[RawPatchExtractor] patch_size={patch_size}, normalize={normalize}, dim={self.feature_dim}")

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        return_patch_tokens: bool = True,
    ) -> torch.Tensor:
        """
        Extract normalized patch features from images.

        Args:
            images: Input images [B, 3, H, W], values in [0, 1].
            return_patch_tokens: If True, return all patches [B, N, D].
                                If False, return mean-pooled [B, D].

        Returns:
            Patch features tensor.
        """
        images = images.to(self.device)
        b, c, h, w = images.shape

        # Extract patches using unfold
        # [B, 3, H, W] -> [B, 3, grid_h, patch_size, grid_w, patch_size]
        patches = images.unfold(2, self.patch_size, self.patch_size)
        patches = patches.unfold(3, self.patch_size, self.patch_size)

        # Reshape to [B, num_patches, 3, patch_size, patch_size]
        patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
        patches = patches.view(b, self.num_patches, c, self.patch_size, self.patch_size)

        # Flatten patches: [B, num_patches, 3*patch_size*patch_size]
        patches = patches.view(b, self.num_patches, -1)

        # Normalize
        if self.normalize_mode == "per_patch":
            # Zero mean, unit variance per patch
            mean = patches.mean(dim=-1, keepdim=True)
            std = patches.std(dim=-1, keepdim=True).clamp(min=1e-6)
            patches = (patches - mean) / std

        elif self.normalize_mode == "global":
            # Apply ImageNet normalization before flattening
            # Need to reshape, normalize, then reflatten
            patches_img = patches.view(b, self.num_patches, c, self.patch_size, self.patch_size)
            # Normalize per channel
            mean = self.mean.view(1, 1, 3, 1, 1)
            std = self.std.view(1, 1, 3, 1, 1)
            patches_img = (patches_img - mean) / std
            patches = patches_img.view(b, self.num_patches, -1)

        # elif normalize_mode == "none": patches unchanged

        if return_patch_tokens:
            return patches  # [B, N, D]
        else:
            return patches.mean(dim=1)  # [B, D]

    def get_num_patches(self, image_size: int = 224) -> int:
        """Get number of patches for given image size."""
        return (image_size // self.patch_size) ** 2


class FeatureExtractor(nn.Module):
    """
    Extract features from images using pretrained models.

    Supports DINO, DINOv2, and MAE pretrained backbones.

    Args:
        model_name: Name of the pretrained model.
        device: Torch device.
    """

    SUPPORTED_MODELS = {
        "dinov2_vits14": ("facebookresearch/dinov2", "dinov2_vits14"),
        "dinov2_vitb14": ("facebookresearch/dinov2", "dinov2_vitb14"),
        "dinov2_vitl14": ("facebookresearch/dinov2", "dinov2_vitl14"),
        "dino_vits16": ("facebookresearch/dino:main", "dino_vits16"),
        "dino_vitb16": ("facebookresearch/dino:main", "dino_vitb16"),
    }

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        device: str = "cuda",
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device

        self.model = self._load_model()
        self.model.eval()
        self.model.to(device)

        for param in self.model.parameters():
            param.requires_grad = False

        self.transform = self._get_transform()
        self.feature_dim = self._get_feature_dim()

        print(f"[FeatureExtractor] Loaded {model_name}, dim={self.feature_dim}")

    def _load_model(self) -> nn.Module:
        """Load pretrained model from torch hub."""
        if self.model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model: {self.model_name}. "
                f"Supported: {list(self.SUPPORTED_MODELS.keys())}"
            )

        repo, model_id = self.SUPPORTED_MODELS[self.model_name]
        model = torch.hub.load(repo, model_id, pretrained=True)
        return model

    def _get_transform(self) -> transforms.Compose:
        """Get preprocessing transform for the model."""
        if "dinov2" in self.model_name:
            return transforms.Compose([
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            return transforms.Compose([
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

    def _get_feature_dim(self) -> int:
        """Get output feature dimension."""
        dim_map = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
            "dino_vits16": 384,
            "dino_vitb16": 768,
        }
        return dim_map.get(self.model_name, 768)

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        return_patch_tokens: bool = True,
    ) -> torch.Tensor:
        """
        Extract features from images.

        Args:
            images: Input images [B, 3, H, W], normalized.
            return_patch_tokens: If True, return patch tokens [B, N, D].
                                If False, return CLS token [B, D].

        Returns:
            Features tensor.
        """
        images = images.to(self.device)

        if "dinov2" in self.model_name:
            if return_patch_tokens:
                features = self.model.forward_features(images)
                patch_tokens = features["x_norm_patchtokens"]
                return patch_tokens
            else:
                return self.model(images)
        else:
            features = self.model.get_intermediate_layers(images, n=1)[0]
            if return_patch_tokens:
                return features[:, 1:]
            else:
                return features[:, 0]

    def get_num_patches(self, image_size: int = 224) -> int:
        """Get number of patches for given image size."""
        if "dinov2" in self.model_name:
            patch_size = 14
        else:
            patch_size = 16
        return (image_size // patch_size) ** 2


@torch.no_grad()
def extract_features(
    extractor: FeatureExtractor,
    dataloader: torch.utils.data.DataLoader,
    max_samples: Optional[int] = None,
    return_patch_tokens: bool = True,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Extract features from a dataloader.

    Args:
        extractor: Feature extractor model.
        dataloader: DataLoader yielding (images, labels) or images.
        max_samples: Maximum number of images to process.
        return_patch_tokens: If True, flatten and return all patch tokens.
        device: Torch device.

    Returns:
        Features tensor [N, D] where N is total tokens/samples.
    """
    all_features = []
    total_samples = 0

    for batch in dataloader:
        if isinstance(batch, (tuple, list)):
            images = batch[0]
        else:
            images = batch

        images = images.to(device)
        features = extractor(images, return_patch_tokens=return_patch_tokens)

        if return_patch_tokens:
            b, n, d = features.shape
            features = features.reshape(-1, d)

        all_features.append(features.cpu())
        total_samples += images.shape[0]

        if max_samples and total_samples >= max_samples:
            break

    features = torch.cat(all_features, dim=0)

    if max_samples and features.shape[0] > max_samples * extractor.get_num_patches():
        features = features[:max_samples * extractor.get_num_patches()]

    print(f"[extract_features] Extracted {features.shape[0]} tokens, dim={features.shape[1]}")
    return features
