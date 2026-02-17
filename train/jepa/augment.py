"""Image augmentation for JEPA training."""

from typing import Tuple

import torch
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class JEPAAugmentation:
    """
    Augmentation pipeline for JEPA training.

    Creates two views: one for online encoder (stronger augmentation)
    and one for target encoder (weaker augmentation).

    Args:
        img_size: Target image size.
        scale_range_online: Random crop scale range for online view.
        scale_range_target: Random crop scale range for target view.
        color_jitter_prob: Probability of color jitter.
        grayscale_prob: Probability of grayscale conversion.
        blur_prob: Probability of Gaussian blur.
    """

    def __init__(
        self,
        img_size: int = 224,
        scale_range_online: Tuple[float, float] = (0.4, 1.0),
        scale_range_target: Tuple[float, float] = (0.8, 1.0),
        color_jitter_prob: float = 0.8,
        grayscale_prob: float = 0.2,
        blur_prob: float = 0.5,
    ):
        self.online_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                img_size,
                scale=scale_range_online,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=color_jitter_prob),
            transforms.RandomGrayscale(p=grayscale_prob),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))
            ], p=blur_prob),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.target_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                img_size,
                scale=scale_range_target,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __call__(self, img) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply augmentations to image.

        Args:
            img: PIL Image.

        Returns:
            Tuple of (online_view, target_view).
        """
        return self.online_transform(img), self.target_transform(img)


class SimpleAugmentation:
    """
    Simple augmentation for single-view training.

    Args:
        img_size: Target image size.
        scale_range: Random crop scale range.
        is_training: Whether in training mode.
    """

    def __init__(
        self,
        img_size: int = 224,
        scale_range: Tuple[float, float] = (0.8, 1.0),
        is_training: bool = True,
    ):
        if is_training:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(
                    img_size,
                    scale=scale_range,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(
                    int(img_size * 256 / 224),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __call__(self, img) -> torch.Tensor:
        """Apply transform to image."""
        return self.transform(img)


class GMMTrainingAugmentation:
    """
    Augmentation for GMM fitting - maximizes patch diversity without artifacts.

    Key principle: All augmentations must preserve real image pixels.
    NO rotation, perspective transforms, or cutout - these introduce fill pixels
    that would create artificial cluster patterns.

    Args:
        img_size: Target image size.
        scale_range: Random crop scale range (wider = more diversity).
        ratio_range: Aspect ratio range for random crop.
        color_jitter: Whether to apply color jitter.
        color_jitter_strength: Strength of color jitter (brightness, contrast, saturation).
        hue_jitter: Hue jitter amount.
    """

    def __init__(
        self,
        img_size: int = 224,
        scale_range: Tuple[float, float] = (0.5, 1.0),
        ratio_range: Tuple[float, float] = (0.75, 1.33),
        color_jitter: bool = True,
        color_jitter_strength: float = 0.2,
        hue_jitter: float = 0.05,
    ):
        transforms_list = [
            transforms.RandomResizedCrop(
                img_size,
                scale=scale_range,
                ratio=ratio_range,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
        ]

        if color_jitter:
            transforms_list.append(
                transforms.ColorJitter(
                    brightness=color_jitter_strength,
                    contrast=color_jitter_strength,
                    saturation=color_jitter_strength * 0.5,
                    hue=hue_jitter,
                )
            )

        transforms_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.transform = transforms.Compose(transforms_list)

    def __call__(self, img) -> torch.Tensor:
        """Apply transform to image."""
        return self.transform(img)


def get_eval_transform(img_size: int = 224) -> transforms.Compose:
    """Get evaluation transform."""
    return transforms.Compose([
        transforms.Resize(
            int(img_size * 256 / 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
