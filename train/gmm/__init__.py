"""GMM module for clustering-anchored JEPA."""

from .gmm import GradientGMM, FrozenGMM
from .feature_extractor import FeatureExtractor, RawPatchExtractor, extract_features

__all__ = [
    "GradientGMM",
    "FrozenGMM",
    "FeatureExtractor",
    "RawPatchExtractor",
    "extract_features",
]
