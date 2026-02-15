# Clustering-Anchored JEPA for Vision

Self-supervised vision representation learning combining JEPA (Joint-Embedding Predictive Architecture) with GMM clustering supervision.

## Overview

This implementation adapts the Clustering-Anchored JEPA approach from audio/speech to vision. The model learns representations by:

1. **JEPA Objective**: Predicting masked image regions in latent space
2. **Clustering Objective**: Matching soft cluster assignments from a pretrained GMM

## Installation

```bash
# Using uv (recommended)
uv sync

# With all extras (notebooks, distributed training, visualization)
uv sync --all-extras

# Using pip
pip install -e ".[all]"
```

## Quick Start

### 1. Fit GMM on DINO Features

```bash
python train/gmm/fit_gmm.py \
    --data_dir /path/to/imagenet/train \
    --output_dir ./checkpoints/gmm \
    --feature_extractor dinov2_vitb14 \
    --K 1024
```

### 2. Train JEPA

```bash
# Single GPU
python train/jepa/train.py \
    --data_dir /path/to/imagenet/train \
    --output_dir ./checkpoints/jepa \
    --gmm_path ./checkpoints/gmm/gmm.pt

# Multi-GPU
torchrun --nproc_per_node=4 train/jepa/train.py \
    --data_dir /path/to/imagenet/train \
    --output_dir ./checkpoints/jepa \
    --gmm_path ./checkpoints/gmm/gmm.pt
```

## Architecture

```
Image [B, 3, 224, 224]
    |
    v
+-------------------------------------------------------------+
|  Patch Embedding (16x16 patches -> 196 tokens)              |
|  + 2D Sinusoidal Position Encoding                          |
+-------------------------------------------------------------+
    |
    v
+-------------------------------------------------------------+
|  Vision Transformer (12 layers)                             |
|  +-- Multi-Head Self-Attention                              |
|  +-- MLP (GELU activation)                                  |
+-------------------------------------------------------------+
    |
    +------------------------------+
    v                              v
+------------------+    +--------------------------+
| Layer Aggregation|    | Cluster Head             |
| (Cross-Attention)|    | (MLP -> K classes)       |
+------------------+    +--------------------------+
    |                              |
    v                              v
+------------------+    +--------------------------+
| Predictor        |    | Cluster Loss             |
| (Masked -> Target)|   | (KL div to GMM labels)   |
+------------------+    +--------------------------+
    |
    v
+------------------+
| JEPA Loss        |
| (MSE on masked)  |
+------------------+
```

## Training Pipeline

```
Phase 1: GMM Fitting
+-- Load pretrained DINO/DINOv2
+-- Extract patch features from ImageNet
+-- Fit GMM with gradient descent
+-- Save gmm.pt

Phase 2: JEPA Training
+-- Load frozen GMM
+-- For each batch:
|   +-- Apply dual augmentation (online + target views)
|   +-- Generate block mask
|   +-- Online encoder: encode + predict masked regions
|   +-- Target encoder: encode (EMA, no gradients)
|   +-- GMM: compute soft cluster labels
|   +-- Compute losses:
|   |   +-- JEPA: MSE(predicted, target) on masked positions
|   |   +-- Cluster: KL(predicted_clusters, GMM_labels)
|   +-- Backward + optimizer step
|   +-- EMA update target encoder
+-- Save checkpoints
```

## Model Configurations

| Model | Params | Embed Dim | Layers | Heads |
|-------|--------|-----------|--------|-------|
| ViT-S/16 | 22M | 384 | 12 | 6 |
| ViT-B/16 | 86M | 768 | 12 | 12 |
| ViT-L/16 | 300M | 1024 | 24 | 16 |

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--K` | 1024 | Number of GMM clusters |
| `--mask_type` | block | Masking strategy (block/random) |
| `--mask_ratio` | 0.75 | Fraction of patches to mask |
| `--ema_decay` | 0.996 | EMA decay for target encoder |
| `--cluster_weight_start` | 1.0 | Initial cluster loss weight |
| `--cluster_weight_end` | 0.01 | Final cluster loss weight |

## Project Structure

```
clustering-anchored-jepa-vision/
+-- pyproject.toml
+-- README.md
+-- training_instructions.txt
+-- train/
|   +-- gmm/
|   |   +-- gmm.py              # GMM implementation
|   |   +-- feature_extractor.py # DINO wrapper
|   |   +-- dataset.py
|   |   +-- fit_gmm.py          # GMM training script
|   +-- jepa/
|       +-- model.py            # ViT encoder
|       +-- masking.py          # Block masking
|       +-- augment.py          # Augmentations
|       +-- dataset.py
|       +-- utils.py            # EMA, checkpointing
|       +-- train.py            # Main training
+-- evaluation/                 # Coming soon
```

## Testing

Test notebooks are available in `../development/`:

1. `01_data_loading.ipynb` - Data pipeline
2. `02_feature_extraction.ipynb` - DINO features
3. `03_gmm_testing.ipynb` - GMM fitting
4. `04_encoder_forward_pass.ipynb` - Encoder architecture
5. `05_masking_utilities.ipynb` - Masking strategies
6. `06_full_training_step.ipynb` - End-to-end training step

## References

- [I-JEPA](https://arxiv.org/abs/2301.08243) - Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
- [data2vec](https://arxiv.org/abs/2202.03555) - A General Framework for Self-supervised Learning
- [DINOv2](https://arxiv.org/abs/2304.07193) - Learning Robust Visual Features without Supervision

## License

MIT License
