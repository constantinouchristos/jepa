"""Vision encoder architectures for JEPA training."""

import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_1d_sincos_pos_embed(embed_dim: int, positions: torch.Tensor) -> torch.Tensor:
    """
    Generate 1D sinusoidal positional embeddings.

    Args:
        embed_dim: Embedding dimension (must be even).
        positions: Position indices [N].

    Returns:
        Position embeddings [N, embed_dim].
    """
    assert embed_dim % 2 == 0, "embed_dim must be even for sin/cos pairs"

    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=positions.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0 ** omega)  # [embed_dim // 2]

    positions = positions.reshape(-1)  # [N]
    out = positions.unsqueeze(1) * omega.unsqueeze(0)  # [N, embed_dim // 2]

    emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # [N, embed_dim]
    return emb


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """
    Generate 2D sinusoidal positional embeddings.

    Each spatial dimension (h, w) gets embed_dim // 2 dimensions.
    Standard approach used in ViT, MAE, etc.

    Args:
        embed_dim: Embedding dimension (must be divisible by 4).
        grid_size: Grid size (height = width).

    Returns:
        Position embeddings [grid_size^2, embed_dim].
    """
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D sincos"

    half_dim = embed_dim // 2

    # Create 1D position embeddings for each axis
    grid = torch.arange(grid_size, dtype=torch.float32)
    emb_h = get_1d_sincos_pos_embed(half_dim, grid)  # [grid_size, half_dim]
    emb_w = get_1d_sincos_pos_embed(half_dim, grid)  # [grid_size, half_dim]

    # Create 2D grid: for position (i, j), concatenate emb_h[i] and emb_w[j]
    emb_h = emb_h.unsqueeze(1).expand(-1, grid_size, -1)  # [H, W, half_dim]
    emb_w = emb_w.unsqueeze(0).expand(grid_size, -1, -1)  # [H, W, half_dim]

    pos_embed = torch.cat([emb_h, emb_w], dim=2)  # [H, W, embed_dim]
    pos_embed = pos_embed.reshape(grid_size * grid_size, embed_dim)

    return pos_embed


class PatchEmbed(nn.Module):
    """
    Image to patch embedding.

    Args:
        img_size: Input image size.
        patch_size: Patch size.
        in_channels: Number of input channels.
        embed_dim: Embedding dimension.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images [B, C, H, W].

        Returns:
            Patch embeddings [B, N, D].
        """
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Attention(nn.Module):
    """
    Multi-head self-attention.

    Args:
        dim: Input dimension.
        num_heads: Number of attention heads.
        qkv_bias: Whether to include bias in qkv projection.
        attn_drop: Attention dropout rate.
        proj_drop: Projection dropout rate.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    """
    MLP block.

    Args:
        in_features: Input features.
        hidden_features: Hidden layer features.
        out_features: Output features.
        drop: Dropout rate.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ):
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    """
    Transformer block.

    Args:
        dim: Input dimension.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension ratio.
        qkv_bias: Whether to include bias in qkv projection.
        drop: Dropout rate.
        attn_drop: Attention dropout rate.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class AttentionLayerAggregation(nn.Module):
    """
    Cross-attention layer aggregation.

    Aggregates features from multiple transformer layers using
    learned attention weights.

    Args:
        embed_dim: Embedding dimension.
        num_layers: Number of layers to aggregate.
        num_heads: Number of attention heads.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.scale = self.head_dim ** -0.5
        self.dropout = dropout

    def forward(self, layers: List[torch.Tensor]) -> torch.Tensor:
        """
        Aggregate layer outputs.

        Args:
            layers: List of layer outputs, each [B, N, D].

        Returns:
            Aggregated output [B, N, D].
        """
        b, n, d = layers[0].shape

        stacked = torch.stack(layers, dim=1)
        pooled = stacked.mean(dim=2)

        q = self.q_proj(pooled[:, -1:, :])
        k = self.k_proj(pooled)
        v = self.v_proj(pooled)

        q = q.view(b, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, self.num_layers, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, self.num_layers, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        layer_weights = attn.mean(dim=1).squeeze(1)
        z_agg = (stacked * layer_weights[:, :, None, None]).sum(dim=1)

        return z_agg


class ClusterHead(nn.Module):
    """
    MLP cluster prediction head.

    Args:
        dim: Input dimension.
        k: Number of clusters.
        hidden_mult: Hidden layer multiplier.
        n_layers: Number of residual blocks.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        dim: int,
        k: int,
        hidden_mult: int = 2,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden = dim * hidden_mult

        self.in_proj = nn.Linear(dim, hidden)
        self.in_norm = nn.LayerNorm(hidden)

        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.Dropout(dropout),
            )
            for _ in range(n_layers)
        ])

        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, k)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with truncated normal."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            z: Input features [B, N, D].

        Returns:
            Cluster logits [B, N, K].
        """
        x = F.gelu(self.in_norm(self.in_proj(z)))

        for block in self.blocks:
            x = x + block(x)

        return self.out_proj(self.out_norm(x))


class VisionEncoder(nn.Module):
    """
    Vision Transformer encoder for JEPA.

    Online encoder with predictor and cluster head.

    Args:
        img_size: Input image size.
        patch_size: Patch size.
        in_channels: Number of input channels.
        embed_dim: Embedding dimension.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension ratio.
        k: Number of clusters for cluster head.
        drop_rate: Dropout rate.
        attn_drop_rate: Attention dropout rate.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        k: int = 1024,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_size = patch_size
        self.depth = depth

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.layer_attention = AttentionLayerAggregation(
            embed_dim=embed_dim,
            num_layers=depth + 1,
            num_heads=4,
        )

        self.cluster_head = ClusterHead(embed_dim, k)
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        self.predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            Block(embed_dim, num_heads, mlp_ratio),
            nn.Linear(embed_dim, embed_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(
        self,
        x: torch.Tensor,
        return_layers: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Encode images to latent representation.

        Args:
            x: Input images [B, C, H, W].
            return_layers: Whether to return intermediate layer outputs.

        Returns:
            If return_layers=False: Output features [B, N, D].
            If return_layers=True: (output, list of layer outputs).
        """
        x = self.patch_embed(x)
        x = x + self.pos_embed

        if not return_layers:
            for block in self.blocks:
                x = block(x)
            return self.norm(x)

        layers = [x]
        for block in self.blocks:
            x = block(x)
            layers.append(x)

        return self.norm(x), layers

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with masking.

        Args:
            x: Input images [B, C, H, W].
            mask: Binary mask [B, N] where 1 = visible, 0 = masked.

        Returns:
            Tuple of (aggregated features, predicted features, cluster logits).
        """
        z_final, layers = self.encode(x, return_layers=True)
        z_agg = self.layer_attention(layers)

        b, n, d = z_agg.shape
        mask_3d = mask.unsqueeze(-1)
        z_masked = z_agg * mask_3d + self.mask_token.expand(b, n, -1) * (1 - mask_3d)
        z_pred = self.predictor(z_masked)

        return z_agg, z_pred, self.cluster_head(z_agg)


class TargetEncoder(nn.Module):
    """
    Target encoder (EMA copy, no gradients).

    Args:
        img_size: Input image size.
        patch_size: Patch size.
        in_channels: Number of input channels.
        embed_dim: Embedding dimension.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension ratio.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self.layer_attention = AttentionLayerAggregation(
            embed_dim=embed_dim,
            num_layers=depth + 1,
            num_heads=4,
        )

        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        return_layers: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass (no gradients).

        Args:
            x: Input images [B, C, H, W].
            return_layers: Whether to return intermediate layer outputs.

        Returns:
            Aggregated features [B, N, D], optionally with layer outputs.
        """
        x = self.patch_embed(x)
        x = x + self.pos_embed

        layers = [x]
        for block in self.blocks:
            x = block(x)
            layers.append(x)

        x = self.norm(x)
        z_agg = self.layer_attention(layers)

        if return_layers:
            return z_agg, layers
        return z_agg


def vit_small_patch16(**kwargs) -> VisionEncoder:
    """ViT-Small/16 configuration."""
    return VisionEncoder(
        patch_size=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        **kwargs,
    )


def vit_base_patch16(**kwargs) -> VisionEncoder:
    """ViT-Base/16 configuration."""
    return VisionEncoder(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        **kwargs,
    )


def vit_large_patch16(**kwargs) -> VisionEncoder:
    """ViT-Large/16 configuration."""
    return VisionEncoder(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        **kwargs,
    )


MODEL_REGISTRY = {
    "vit_small_patch16": vit_small_patch16,
    "vit_base_patch16": vit_base_patch16,
    "vit_large_patch16": vit_large_patch16,
}


def create_model(
    model_name: str,
    **kwargs,
) -> VisionEncoder:
    """Create model by name."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](**kwargs)


def create_target_encoder(model: VisionEncoder) -> TargetEncoder:
    """Create target encoder matching online encoder architecture."""
    return TargetEncoder(
        img_size=model.patch_embed.img_size,
        patch_size=model.patch_size,
        embed_dim=model.embed_dim,
        depth=model.depth,
        num_heads=model.blocks[0].attn.num_heads,
    )
