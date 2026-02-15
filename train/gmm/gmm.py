"""Gradient-based Gaussian Mixture Model for clustering supervision."""

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientGMM(nn.Module):
    """
    Trainable GMM with diagonal covariance.

    Uses gradient-based optimization instead of EM algorithm.

    Args:
        k: Number of mixture components.
        dim: Feature dimension.
        device: Torch device.
        min_var: Minimum variance for numerical stability.
    """

    def __init__(
        self,
        k: int,
        dim: int,
        device: str = "cuda",
        min_var: float = 1e-4,
    ):
        super().__init__()
        self.k = k
        self.dim = dim
        self.device = device
        self.min_var = min_var

        self.means = nn.Parameter(torch.randn(k, dim, device=device) * 0.1)
        self.log_vars = nn.Parameter(torch.zeros(k, dim, device=device))
        self.log_weights = nn.Parameter(torch.zeros(k, device=device))

    @property
    def weights(self) -> torch.Tensor:
        """Normalized mixture weights."""
        return F.softmax(self.log_weights, dim=0)

    @property
    def covariances(self) -> torch.Tensor:
        """Diagonal covariance (variance per component)."""
        return F.softplus(self.log_vars) + self.min_var

    def init_from_data(
        self,
        data: torch.Tensor,
        method: str = "kmeans++",
        n_init_samples: int = 50000,
    ) -> None:
        """
        Initialize GMM parameters from data.

        Args:
            data: Feature tensor [N, dim].
            method: Initialization method ('kmeans++' or 'random').
            n_init_samples: Max samples for initialization.
        """
        if data.shape[0] > n_init_samples:
            indices = torch.randperm(data.shape[0])[:n_init_samples]
            data = data[indices]

        data = data.to(self.device)

        if method == "kmeans++":
            centers = self._kmeans_plusplus_init(data)
        else:
            indices = torch.randperm(data.shape[0])[:self.k]
            centers = data[indices]

        with torch.no_grad():
            self.means.copy_(centers)
            global_var = data.var(dim=0, keepdim=True).expand(self.k, -1)
            self.log_vars.copy_(torch.log(global_var.clamp(min=self.min_var)))
            self.log_weights.zero_()

        print(f"[GMM] Initialized {self.k} components from {data.shape[0]} samples")

    def _kmeans_plusplus_init(self, data: torch.Tensor) -> torch.Tensor:
        """K-means++ initialization for cluster centers."""
        n = data.shape[0]
        centers = [data[torch.randint(n, (1,)).item()]]

        for _ in range(1, self.k):
            centers_tensor = torch.stack(centers)
            dists = torch.cdist(data, centers_tensor).min(dim=1).values
            probs = dists ** 2
            probs = probs / probs.sum()
            idx = torch.multinomial(probs, 1).item()
            centers.append(data[idx])

        return torch.stack(centers)

    def log_prob(
        self,
        x: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """
        Compute log probability of data under GMM.

        Args:
            x: Input features [N, dim].
            chunk_size: Batch size for memory efficiency.

        Returns:
            Log probability [N].
        """
        n = x.shape[0]
        log_probs = []

        for i in range(0, n, chunk_size):
            chunk = x[i:i + chunk_size]
            log_prob_chunk = self._log_prob_chunk(chunk)
            log_probs.append(log_prob_chunk)

        return torch.cat(log_probs)

    def _log_prob_chunk(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log probability for a chunk."""
        diff = x.unsqueeze(1) - self.means.unsqueeze(0)
        var = self.covariances

        mahal = ((diff ** 2) / var.unsqueeze(0)).sum(dim=-1)
        log_det = torch.log(var).sum(dim=-1)

        log_component = -0.5 * (
            self.dim * math.log(2 * math.pi) + log_det.unsqueeze(0) + mahal
        )
        log_component = log_component + torch.log(self.weights + 1e-10).unsqueeze(0)

        return torch.logsumexp(log_component, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """
        Compute negative log-likelihood loss.

        Args:
            x: Input features [N, dim].
            chunk_size: Batch size for memory efficiency.

        Returns:
            Scalar NLL loss.
        """
        log_probs = self.log_prob(x, chunk_size)
        return -log_probs.mean()

    @torch.no_grad()
    def soft_assign(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """
        Compute soft cluster assignments (posteriors).

        Args:
            x: Input features [N, dim] or [B, C, N] (will be flattened).
            temperature: Softmax temperature.
            chunk_size: Batch size for memory efficiency.

        Returns:
            Posterior probabilities [N, K].
        """
        if x.dim() == 3:
            b, c, n = x.shape
            x = x.permute(0, 2, 1).reshape(-1, c)

        x = x.float().to(self.device)
        posteriors = []

        for i in range(0, x.shape[0], chunk_size):
            chunk = x[i:i + chunk_size]
            post = self._soft_assign_chunk(chunk, temperature)
            posteriors.append(post)

        return torch.cat(posteriors)

    def _soft_assign_chunk(
        self,
        x: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """Compute soft assignments for a chunk."""
        diff = x.unsqueeze(1) - self.means.unsqueeze(0)
        var = self.covariances

        mahal = ((diff ** 2) / var.unsqueeze(0)).sum(dim=-1)
        log_det = torch.log(var).sum(dim=-1)

        log_component = -0.5 * (log_det.unsqueeze(0) + mahal)
        log_component = log_component + torch.log(self.weights + 1e-10).unsqueeze(0)

        return F.softmax(log_component / temperature, dim=1)

    def save(self, path: str) -> None:
        """Save GMM to file."""
        torch.save({
            "k": self.k,
            "dim": self.dim,
            "means": self.means.detach().cpu(),
            "covariances": self.covariances.detach().cpu(),
            "weights": self.weights.detach().cpu(),
        }, path)
        print(f"[GMM] Saved to {path}")

    @classmethod
    def load(
        cls,
        path: str,
        device: str = "cuda",
    ) -> "GradientGMM":
        """Load GMM from file."""
        data = torch.load(path, map_location=device, weights_only=False)

        gmm = cls(data["k"], data["dim"], device=device)

        with torch.no_grad():
            gmm.means.copy_(data["means"].to(device))
            var = data["covariances"].to(device)
            gmm.log_vars.copy_(torch.log(var.clamp(min=gmm.min_var)))
            gmm.log_weights.copy_(torch.log(data["weights"].to(device) + 1e-10))

        print(f"[GMM] Loaded K={data['k']}, dim={data['dim']} from {path}")
        return gmm


class FrozenGMM:
    """
    Frozen GMM for inference-only soft cluster assignments.

    Does not require gradients, optimized for fast inference.

    Args:
        k: Number of mixture components.
        dim: Feature dimension.
        device: Torch device.
        temperature: Softmax temperature for soft assignments.
    """

    def __init__(
        self,
        k: int,
        dim: int,
        device: str = "cuda",
        temperature: float = 1.0,
    ):
        self.k = k
        self.dim = dim
        self.device = device
        self.temperature = temperature

        self.means: Optional[torch.Tensor] = None
        self.covariances: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None

    @torch.no_grad()
    def soft_assign(
        self,
        x: torch.Tensor,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """
        Compute soft cluster assignments.

        Args:
            x: Input features [N, dim] or [B, C, N].
            chunk_size: Batch size for memory efficiency.

        Returns:
            Posterior probabilities [N, K].
        """
        if x.dim() == 3:
            b, c, n = x.shape
            x = x.permute(0, 2, 1).reshape(-1, c)

        x = x.float().to(self.device)
        posteriors = []

        for i in range(0, x.shape[0], chunk_size):
            chunk = x[i:i + chunk_size]
            post = self._soft_assign_chunk(chunk)
            posteriors.append(post)

        return torch.cat(posteriors)

    def _soft_assign_chunk(self, x: torch.Tensor) -> torch.Tensor:
        """Compute soft assignments for a chunk."""
        diff = x.unsqueeze(1) - self.means.unsqueeze(0)
        inv_var = 1.0 / (self.covariances + 1e-6)

        mahal = ((diff ** 2) * inv_var.unsqueeze(0)).sum(dim=-1)
        log_det = torch.log(self.covariances + 1e-6).sum(dim=-1)

        log_component = -0.5 * (log_det.unsqueeze(0) + mahal)
        log_component = log_component + torch.log(self.weights + 1e-10).unsqueeze(0)

        return F.softmax(log_component / self.temperature, dim=1)

    @classmethod
    def load(
        cls,
        path: str,
        device: str = "cuda",
        temperature: Optional[float] = None,
    ) -> "FrozenGMM":
        """Load frozen GMM from file."""
        data = torch.load(path, map_location=device, weights_only=False)

        temp = temperature if temperature is not None else data.get("temperature", 1.0)
        gmm = cls(data["k"], data["dim"], device=device, temperature=temp)

        gmm.means = data["means"].to(device)
        gmm.covariances = data["covariances"].to(device)
        gmm.weights = data["weights"].to(device)

        print(f"[FrozenGMM] Loaded K={data['k']}, dim={data['dim']}, temp={temp}")
        return gmm


def compute_gmm_metrics(
    gmm: GradientGMM,
    data: torch.Tensor,
    prev_means: Optional[torch.Tensor] = None,
    prev_vars: Optional[torch.Tensor] = None,
) -> dict:
    """
    Compute GMM quality metrics.

    Args:
        gmm: GMM model.
        data: Sample data for evaluation.
        prev_means: Previous means for delta tracking.
        prev_vars: Previous variances for delta tracking.

    Returns:
        Dictionary of metrics.
    """
    with torch.no_grad():
        posteriors = gmm.soft_assign(data[:10000])
        assignments = posteriors.argmax(dim=1)

        counts = torch.bincount(assignments, minlength=gmm.k).float()
        alive = (counts > 0).sum().item()

        probs = counts / counts.sum()
        probs = probs[probs > 0]
        weight_entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

        balance_cv = (counts.std() / counts.mean()).item() if counts.mean() > 0 else 0

        nll = gmm(data[:10000]).item()

        post_entropy = -(posteriors * torch.log(posteriors + 1e-10)).sum(dim=1).mean().item()

        mean_delta = 0.0
        var_delta = 0.0
        if prev_means is not None:
            mean_delta = (gmm.means - prev_means).abs().mean().item()
        if prev_vars is not None:
            var_delta = (gmm.covariances - prev_vars).abs().mean().item()

        var = gmm.covariances
        avg_var = var.mean().item()
        min_var = var.min().item()
        max_var = var.max().item()

        means = gmm.means
        inter_dist = torch.cdist(means, means).mean().item()

        intra_dist = 0.0
        for k_idx in range(min(gmm.k, 100)):
            mask = assignments == k_idx
            if mask.sum() > 1:
                cluster_data = data[:10000][mask]
                intra_dist += (cluster_data - means[k_idx]).pow(2).sum(dim=1).sqrt().mean().item()
        intra_dist /= min(gmm.k, 100)

    return {
        "alive": alive,
        "balance_cv": balance_cv,
        "weight_entropy": weight_entropy,
        "nll": nll,
        "posterior_entropy": post_entropy,
        "mean_delta": mean_delta,
        "var_delta": var_delta,
        "avg_var": avg_var,
        "min_var": min_var,
        "max_var": max_var,
        "inter_cluster_dist": inter_dist,
        "intra_cluster_dist": intra_dist,
    }
