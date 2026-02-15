"""Utility functions for JEPA training."""

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist


def setup_distributed() -> tuple:
    """
    Initialize distributed training.

    Returns:
        Tuple of (rank, local_rank, world_size).
    """
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if current process is main."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def get_rank() -> int:
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get world size."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


@torch.no_grad()
def ema_update(
    target: nn.Module,
    online: nn.Module,
    decay: float = 0.996,
) -> None:
    """
    Update target encoder with exponential moving average.

    Args:
        target: Target encoder to update.
        online: Online encoder to copy from.
        decay: EMA decay factor (0 = copy, 1 = no update).
    """
    online_dict = online.state_dict()
    target_dict = target.state_dict()

    for key in target_dict:
        if key in online_dict:
            target_dict[key] = decay * target_dict[key] + (1 - decay) * online_dict[key]

    target.load_state_dict(target_dict)


def unwrap(model: nn.Module) -> nn.Module:
    """Unwrap model from DataParallel or DistributedDataParallel."""
    if hasattr(model, "module"):
        return model.module
    return model


def count_parameters(model: nn.Module) -> dict:
    """
    Count model parameters.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total,
        "trainable": trainable,
        "total_millions": total / 1e6,
        "trainable_millions": trainable / 1e6,
    }


def save_checkpoint(
    path: str,
    online: nn.Module,
    target: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    **kwargs,
) -> None:
    """
    Save training checkpoint.

    Args:
        path: Checkpoint path.
        online: Online encoder.
        target: Target encoder.
        optimizer: Optimizer.
        step: Current training step.
        **kwargs: Additional items to save.
    """
    checkpoint = {
        "online": unwrap(online).state_dict(),
        "target": target.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        **kwargs,
    }
    torch.save(checkpoint, path)
    print(f"[Checkpoint] Saved to {path}")


def load_checkpoint(
    path: str,
    online: nn.Module,
    target: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cuda",
) -> dict:
    """
    Load training checkpoint.

    Args:
        path: Checkpoint path.
        online: Online encoder.
        target: Target encoder (optional).
        optimizer: Optimizer (optional).
        device: Device to load to.

    Returns:
        Checkpoint dictionary with metadata.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    online_state = checkpoint.get("online", checkpoint.get("state_dict", checkpoint))
    online_state = {k.replace("module.", ""): v for k, v in online_state.items()}
    unwrap(online).load_state_dict(online_state, strict=False)

    if target is not None and "target" in checkpoint:
        target.load_state_dict(checkpoint["target"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    step = checkpoint.get("step", 0)
    print(f"[Checkpoint] Loaded from {path}, step={step}")

    return checkpoint


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def cosine_scheduler(
    base_value: float,
    final_value: float,
    step: int,
    total_steps: int,
    warmup_steps: int = 0,
) -> float:
    """
    Cosine schedule with optional warmup.

    Args:
        base_value: Starting value.
        final_value: Final value.
        step: Current step.
        total_steps: Total number of steps.
        warmup_steps: Number of warmup steps.

    Returns:
        Scheduled value.
    """
    if step < warmup_steps:
        return base_value * step / warmup_steps

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)

    return final_value + 0.5 * (base_value - final_value) * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())


def linear_scheduler(
    start_value: float,
    end_value: float,
    step: int,
    total_steps: int,
) -> float:
    """
    Linear schedule.

    Args:
        start_value: Starting value.
        end_value: Final value.
        step: Current step.
        total_steps: Total number of steps.

    Returns:
        Scheduled value.
    """
    progress = min(1.0, step / max(1, total_steps))
    return start_value + (end_value - start_value) * progress
