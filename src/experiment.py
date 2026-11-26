from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader


@dataclass(frozen=True) # To be inherited in experiment configurations
class Settings:
    epochs: int = 50
    batch_size: int = 128
    seed: int = 42
    device: str = "cuda"
    patience: int | None = 10
    detect_training_anomalies: bool = False


@dataclass # To be used in experiment configurations
class Experiment:
    model: nn.Module
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    loss: Callable[[Tensor, Tensor], Tensor]
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    metrics: dict[str, Callable[[Tensor, Tensor], Tensor | float]] = field(default_factory=dict)
    prepare_batch: Callable | None = None   # Pre-processing function (avoid using because its not serializable; try to use the DataLoader instead).
