"""Training package: shard dataset and Trainer loop."""

from .dataset import TokenShardDataset
from .trainer import Trainer, build_optimizer, get_lr, resolve_device

__all__ = ["TokenShardDataset", "Trainer", "build_optimizer", "get_lr", "resolve_device"]
