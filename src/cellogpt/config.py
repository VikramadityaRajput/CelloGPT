"""Typed configuration loader: YAML -> nested dataclasses."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 128
    max_seq_len: int = 512
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 192
    d_ff: int = 512
    dropout: float = 0.1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class TrainConfig:
    device: str = "mps"
    precision: str = "float32"
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    warmup_steps: int = 50
    max_steps: int = 500
    grad_clip: float = 1.0
    eval_interval: int = 100
    ckpt_interval: int = 250
    seed: int = 1337

    def __post_init__(self) -> None:
        self.betas = tuple(self.betas)  # type: ignore[assignment]
        if self.precision not in {"float32", "bfloat16", "float16"}:
            raise ValueError(f"Unsupported precision: {self.precision}")


@dataclass
class PathsConfig:
    shards_dir: str = "data/shards"
    ckpt_dir: str = "checkpoints"
    log_dir: str = "logs"
    output_dir: str = "outputs"


@dataclass
class S3Config:
    enabled: bool = False
    bucket: str | None = None
    prefix: str = "cello-gpt"

    def __post_init__(self) -> None:
        if self.bucket is None:
            self.bucket = os.environ.get("CELLOGPT_S3_BUCKET")


@dataclass
class Config:
    run_name: str = "default"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    s3: S3Config = field(default_factory=S3Config)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, data: dict[str, Any] | None):
    data = data or {}
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> Config:
    data = dict(data)
    sections = {"model": ModelConfig, "train": TrainConfig, "paths": PathsConfig, "s3": S3Config}
    kwargs: dict[str, Any] = {name: _build(cls, data.pop(name, None)) for name, cls in sections.items()}
    if "run_name" in data:
        kwargs["run_name"] = data.pop("run_name")
    if data:
        raise ValueError(f"Unknown top-level config keys: {sorted(data)}")
    return Config(**kwargs)


def load_config(path: str | os.PathLike) -> Config:
    with open(Path(path)) as f:
        return config_from_dict(yaml.safe_load(f) or {})
