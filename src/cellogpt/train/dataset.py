"""Chunked / random-crop PyTorch Dataset over packed 1D token shards."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class TokenShardDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Serves `(x, y)` next-token prediction windows of length `seq_len`.

    - `random_crop=True` (train): samples random offsets across the shard.
    - `random_crop=False` (val): non-overlapping contiguous chunks for exact PPL eval.
    """

    def __init__(
        self,
        source: str | Path | torch.Tensor,
        seq_len: int,
        random_crop: bool = True,
        samples_per_epoch: int | None = None,
        bos_id: int = 1,
        bos_prob: float = 0.5,
    ) -> None:
        if isinstance(source, torch.Tensor):
            tokens = source.to(dtype=torch.long)
        else:
            tokens = torch.load(Path(source), weights_only=True).to(dtype=torch.long)

        if tokens.ndim != 1 or tokens.numel() < 2:
            raise ValueError(f"Expected 1D token tensor with >=2 tokens, got shape {tuple(tokens.shape)}")

        self.tokens = tokens
        self.seq_len = min(seq_len, int(tokens.numel()) - 1)
        self.random_crop = random_crop
        self.max_start = int(tokens.numel()) - self.seq_len - 1
        self.bos_prob = bos_prob

        # Pre-index valid <BOS> start positions so random_crop frequently sees the control header
        if random_crop and bos_prob > 0:
            valid_bos = torch.nonzero(tokens[: self.max_start + 1] == bos_id, as_tuple=False).squeeze(-1)
            self.bos_starts = valid_bos if valid_bos.numel() > 0 else None
        else:
            self.bos_starts = None

        if random_crop:
            default_len = max(1, (int(tokens.numel()) - 1) // self.seq_len)
            self._length = samples_per_epoch if samples_per_epoch is not None else default_len
        else:
            self._length = max(1, (int(tokens.numel()) - 1) // self.seq_len)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.random_crop:
            if self.bos_starts is not None and torch.rand(1).item() < self.bos_prob:
                pick = int(torch.randint(0, self.bos_starts.numel(), (1,)).item())
                start = int(self.bos_starts[pick].item())
            else:
                start = int(torch.randint(0, self.max_start + 1, (1,)).item()) if self.max_start > 0 else 0
        else:
            start = idx * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]
