"""Memory-mapped uint16 binary shard dataset loader for ANJ-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset):
    """Read fixed-length token blocks from one or more uint16 .bin shard files."""

    def __init__(self, shard_paths: list[str | Path], seq_len: int) -> None:
        self.seq_len = seq_len
        self.arrays: list[np.ndarray] = []
        self.cumulative_blocks: list[int] = []

        total_blocks = 0
        for p in shard_paths:
            path = Path(p)
            if not path.exists():
                raise FileNotFoundError(f"Shard not found: {path}")
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            n_blocks = max(0, (len(arr) - 1) // seq_len)
            if n_blocks > 0:
                self.arrays.append(arr)
                total_blocks += n_blocks
                self.cumulative_blocks.append(total_blocks)

        self._total_blocks = total_blocks

    def __len__(self) -> int:
        return self._total_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self._total_blocks:
            raise IndexError(idx)

        shard_i = 0
        prev_cum = 0
        for i, cum in enumerate(self.cumulative_blocks):
            if idx < cum:
                shard_i = i
                break
            prev_cum = cum

        local_idx = idx - prev_cum
        start = local_idx * self.seq_len
        arr = self.arrays[shard_i]
        chunk = np.asarray(arr[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
