"""Lazy sliding windows: windows are gathered on the fly from a [T, D] tensor, never materialised.

A source is built from one or more contiguous segments; windows never cross segment borders.
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import torch


def segment_window_starts(
    lengths: Sequence[int], win: int, stride: int = 1, time_range: tuple[int, int] | None = None
) -> np.ndarray:
    """Start indices (in the concatenated series) of all windows lying inside one segment.

    ``time_range`` optionally restricts windows to lie fully inside ``[start, end)`` of the
    concatenated series (used for temporal partitioning).
    """
    starts, offset = [], 0
    lo, hi = time_range if time_range is not None else (0, sum(lengths))
    for length in lengths:
        a, b = max(offset, lo), min(offset + length, hi)
        if b - a >= win:
            starts.append(np.arange(a, b - win + 1, stride, dtype=np.int64))
        offset += length
    if not starts:
        raise ValueError("no complete window fits in the given segments")
    return np.concatenate(starts)


class WindowSource:
    """Segments of a multivariate series stored on ``device``, plus the start index of each window."""

    def __init__(
        self,
        segments: Sequence[np.ndarray],
        win: int,
        stride: int,
        device: str | torch.device,
        columns: Sequence[int] | None = None,
        time_range: tuple[int, int] | None = None,
    ):
        series = np.concatenate(segments, axis=0)
        if columns is not None:
            series = series[:, list(columns)]
        self.series = torch.as_tensor(np.ascontiguousarray(series, dtype=np.float32), device=device)
        self.win = win
        self.lengths = [len(s) for s in segments]
        starts = segment_window_starts(self.lengths, win, stride, time_range)
        self.starts_np = starts
        self.starts = torch.as_tensor(starts, device=device)
        self._offsets = torch.arange(win, device=device)

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def n_features(self) -> int:
        return self.series.shape[1]

    def gather(self, starts: torch.Tensor) -> torch.Tensor:
        """Windows [B, win, D] for the given start indices."""
        return self.series[starts[:, None] + self._offsets[None, :]]

    def batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
        subsample: int = 1,
    ) -> Iterator[torch.Tensor]:
        starts = self.starts[::subsample] if subsample > 1 else self.starts
        if shuffle:
            perm = torch.randperm(len(starts), generator=generator).to(starts.device)
            starts = starts[perm]
        n = len(starts)
        stop = n - n % batch_size if drop_last else n
        for i in range(0, stop, batch_size):
            yield self.gather(starts[i : i + batch_size])


def window_to_point_scores(window_scores: np.ndarray, window_starts: np.ndarray, n_points: int, win: int) -> np.ndarray:
    """Assign each window score to the last time step of the window.

    Points that close no window (the first ``win - 1`` of every segment) receive the
    minimum score, i.e. they are never flagged.
    """
    point = np.full(n_points, float(np.min(window_scores)), dtype=np.float64)
    point[window_starts + win - 1] = window_scores
    return point
