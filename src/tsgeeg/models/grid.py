"""Immutable, jointly nested time/depth grids approved for the TSG-EEG ablation.

Depths are sampled CLIP residual blocks, not averages of depth intervals.
Every time/depth cross-product cell remains legal. The 5x5 entry is the
reference TSG-EEG geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType


GRID_SIZES = (3, 4, 5, 6, 10)
NEW_GRID_SIZES = (3, 4, 6, 10)
BLOCK_PCA_SEEDS = MappingProxyType({
    6: 2025, 11: 3034, 16: 4043, 24: 5052, 32: 6061,
    3: 7070, 9: 8079, 14: 9088, 20: 10097, 28: 11106,
})


@dataclass(frozen=True)
class GridSpec:
    grid_size: int
    window_slices: tuple[tuple[int, int], ...]
    clip_layers: tuple[int, ...]

    @property
    def cell_count(self):
        return self.grid_size ** 2

    @property
    def time_edges_ms(self):
        return (0, *(stop * 4 for _, stop in self.window_slices))

    @property
    def window_midpoints(self):
        """Physical window midpoints normalized to the complete 1000 ms."""
        return tuple((start + stop) / 500 for start, stop in self.window_slices)

    @property
    def identity(self):
        return self.to_dict()

    def to_dict(self):
        return {"grid_size": self.grid_size, "cell_count": self.cell_count,
                "window_slices": [list(pair) for pair in self.window_slices],
                "clip_layers": list(self.clip_layers),
                "pca_seed_map": {str(block): BLOCK_PCA_SEEDS[block] for block in self.clip_layers}}


def _spec(size, boundaries, blocks):
    return GridSpec(size, tuple(zip(boundaries[:-1], boundaries[1:])), blocks)


_GRIDS = MappingProxyType({
    3: _spec(3, (0, 50, 150, 250), (6, 16, 32)),
    4: _spec(4, (0, 50, 100, 150, 250), (6, 11, 16, 32)),
    5: _spec(5, (0, 50, 100, 150, 200, 250), (6, 11, 16, 24, 32)),
    6: _spec(6, (0, 25, 50, 100, 150, 200, 250), (3, 6, 11, 16, 24, 32)),
    10: _spec(10, tuple(range(0, 251, 25)), (3, 6, 9, 11, 14, 16, 20, 24, 28, 32)),
})


def grid_for(size=5):
    if type(size) is not int or size not in _GRIDS:
        raise ValueError(f"grid_size must be one of {GRID_SIZES}")
    return _GRIDS[size]
