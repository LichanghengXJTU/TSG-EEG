from dataclasses import FrozenInstanceError, asdict
from fractions import Fraction

import pytest

from tsgeeg.models.config import ModelConfig
from tsgeeg.models.grid import BLOCK_PCA_SEEDS, GRID_SIZES, NEW_GRID_SIZES, grid_for


def test_locked_nested_grids_and_joint_half_up_mapping():
    assert GRID_SIZES == (3, 4, 5, 6, 10)
    assert NEW_GRID_SIZES == (3, 4, 6, 10)
    previous_edges, previous_blocks = set(), set()
    expected_widths = {3: (200, 400, 400), 4: (200, 200, 200, 400),
                       5: (200,) * 5, 6: (100, 100, 200, 200, 200, 200), 10: (100,) * 10}
    for n in GRID_SIZES:
        grid = grid_for(n)
        edges, blocks = grid.time_edges_ms, grid.clip_layers
        assert edges[0] == 0 and edges[-1] == 1000 and 200 in edges
        assert tuple(b - a for a, b in zip(edges, edges[1:])) == expected_widths[n]
        assert previous_edges <= set(edges) and previous_blocks <= set(blocks)
        assert grid.cell_count == n * n and len(blocks) == n
        for t, block in zip(edges[1:], blocks):
            value = (Fraction(3 * t, 100) if t <= 200 else
                     Fraction(6) + Fraction(t - 200, 40) if t <= 600 else
                     Fraction(16) + Fraction(t - 600, 25))
            assert block == int(value + Fraction(1, 2))
        previous_edges, previous_blocks = set(edges), set(blocks)


def test_seed_map_preserves_old_five_and_appends_only_approved_new_blocks():
    assert dict(BLOCK_PCA_SEEDS) == {6: 2025, 11: 3034, 16: 4043, 24: 5052, 32: 6061,
                                   3: 7070, 9: 8079, 14: 9088, 20: 10097, 28: 11106}
    assert len(set(BLOCK_PCA_SEEDS.values())) == 10
    for n in GRID_SIZES:
        assert grid_for(n).identity["pca_seed_map"] == {str(b): BLOCK_PCA_SEEDS[b] for b in grid_for(n).clip_layers}


@pytest.mark.parametrize("n", GRID_SIZES)
def test_config_grid_roundtrip_and_production_lock(n):
    config = ModelConfig(grid_size=n).validate_production()
    assert config.clip_layers == grid_for(n).clip_layers
    assert config.window_slices == grid_for(n).window_slices
    assert config.cell_count == n * n
    assert ModelConfig.from_value(asdict(config)) == config
    with pytest.raises(ValueError, match="CLIP"):
        ModelConfig(grid_size=n, clip_layers=(1,))
    with pytest.raises(ValueError, match="production"):
        ModelConfig(grid_size=n, dropout=.2).validate_production()


@pytest.mark.parametrize("bad", [0, 1, 2, 7, 8, 9, 11, "5", 5., True, None])
def test_only_approved_grids_are_accepted(bad):
    with pytest.raises(ValueError, match="grid_size"):
        grid_for(bad)
    with pytest.raises(ValueError, match="grid_size"):
        ModelConfig(grid_size=bad)


def test_grid_definition_cannot_be_changed_through_returned_values():
    with pytest.raises(FrozenInstanceError):
        grid_for(3).grid_size = 5
    with pytest.raises(TypeError):
        BLOCK_PCA_SEEDS[3] = 1
    identity = grid_for(4).identity
    identity["window_slices"][0][1] = 0
    identity["pca_seed_map"]["6"] = 0
    assert grid_for(4).window_slices[0] == (0, 50)
    assert grid_for(4).identity["pca_seed_map"]["6"] == 2025
