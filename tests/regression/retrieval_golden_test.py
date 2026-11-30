"""Numeric regression uses synthetic outputs only; no source checkout or weights."""
import hashlib
import json
from pathlib import Path
import importlib.util
import numpy as np
import pytest
from tsgeeg.models import config, tsg_eeg
from tsgeeg.retrieval.losses import balanced_symmetric_nce

_ROOT = Path(__file__).parent
_spec = importlib.util.spec_from_file_location('retrieval_golden_inputs', _ROOT / 'retrieval_golden_inputs.py')
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)


@pytest.mark.parametrize('grid_size', [3, 4, 5, 6, 10])
def test_scientific_forward_and_gradient_reference(grid_size):
    manifest = json.loads((_ROOT / 'retrieval_golden/manifest.json').read_text())
    path = _ROOT / f'retrieval_golden/grid-{grid_size}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['grids'][str(grid_size)]['fixture_sha256']
    actual, identity = _inputs.collect(config, tsg_eeg, balanced_symmetric_nce, grid_size)
    expected_identity = manifest['grids'][str(grid_size)]
    # normal_ consumes the same RNG stream on both CPU architectures, but its
    # vectorized log/sin/cos path is not bit-identical to scalar math. Only those
    # two known tensors use numerical references; no other hashes are relaxed.
    normal_keys = set(_inputs.NORMAL_INITIALIZATION_KEYS)
    assert set(identity['initial_state_sha256']) == set(expected_identity['initial_state_sha256'])
    assert {key: value for key, value in identity['initial_state_sha256'].items() if key not in normal_keys} == {
        key: value for key, value in expected_identity['initial_state_sha256'].items() if key not in normal_keys
    }
    assert identity['post_construction_rng_sha256'] == expected_identity['post_construction_rng_sha256']
    with np.load(path, allow_pickle=False) as expected:
        assert set(expected.files) == set(actual)
        for key in actual:
            assert actual[key].shape == expected[key].shape, key
            if key.startswith('initial.'):
                name = key.removeprefix('initial.')
                assert name in normal_keys
                assert hashlib.sha256(expected[key].tobytes()).hexdigest() == expected_identity['initial_state_sha256'][name]
                tolerance = manifest['normal_initialization_tolerance']
            else:
                tolerance = manifest['tolerance']
            np.testing.assert_allclose(actual[key], expected[key], **tolerance, err_msg=key)
