"""Opt-in CPU interfaces using locked external code, never accuracy experiments.

Set TSGEEG_TEST_SOURCE_ROOT to a directory containing hive/ and eegit/ checkouts
prepared with third_party/fetch.py. No test fetches sources or pretrained data.
"""
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from tsgeeg_baselines.io import verify_source


def source(name):
    value = os.environ.get('TSGEEG_TEST_SOURCE_ROOT')
    if not value:
        pytest.skip('Set TSGEEG_TEST_SOURCE_ROOT for native upstream integration tests')
    root = Path(value) / name
    lock = Path(__file__).resolve().parents[2] / 'third_party/locks' / f'{name}.json'
    verify_source(root, lock)
    return root


def test_native_hive_200way_inference_replay():
    root = source('hive')
    from tsgeeg_baselines.methods.hive import HiveAdapter, HiveConfig
    config = HiveConfig('hive_release_synclr_b32_vae_g17', 2025, num_workers=0)
    model = HiveAdapter(config, root, 'cpu')
    rng = np.random.default_rng(23)
    eeg = rng.normal(size=(200, 17, 250)).astype(np.float32)
    visual = rng.normal(size=(200, 2304)).astype(np.float32)
    scores = model.score(eeg, visual)
    restored = HiveAdapter(config, root, 'cpu')
    restored.restore_inference_state(model.export_inference_state())
    assert scores.shape == (200, 200) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, restored.score(eeg, visual))


def test_native_eegit_200way_hook_replay(tmp_path):
    root = source('eegit')
    from tsgeeg_baselines.eegit_hooks import EEGiTHookRunner
    runner = EEGiTHookRunner(root, tmp_path)
    scores = np.eye(200, dtype=np.float32)
    for metrics in (runner.validation(scores, epoch=1), runner.test(scores)):
        assert (metrics.top1, metrics.top5, metrics.mrr) == (1., 1., 1.)
