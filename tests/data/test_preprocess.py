import numpy as np
import pytest
from scipy import signal
from sklearn.discriminant_analysis import _cov
from tsgeeg.data.preprocess import _epoch_chunk, _auto_shrink_covariance_sum, _inverse_sqrt
from tsgeeg_baselines.contract import CHANNELS_63, select_channels
from tsgeeg_baselines.inputs import split_indices


def test_raw_epoch_matches_baseline_resample_crop():
    raw = np.random.default_rng(21).normal(size=(63, 4000))
    samples = np.array([700, 1700])
    actual = _epoch_chunk(raw, samples)
    expected = np.stack([raw[:, n-200:n+1000] for n in samples])
    expected -= expected[:, :, :201].mean(axis=2, keepdims=True)
    expected = signal.resample(expected, 300, axis=2)[:, :, 50:300].astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(IndexError): _epoch_chunk(raw, np.array([2]))


def test_mvnn_covariance_matches_sklearn_and_inverse_whitens():
    epochs = np.random.default_rng(9).normal(size=(4, 7, 250)).astype(np.float32)
    expected = sum(_cov(x.T.astype(np.float64), shrinkage='auto') for x in epochs)
    actual = _auto_shrink_covariance_sum(epochs)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    whitening = _inverse_sqrt(actual / len(epochs))
    np.testing.assert_allclose(whitening @ (actual / len(epochs)) @ whitening, np.eye(7), atol=1e-12)


def test_development_panels_exclude_train_and_cover_ten_images():
    concepts = np.repeat(np.arange(1654), 10)
    fit, panels = split_indices(concepts)
    assert len(fit) == 13240 and len(panels) == 10
    assert all(len(p) == 165 for p in panels)
    assert not set(concepts[fit]) & set(concepts[np.concatenate(panels)])
    assert len(set(np.concatenate(panels))) == 1650


def test_fixed_channel_selection():
    x = np.arange(63 * 250).reshape(1, 63, 250)
    selected = select_channels(x, 17)
    assert selected.shape == (1, 17, 250)
    assert len(CHANNELS_63) == len(set(CHANNELS_63)) == 63
    np.testing.assert_array_equal(selected[:, 0], x[:, CHANNELS_63.index('P7')])
