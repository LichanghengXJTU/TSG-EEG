"""Numerical and experiment-unit checks for the new data contract."""
from pathlib import Path
import sys

import numpy as np
import pytest


from tsgeeg.reconstruction.data import (EpisodeSchedule, auto_shrink_covariance_sum, compare_waveforms,
                           concept_split, epoch_chunk, inverse_sqrt, test_group_map,
                           verify_mean4_identity)
from tsgeeg.reconstruction.prepare import load_native_helpers


@pytest.fixture(scope="module")
def native():
    return load_native_helpers()


def test_exact_epoch_waveforms_and_covariance_match_native_g63(native):
    rng = np.random.default_rng(456)
    raw = rng.normal(size=(63, 2400)) * 1e-5
    samples = np.asarray([300, 1000, 1200])
    expected = native._epoch_chunk(raw, samples)
    observed = epoch_chunk(raw, samples)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(auto_shrink_covariance_sum(observed), native._auto_shrink_covariance_sum(expected))


def test_baseline_includes_sample_zero_and_fourier_grid():
    # Periodic at 1200 samples makes the independent analytic resampling
    # reference exact; a DC offset must cancel before the 4x downsampling.
    phase = np.arange(1200)
    epoch = 7 + np.sin(2 * np.pi * 3 * phase / 1200)
    raw = np.stack([epoch, 2 * epoch])
    expected = np.sin(2 * np.pi * 3 * np.arange(300) / 300) - (epoch[:201] - 7).mean()
    actual = epoch_chunk(raw, [200])
    np.testing.assert_allclose(actual[0, 0], expected[50:], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(actual[0, 1], 2 * expected[50:], rtol=1e-6, atol=1e-7)
    with pytest.raises(IndexError, match="boundary"):
        epoch_chunk(raw, [199])
    with pytest.raises(IndexError, match="boundary"):
        epoch_chunk(raw, [201])


def test_g17_must_fit_covariance_after_channel_selection():
    rng = np.random.default_rng(170)
    latent = rng.normal(size=(30, 1, 250))
    noise = rng.normal(size=(30, 4, 250)) * .2
    epochs = (noise + latent * np.array([1, 2, 3, 4])[None, :, None]).astype(np.float32)
    selected = epochs[:, [0, 2], :]
    full_w = inverse_sqrt(auto_shrink_covariance_sum(epochs) / len(epochs))
    subset_cov = auto_shrink_covariance_sum(selected) / len(selected)
    subset_w = inverse_sqrt(subset_cov)
    np.testing.assert_allclose(subset_w @ subset_cov @ subset_w.T, np.eye(2), atol=1e-12)
    direct = np.einsum("cd,bdt->bct", subset_w, selected)
    sliced_after_mvnn = np.einsum("cd,bdt->bct", full_w, epochs)[:, [0, 2]]
    assert np.linalg.norm(direct - sliced_after_mvnn) / np.linalg.norm(direct) > .1
    assert np.isfinite(direct).all()
    with pytest.raises(FloatingPointError, match="positive definite"):
        inverse_sqrt(np.zeros((2, 2)))


def test_split_is_fixed_concept_disjoint_and_panel_is_in_validation():
    concepts = np.repeat(np.arange(1654), 10)
    result = concept_split(concepts)
    assert [len(result[key]) for key in ("fit", "validation", "reserve", "formal", "development_panel")] == [13240, 1650, 1650, 16540, 165]
    assert set(result["development_panel"]) <= set(result["validation"])
    assert np.array_equal(np.sort(np.concatenate([result[k] for k in ("fit", "validation", "reserve")])), np.arange(16540))
    rng_order = np.random.default_rng(2024).permutation(np.arange(1654))
    assert result["development_panel"] == (rng_order[1324:1489] * 10).tolist()
    concept_sets = [set(concepts[result[k]]) for k in ("fit", "validation", "reserve")]
    assert not concept_sets[0] & concept_sets[1] and not concept_sets[0] & concept_sets[2]
    assert not concept_sets[1] & concept_sets[2]


@pytest.mark.parametrize("split", ["fit", "formal"])
def test_schedule_covers_every_image_once_and_no_duplicate_concepts(split):
    concepts = np.repeat(np.arange(1654), 10)
    ids = [f"image-{i:05d}" for i in range(len(concepts))]
    selected = concept_split(concepts)[split]
    first = EpisodeSchedule(ids, concepts, selected, batch_size=1024, seed=2025)
    second = EpisodeSchedule(ids, concepts, selected[::-1], batch_size=1024, seed=2025)
    previous = None
    for epoch in (0, 1, 39, 79):
        batches = first.batches(epoch)
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.sort(selected))
        for a, b in zip(batches, second.batches(epoch)):
            assert 0 < len(a) <= 1024
            assert len(np.unique(concepts[a])) == len(a)
            np.testing.assert_array_equal(a, b)
        assert max(map(len, batches)) - min(map(len, batches)) <= 1
        if previous is not None:
            assert not np.array_equal(batches[0], previous)
        previous = batches[0]


def test_schedule_handles_small_irregular_concepts_without_fillers():
    concepts = np.asarray([1, 1, 1, 1, 2, 2, 3])
    schedule = EpisodeSchedule(list("abcdefg"), concepts, np.arange(7), batch_size=3, seed=4)
    batches = schedule.batches(2)
    assert len(batches) == 4
    assert sum(map(len, batches)) == 7
    assert all(len(set(concepts[b])) == len(b) for b in batches)
    with pytest.raises(ValueError, match="unique valid"):
        EpisodeSchedule(list("abcdefg"), concepts, [0, 0])


def _events(n_images=3):
    rows = []
    for session in range(1, 5):
        for image in range(1, n_images + 1):
            for index in np.random.RandomState(20200220).permutation(21)[:20]:
                rows.append({"item_number": image, "session": session,
                    "event_file": f"ses-{session}/test.tsv", "bdf_file": f"ses-{session}/test.bdf",
                    "source_row": image * 100 + int(index), "sample": image * 10000 + int(index) * 10})
    return rows


def test_group_map_covers_only_selected_80_and_balances_every_session():
    events = _events()
    mapping = test_group_map(events, n_images=3)
    assert mapping.shape == (20, 3, 4)
    np.testing.assert_array_equal(np.sort(mapping.ravel()), np.arange(240))
    np.testing.assert_array_equal(mapping, test_group_map(events, n_images=3))
    for group in mapping:
        for image, four in enumerate(group, 1):
            assert [events[int(i)]["session"] for i in four] == [1, 2, 3, 4]
            assert {events[int(i)]["item_number"] for i in four} == {image}
    # High dynamic range, random EEG probes verify all selected trials are
    # represented with the same weight, not merely group-map dimensions.
    trials = np.random.default_rng(22).normal(size=(240, 4, 250)) * 100
    means = trials[mapping].mean(axis=2).astype(np.float32)
    native_mean = np.stack([trials[[i for i, r in enumerate(events) if r["item_number"] == image]].mean(axis=0)
                            for image in range(1, 4)]).astype(np.float32)
    assert verify_mean4_identity(means, native_mean)["passed"]
    corrupted = means.copy()
    corrupted[0, 1] += 1
    with pytest.raises(ValueError, match="does not equal"):
        verify_mean4_identity(corrupted, native_mean)
    with pytest.raises(ValueError, match="20 selected"):
        test_group_map(events[:-1], n_images=3)


def test_full_waveform_comparison_catches_late_corruption():
    original = np.ones((100, 3, 250), dtype=np.float32)
    exact = compare_waveforms(original, original)
    assert exact["compared_values"] == original.size and exact["max_abs_diff"] == 0
    corrupt = original.copy()
    corrupt[-1, -1, -1] += .01
    with pytest.raises(ValueError, match="waveform mismatch"):
        compare_waveforms(corrupt, original, chunk_rows=7)
