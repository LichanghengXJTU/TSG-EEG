"""Native event selection boundaries and artifact failure modes."""
import csv
from pathlib import Path
import sys
import types

import numpy as np
import pytest


from tsgeeg.reconstruction.data import auto_shrink_covariance_sum, epoch_chunk, test_group_map, verify_mean4_identity
from tsgeeg.reconstruction.prepare import _accumulate, _write_epochs, collect_events, load_native_helpers, main


def _event_file(root, partition, rows, run=None):
    folder = root / "sub-01" / "ses-01" / "eeg"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"sub-01_ses-01_task-{partition}" + (f"_run-{run:02d}" if run is not None else "")
    path = folder / f"{stem}_events.tsv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("trial_type", "tot_img_number", "sample"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    path.with_name(path.name.replace("_events.tsv", "_eeg.bdf")).touch()
    return path


@pytest.fixture
def native(monkeypatch):
    module = load_native_helpers()
    monkeypatch.setattr(module, "N_OFFICIAL_IMAGES", 2)
    monkeypatch.setattr(module, "N_TRAIN_IMAGES", 4)
    return module


def test_official_21st_trial_is_selected_by_native_rng_before_grouping(tmp_path, native):
    rows = [{"trial_type": "target", "tot_img_number": "", "sample": 200}]
    for item, count in ((1, 20), (2, 21)):
        rows.extend({"trial_type": "image", "tot_img_number": item, "sample": 10000 * item + i * 100}
                    for i in range(count))
    _event_file(tmp_path, "test", rows)
    selected = collect_events(native, tmp_path, 1, 1, "test")
    assert len(selected) == 40
    expected = np.random.RandomState(20200220).permutation(21)[:20]
    assert [r["sample"] for r in selected[20:]] == (20000 + expected * 100).tolist()
    assert [r["source_row"] for r in selected[20:]] == (21 + expected).tolist()
    assert all(r["partition"] == "test" for r in selected)


def test_missing_train_trial_fails_without_imputation(tmp_path, native):
    for run in range(1, 6):
        rows = []
        if run == 1:
            rows = [{"trial_type": "image", "tot_img_number": 1, "sample": 1000},
                    {"trial_type": "image", "tot_img_number": 2, "sample": 2000},
                    {"trial_type": "image", "tot_img_number": 2, "sample": 3000}]
        _event_file(tmp_path, "train", rows, run)
    with pytest.raises(ValueError, match="requires 2 repetitions"):
        collect_events(native, tmp_path, 1, 1, "train")


def test_native_selector_change_is_rejected(tmp_path, native, monkeypatch):
    rows = [{"trial_type": "image", "tot_img_number": item, "sample": item * 10000 + i * 100}
            for item in (1, 2) for i in range(20)]
    _event_file(tmp_path, "test", rows)
    original = native._select_events
    monkeypatch.setattr(native, "_select_events", lambda *args: original(*args)[::-1])
    with pytest.raises(ValueError, match="frozen per-image RNG20200220"):
        collect_events(native, tmp_path, 1, 1, "test")


def test_prepare_cli_rejects_overlapping_reference_inputs(tmp_path):
    reference = tmp_path / "reference"
    with pytest.raises(ValueError, match="overlaps protected"):
        main(["--raw-root", str(tmp_path / "raw"),
              "--reference-processed-root", str(reference), "--data-root", str(reference / "prepared"),
              "--pca", str(tmp_path / "pca.npz")])


def test_bdf_epoch_writer_selects_raw_channels_and_never_fits_test(tmp_path, monkeypatch):
    raw_values = np.random.default_rng(41).normal(size=(3, 3000))

    class Raw:
        def __init__(self):
            self.info, self.ch_names, self.first_samp = {"sfreq": 1000.0}, ["A", "B", "C"], 10
            self.values = raw_values

        def pick_channels(self, selected, ordered, verbose):
            assert ordered
            self.values = self.values[[self.ch_names.index(name) for name in selected]]
            self.ch_names = selected

        def get_data(self):
            return self.values

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "mne", types.SimpleNamespace(io=types.SimpleNamespace(read_raw_bdf=lambda *a, **k: Raw())))
    events = [{"bdf_file": "a.bdf", "sample": 410, "selected_index": 1},
              {"bdf_file": "a.bdf", "sample": 910, "selected_index": 0}]
    cov, count = _write_epochs(events, tmp_path / "train.npy", tmp_path, ["C", "A"], fit_covariance=True)
    epochs = epoch_chunk(raw_values[[2, 0]], np.asarray([400, 900]))
    np.testing.assert_array_equal(np.load(tmp_path / "train.npy"), epochs[::-1])
    np.testing.assert_array_equal(cov, auto_shrink_covariance_sum(epochs))
    assert count == 2
    cov, count = _write_epochs(events, tmp_path / "test.npy", tmp_path, ["C", "A"], fit_covariance=False)
    assert cov is None and count == 0


def test_session_accumulator_maps_flat_test_events_into_shared_groups(tmp_path):
    events = []
    for session in range(1, 5):
        for image in range(1, 3):
            for trial in range(20):
                events.append({"session": session, "item_number": image, "flat_test_index": len(events),
                    "sample": image * 10000 + trial * 100, "source_row": image * 20 + trial,
                    "event_file": f"ses-{session}/test.tsv", "bdf_file": f"ses-{session}/test.bdf"})
    mapping = test_group_map(events, n_images=2)
    inverse = np.empty(len(events), dtype=np.int64)
    for group in range(20):
        inverse[mapping[group].ravel()] = group
    all_epochs = np.random.default_rng(30).normal(size=(160, 2, 250)).astype(np.float32)
    totals, counts = np.zeros((2, 2, 250)), np.zeros(2, dtype=np.int16)
    groups = np.zeros((20, 2, 2, 250))
    for session in range(4):
        path = tmp_path / f"session-{session}.npy"
        np.save(path, all_epochs[session * 40:(session + 1) * 40])
        _accumulate(events[session * 40:(session + 1) * 40], path, np.eye(2), totals, counts,
                    group_sum=groups, event_groups=inverse)
    assert counts.tolist() == [80, 80]
    np.testing.assert_allclose(groups / 4, all_epochs[mapping].astype(np.float64).mean(axis=2), atol=1e-15)
    assert verify_mean4_identity((groups / 4).astype(np.float32), (totals / 80).astype(np.float32))["passed"]
