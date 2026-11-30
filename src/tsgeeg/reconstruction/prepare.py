"""Prepare reconstruction EEG from native BDF, with separately bound montage-specific covariance.

Example (CPU preprocessing; all ten subjects are supported)::

    python -m tsgeeg.reconstruction.prepare \
      --raw-root /path/to/nm000232 --reference-processed-root /path/to/processed \
      --data-root /path/to/prepared --pca /path/to/pca_development.npz --subjects 8

Existing completed output is verified and reused.  An interrupted staging
directory is never mistaken for a completed subject and is not auto-deleted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .data import (CHANNELS_63, DATA_SCHEMA, GROUP_ALGORITHM, MONTAGES, N_TIMES,
                   TEST_COUNT, TRAIN_COUNT, PreparedData, auto_shrink_covariance_sum,
                   compare_waveforms, concept_split, epoch_chunk, inverse_sqrt,
                   test_group_map, verify_mean4_identity)
from .io import atomic_json, canonical_sha, read_json, sha, tree_manifest, verify_tree
from .protocol import PCA_SHA256, SUBJECTS


@contextmanager
def _lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def load_native_helpers():
    from tsgeeg.data import preprocess as module
    if (tuple(module.CHANNELS_63) != CHANNELS_63 or module.PREPROCESSING_SEED != 20200220
            or (module.N_TRAIN_IMAGES, module.N_OFFICIAL_IMAGES, module.N_CHANNELS, module.N_TIMES)
            != (TRAIN_COUNT, TEST_COUNT, len(CHANNELS_63), N_TIMES)):
        raise ValueError("Native channel/selection contract differs")
    return module


def _source_stat(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _source_record(path):
    before = _source_stat(path)
    checksum = sha(path)
    if before != _source_stat(path):
        raise ValueError(f"Source changed while hashing: {path}")
    return {**before, "sha256": checksum}


def collect_events(native, raw_root, subject, session, partition):
    """Retain native selected rows, while adding original TSV identities.

    Source trial rows include non-image rows when assigning ``source_row``.
    The independent native-RNG check catches a changed selector immediately;
    the original RNG never gets replaced by the mean4 grouping RNG.
    """
    raw_root = Path(raw_root).resolve()
    selected = native._select_events(raw_root, subject, session, partition)
    grouped, lookup = defaultdict(list), {}
    for event_file, bdf_file in native._partition_files(raw_root, subject, session, partition):
        for source_row, row in enumerate(native._read_tsv(event_file)):
            if row.get("trial_type") != "image":
                continue
            item, sample = int(row["tot_img_number"]), int(row["sample"])
            key = (str(bdf_file), sample)
            if key in lookup:
                raise ValueError(f"Duplicate physical event in {event_file}: {sample}")
            lookup[key] = {"item_number": item, "session": int(session), "partition": partition,
                           "event_file": str(event_file.relative_to(raw_root)),
                           "bdf_file": str(bdf_file.relative_to(raw_root)),
                           "source_row": int(source_row), "sample": sample}
            grouped[item].append(key)
    maximum = 2 if partition == "train" else 20
    expected = []
    for item in sorted(grouped):
        rows = grouped[item]
        if len(rows) < maximum:
            raise ValueError(f"Missing native {partition} repetitions for item {item}")
        expected.extend(rows[int(i)] for i in np.random.RandomState(20200220).permutation(len(rows))[:maximum])
    actual = [(str(row.bdf_path), int(row.sample)) for row in selected]
    if actual != expected or [int(row.output_index) for row in selected] != list(range(len(selected))):
        raise ValueError("Native selection differs from the frozen per-image RNG20200220 rule")
    result = []
    for index, row in enumerate(selected):
        record = dict(lookup[(str(row.bdf_path), int(row.sample))])
        if record["item_number"] != int(row.item_number):
            raise ValueError("Selected EEG and stimulus item differ")
        result.append({**record, "selected_index": index})
    return result


def _verify_pca(path, fit_ids):
    path = Path(path).resolve()
    actual = sha(path)
    if actual != PCA_SHA256:
        raise ValueError(f"PCA differs from the frozen development PCA: {actual}")
    with np.load(path, allow_pickle=False) as stored:
        ids = stored["fit_image_ids"].tolist()
        blocks = stored["blocks"].tolist()
        definition = json.loads(str(stored["definition_json"]))
    if ids != list(fit_ids) or blocks != [6, 11, 16, 24, 32] or definition.get("scope") != "development":
        raise ValueError("Frozen PCA fitting rows or feature blocks differ")
    return {"source_path": str(path), "sha256": actual, "fit_ids_sha256": canonical_sha(ids),
            "blocks": blocks, "shared_across_subjects": True, "refit": False}


def prepare_shared(native, raw_root, data_root, pca_path):
    raw_root, data_root = Path(raw_root).resolve(), Path(data_root).resolve()
    train = native._stimulus_metadata(raw_root, "train")
    test = native._stimulus_metadata(raw_root, "test")
    concepts = np.asarray([row["concept_id"] for row in train], dtype=np.int64)
    split = concept_split(concepts)
    train_ids, official_ids = [row["image_id"] for row in train], [row["image_id"] for row in test]
    pca = _verify_pca(pca_path, [train_ids[i] for i in split["fit"]])
    identity = {"schema": DATA_SCHEMA, "stimulus_table_sha256": sha(raw_root / "stimuli" / "stimuli.tsv"),
                "train_items_sha256": canonical_sha(train), "official_items_sha256": canonical_sha(test),
                "split_sha256": canonical_sha(split), "pca_sha256": pca["sha256"]}
    shared = data_root / "shared"
    with _lock(data_root / ".shared.lock"):
        if (shared / "receipt.json").exists():
            receipt = read_json(shared / "receipt.json")
            if receipt["identity"] != identity:
                raise ValueError("Existing shared data binds different stimuli, split, or PCA")
            verify_tree(shared, receipt["artifacts"])
            return receipt
        # Parent asset preparation may already have written visual_refs.json;
        # it is intentionally not owned by, or included in, this data receipt.
        shared.mkdir(parents=True, exist_ok=True)
        values = {"train_ids.json": train_ids, "official_ids.json": official_ids,
                  "train_items.json": train, "official_items.json": test, "split.json": split,
                  "pca_ref.json": pca}
        for name, value in values.items():
            target = shared / name
            if target.exists() and read_json(target) != value:
                raise ValueError(f"Incomplete shared artifact differs: {target}")
            if not target.exists():
                atomic_json(target, value)
        concept_path = shared / "concept_ids.npy"
        if concept_path.exists():
            if not np.array_equal(np.load(concept_path, allow_pickle=False), concepts):
                raise ValueError("Incomplete shared concept rows differ")
        else:
            _save_array(concept_path, concepts)
        artifacts = {name: {"sha256": sha(shared / name), "bytes": (shared / name).stat().st_size}
                     for name in [*values, "concept_ids.npy"]}
        receipt = {"schema": DATA_SCHEMA, "identity": identity, "artifacts": artifacts,
                   "metadata_source": str(raw_root / "stimuli" / "stimuli.tsv")}
        atomic_json(shared / "receipt.json", receipt)
        return receipt


def _save_array(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        np.save(handle, value, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_epochs(events, path, raw_root, channels, *, fit_covariance):
    import mne

    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                       shape=(len(events), len(channels), N_TIMES))
    by_bdf = defaultdict(list)
    for row in events:
        by_bdf[row["bdf_file"]].append(row)
    covariance_sum = np.zeros((len(channels), len(channels)), dtype=np.float64) if fit_covariance else None
    covariance_count = 0
    for name in sorted(by_bdf):
        raw = mne.io.read_raw_bdf(Path(raw_root) / name, preload=True, verbose="ERROR")
        if abs(float(raw.info["sfreq"]) - 1000.0) > 1e-9:
            raise ValueError(f"{name}: expected 1000 Hz")
        if any(channel not in raw.ch_names for channel in channels):
            raise ValueError(f"{name}: missing requested EEG channels")
        # This selection precedes epoch extraction and its own MVNN fit.
        raw.pick_channels(list(channels), ordered=True, verbose="ERROR")
        raw_data = raw.get_data()
        rows = by_bdf[name]
        for start in range(0, len(rows), 64):
            chunk_rows = rows[start:start + 64]
            chunk = epoch_chunk(raw_data, np.asarray([row["sample"] - raw.first_samp for row in chunk_rows]))
            output[[row["selected_index"] for row in chunk_rows]] = chunk
            if fit_covariance:
                covariance_sum += auto_shrink_covariance_sum(chunk)
                covariance_count += len(chunk)
        raw.close()
        del raw_data, raw
        gc.collect()
    output.flush()
    del output
    if fit_covariance and covariance_count != len(events):
        raise AssertionError("Covariance did not see every selected training trial")
    return covariance_sum, covariance_count


def _accumulate(events, epoch_path, whitening, total, counts, *, group_sum=None, event_groups=None):
    epochs = np.load(epoch_path, mmap_mode="r", allow_pickle=False)
    for start in range(0, len(events), 128):
        rows = events[start:start + 128]
        whitened = np.einsum("cd,bdt->bct", whitening,
                            np.asarray(epochs[start:start + 128], dtype=np.float64), optimize=True)
        if not np.isfinite(whitened).all():
            raise FloatingPointError("Nonfinite whitened EEG")
        for local, row in enumerate(rows):
            image = row["item_number"] - 1
            total[image] += whitened[local]
            counts[image] += 1
            if group_sum is not None:
                group = int(event_groups[row["flat_test_index"]])
                group_sum[group, image] += whitened[local]


def _validate_reference_metadata(native, reference, shared):
    if tuple((reference / "channels.txt").read_text().splitlines()) != CHANNELS_63:
        raise ValueError("Legacy G63 channel order differs")
    for source, target in (("train_items.tsv", "train_items.json"), ("official_items.tsv", "official_items.json")):
        rows = native._read_tsv(reference / source)
        expected = read_json(shared / target)
        if len(rows) != len(expected) or any({key: str(value) for key, value in b.items()} != a
                                             for a, b in zip(rows, expected)):
            raise ValueError(f"Legacy EEG row identities differ: {reference / source}")


def prepare_subject(native, raw_root, reference_processed_root, data_root, subject):
    """Create both montages; publish only after exhaustive native validation."""
    subject = int(subject)
    if subject not in range(1, 11):
        raise ValueError("Subject must be in 1..10")
    raw_root, data_root = Path(raw_root).resolve(), Path(data_root).resolve()
    shared, final = data_root / "shared", data_root / f"sub-{subject:02d}"
    reference = Path(reference_processed_root).resolve() / f"sub-{subject:02d}" if reference_processed_root else None
    with _lock(data_root / f".sub-{subject:02d}.lock"):
        if final.exists():
            data = PreparedData(data_root, subject, verify=True)
            for name, current in (("tsgeeg.reconstruction/data.py", Path(__file__).with_name("data.py")),
                                  ("tsgeeg.reconstruction/prepare.py", Path(__file__)),
                                  (str(Path(native.__file__).resolve()), Path(native.__file__))):
                if data.receipt["source_code"].get(name) != sha(current):
                    raise ValueError(f"Completed subject was prepared with different code: {name}")
            print(json.dumps({"subject": subject, "status": "verified_existing", "receipt": str(final / "receipt.json")}), flush=True)
            return data.receipt
        if reference is not None:
            _validate_reference_metadata(native, reference, shared)
        reference_sources = ({str(reference / name): _source_record(reference / name)
                          for name in ("train_eeg.npy", "official_eeg.npy", "train_items.tsv", "official_items.tsv", "channels.txt")}
                          if reference is not None else {})
        work = data_root / "_work" / f"sub-{subject:02d}"
        if work.exists():
            raise FileExistsError(f"Incomplete preparation exists; inspect it before retrying: {work}")
        work.mkdir(parents=True)
        started = time.time()
        events = {"train": [], "test": []}
        sessions = {}
        source_paths = set()
        for session in range(1, 5):
            sessions[session] = {}
            for partition in ("train", "test"):
                rows = collect_events(native, raw_root, subject, session, partition)
                if partition == "test":
                    for row in rows:
                        row["flat_test_index"] = len(events["test"])
                        events["test"].append(row)
                else:
                    events["train"].extend(rows)
                sessions[session][partition] = rows
                for event_path, bdf_path in native._partition_files(raw_root, subject, session, partition):
                    source_paths.update((event_path, bdf_path))
        # Counts are checked before any BDF work; no trial imputation is allowed.
        train_counts = np.bincount([r["item_number"] - 1 for r in events["train"]], minlength=TRAIN_COUNT)
        if train_counts.shape != (TRAIN_COUNT,) or not np.all(train_counts == 4):
            raise ValueError("Native train selection does not give exactly four trials per image")
        group_map = test_group_map(events["test"])
        inverse_groups = np.empty(len(events["test"]), dtype=np.int64)
        for group in range(20):
            inverse_groups[group_map[group].ravel()] = group
        atomic_json(work / "events.json", {"schema": DATA_SCHEMA, "subject": subject,
                    "raw_root": str(raw_root), "native_seed": 20200220,
                    "source_row_index": "zero-based TSV data row including non-image events", **events})
        _save_array(work / "test_group_map.npy", group_map)
        print(json.dumps({"subject": subject, "status": "hashing_native_sources", "files": len(source_paths)}), flush=True)
        sources = {str(p.relative_to(raw_root)): _source_record(p) for p in sorted(source_paths)}
        validations, session_fits = {}, {}
        for montage, channels in MONTAGES.items():
            output = work / montage
            output.mkdir()
            train_sum = np.zeros((TRAIN_COUNT, len(channels), N_TIMES), dtype=np.float64)
            test_sum = np.zeros((TEST_COUNT, len(channels), N_TIMES), dtype=np.float64)
            group_sum = np.zeros((20, TEST_COUNT, len(channels), N_TIMES), dtype=np.float64)
            train_count, test_count = np.zeros(TRAIN_COUNT, dtype=np.int16), np.zeros(TEST_COUNT, dtype=np.int16)
            whitenings, fit_receipts = [], []
            for session in range(1, 5):
                train_events, test_events = sessions[session]["train"], sessions[session]["test"]
                train_path, test_path = work / f"{montage}_train_epochs.npy", work / f"{montage}_test_epochs.npy"
                covariance_sum, count = _write_epochs(train_events, train_path, raw_root, channels, fit_covariance=True)
                whitening = inverse_sqrt(covariance_sum / count)
                whitenings.append(whitening)
                _accumulate(train_events, train_path, whitening, train_sum, train_count)
                _write_epochs(test_events, test_path, raw_root, channels, fit_covariance=False)
                _accumulate(test_events, test_path, whitening, test_sum, test_count,
                            group_sum=group_sum, event_groups=inverse_groups)
                train_path.unlink()
                test_path.unlink()
                fit_receipts.append({"session": session, "fit_trials": count,
                                     "fit_partition": "native_train_all_stimuli", "test_fit_trials": 0})
                print(json.dumps({"subject": subject, "montage": montage, "session": session,
                                  "status": "whitened", "fit_trials": count}), flush=True)
            if not np.all(train_count == 4) or not np.all(test_count == 80):
                raise ValueError("Native trial counts changed during whitening")
            train_mean = (train_sum / train_count[:, None, None]).astype(np.float32)
            test_mean = (test_sum / test_count[:, None, None]).astype(np.float32)
            mean4 = (group_sum / 4).astype(np.float32)
            if not np.isfinite(train_mean).all():
                raise FloatingPointError("Nonfinite mean4 training EEG")
            checks = {"mean4_mean80_identity": verify_mean4_identity(mean4, test_mean)}
            if montage == "G63" and reference is not None:
                checks["full_native_train_waveforms"] = compare_waveforms(train_mean, np.load(reference / "train_eeg.npy", mmap_mode="r", allow_pickle=False))
                checks["full_native_test_waveforms"] = compare_waveforms(test_mean, np.load(reference / "official_eeg.npy", mmap_mode="r", allow_pickle=False))
            for name, value in (("train_eeg.npy", train_mean), ("test_mean80.npy", test_mean),
                                ("test_mean4.npy", mean4), ("session_whitening.npy", np.stack(whitenings)),
                                ("train_counts.npy", train_count), ("test_counts.npy", test_count)):
                _save_array(output / name, value)
            atomic_json(output / "channels.json", list(channels))
            validations[montage], session_fits[montage] = checks, fit_receipts
            del train_sum, test_sum, group_sum, train_mean, test_mean, mean4
            gc.collect()
        for relative, record in sources.items():
            if _source_stat(raw_root / relative) != {k: record[k] for k in ("bytes", "mtime_ns")}:
                raise ValueError(f"Native input changed while preprocessing: {relative}")
        for name, record in reference_sources.items():
            if _source_stat(name) != {k: record[k] for k in ("bytes", "mtime_ns")}:
                raise ValueError(f"Legacy validation input changed while preprocessing: {name}")
        artifacts = tree_manifest(work)
        import scipy
        import mne
        receipt = {"schema": DATA_SCHEMA, "subject": subject,
                   "shared_receipt_sha256": sha(shared / "receipt.json"),
                   "artifacts": artifacts, "native_sources": {"root": str(raw_root), "files": sources},
                   "source_code": {str(Path(native.__file__).resolve()): sha(native.__file__),
                                   "tsgeeg.reconstruction/data.py": sha(Path(__file__).with_name("data.py")),
                                   "tsgeeg.reconstruction/prepare.py": sha(__file__)},
                   "reference_validation_sources": reference_sources,
                   "software": {"numpy": np.__version__, "scipy": scipy.__version__, "mne": mne.__version__},
                   "preprocessing": {"raw_hz": 1000, "epoch_offsets": [-200, 1000],
                       "baseline_points": 201, "resample": "scipy.signal.resample Fourier 1200 to 300",
                       "resampled_crop": [50, 300], "output_dtype": "float32",
                       "native_selection_seed": 20200220, "train_repetitions": 4, "test_repetitions": 80,
                       "montages_selected_before_mvnn": True, "mvnn_session_fit": session_fits},
                   "test_groups": {"algorithm": GROUP_ALGORITHM, "shape": list(group_map.shape),
                       "index_target": "events.json:test", "groups": 20, "trials_per_group": 4,
                       "one_trial_per_session": True, "cover_selected_trials_once": True},
                   "validation": validations, "elapsed_seconds": time.time() - started}
        atomic_json(work / "receipt.json", receipt)
        os.replace(work, final)
        print(json.dumps({"subject": subject, "status": "completed", "receipt": str(final / "receipt.json"),
                          "elapsed_seconds": receipt["elapsed_seconds"]}), flush=True)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--reference-processed-root", type=Path, help="Optional independent waveform audit cache")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 11), default=list(SUBJECTS))
    parser.add_argument("--shared-only", action="store_true", help="Validate/create shared identities and PCA reference only")
    args = parser.parse_args(argv)
    # Prohibit using the raw or reference cache directories as a reconstruction output.
    output = args.data_root.resolve()
    for protected in [args.raw_root.resolve()] + ([args.reference_processed_root.resolve()] if args.reference_processed_root else []):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError(f"Preparation destination {output} overlaps protected input {protected}")
    if len(set(args.subjects)) != len(args.subjects):
        raise ValueError("Subjects must be unique")
    native = load_native_helpers()
    prepare_shared(native, args.raw_root, args.data_root, args.pca)
    if not args.shared_only:
        for subject in args.subjects:
            prepare_subject(native, args.raw_root, args.reference_processed_root, args.data_root, subject)


if __name__ == "__main__":
    main()
