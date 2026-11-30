from __future__ import annotations

import csv
import gc
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from tsgeeg_baselines.banks import write_rows
from tsgeeg_baselines.contract import (
    CHANNELS_63,
    N_CHANNELS,
    N_OFFICIAL_IMAGES,
    N_TIMES,
    N_TRAIN_IMAGES,
    PREPROCESSING_SEED,
    SUBJECTS,
    Paths,
)


@dataclass(frozen=True)
class SelectedEvent:
    item_number: int
    bdf_path: Path
    sample: int
    output_index: int


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _partition_files(raw_root: Path, subject: int, session: int, partition: str) -> list[tuple[Path, Path]]:
    eeg_dir = raw_root / f"sub-{subject:02d}" / f"ses-{session:02d}" / "eeg"
    if partition == "train":
        event_paths = sorted(eeg_dir.glob(f"sub-{subject:02d}_ses-{session:02d}_task-train_run-*_events.tsv"))
        expected = 5
    elif partition == "test":
        event_paths = sorted(eeg_dir.glob(f"sub-{subject:02d}_ses-{session:02d}_task-test_events.tsv"))
        expected = 1
    else:
        raise ValueError(partition)
    if len(event_paths) != expected:
        raise FileNotFoundError(
            f"sub-{subject:02d}/ses-{session:02d} {partition}: expected {expected} events files, found {len(event_paths)}"
        )
    pairs: list[tuple[Path, Path]] = []
    for event_path in event_paths:
        bdf_path = event_path.with_name(event_path.name.replace("_events.tsv", "_eeg.bdf"))
        if not bdf_path.is_file():
            raise FileNotFoundError(bdf_path)
        pairs.append((event_path, bdf_path))
    return pairs


def _select_events(
    raw_root: Path,
    subject: int,
    session: int,
    partition: str,
) -> list[SelectedEvent]:
    maximum = 2 if partition == "train" else 20
    grouped: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for event_path, bdf_path in _partition_files(raw_root, subject, session, partition):
        for row in _read_tsv(event_path):
            if row.get("trial_type") != "image":
                continue
            if not row.get("tot_img_number"):
                raise ValueError(f"Missing tot_img_number in {event_path}")
            grouped[int(row["tot_img_number"])].append((bdf_path, int(row["sample"])))
    full_item_count = N_TRAIN_IMAGES if partition == "train" else N_OFFICIAL_IMAGES
    expected_unique = N_TRAIN_IMAGES // 2 if partition == "train" else N_OFFICIAL_IMAGES
    invalid_ids = sorted(item for item in grouped if not 1 <= item <= full_item_count)
    if len(grouped) != expected_unique or invalid_ids:
        raise ValueError(
            f"sub-{subject:02d}/ses-{session:02d} {partition}: non-canonical "
            f"tot_img_number coverage; unique={len(grouped)}, invalid={invalid_ids[:3]}"
        )
    selected: list[SelectedEvent] = []
    for item_number in sorted(grouped):
        rows = grouped[item_number]
        if len(set(rows)) != len(rows):
            raise ValueError(
                f"sub-{subject:02d}/ses-{session:02d} {partition} item "
                f"{item_number}: duplicate BDF/sample event"
            )
        if len(rows) < maximum:
            raise ValueError(
                f"sub-{subject:02d}/ses-{session:02d} {partition} item {item_number}: "
                f"requires {maximum} repetitions, found {len(rows)}"
            )
        # Match sklearn.utils.shuffle(..., random_state=20200220, n_samples=max_rep):
        # reset the same RandomState independently for every image condition.
        indices = np.random.RandomState(PREPROCESSING_SEED).permutation(len(rows))[:maximum]
        for index in indices:
            bdf_path, sample = rows[int(index)]
            selected.append(
                SelectedEvent(
                    item_number=item_number,
                    bdf_path=bdf_path,
                    sample=sample,
                    output_index=len(selected),
                )
            )
    return selected


def _epoch_chunk(raw_data: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Extract baseline-corrected [-.2,1.0) epochs and return [B,63,250]."""
    offsets = np.arange(-200, 1000, dtype=np.int64)
    indices = samples[:, None] + offsets[None, :]
    if indices.min() < 0 or indices.max() >= raw_data.shape[1]:
        raise IndexError("An EEG epoch crosses a BDF boundary")
    epochs = raw_data[:, indices].transpose(1, 0, 2).astype(np.float64, copy=False)
    epochs -= epochs[:, :, :201].mean(axis=2, keepdims=True)
    downsampled = signal.resample(epochs, 300, axis=2)
    cropped = downsampled[:, :, 50:300]
    if cropped.shape[1:] != (N_CHANNELS, N_TIMES):
        raise AssertionError(cropped.shape)
    if not np.isfinite(cropped).all():
        raise FloatingPointError("Non-finite epoched EEG")
    return cropped.astype(np.float32)


def _auto_shrink_covariance_sum(epochs: np.ndarray) -> np.ndarray:
    """Vectorized sklearn shrinkage='auto' covariance, summed across epochs.

    This is algebraically the StandardScaler + LedoitWolf path used by
    sklearn.discriminant_analysis._cov(..., shrinkage='auto'), evaluated in
    float64 for each [time, channel] epoch.
    """
    x = np.asarray(epochs, dtype=np.float64).transpose(0, 2, 1)
    x -= x.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(np.square(x), axis=1))
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    standardized = x / safe_scale[:, None, :]
    n_samples = standardized.shape[1]
    n_features = standardized.shape[2]
    empirical = np.einsum("btc,btd->bcd", standardized, standardized, optimize=True) / n_samples
    empirical_trace = np.mean(np.square(standardized), axis=1)
    mu = empirical_trace.sum(axis=1) / n_features
    beta_prime = np.sum(np.square(np.square(standardized).sum(axis=2)), axis=1)
    delta_prime = np.sum(np.square(empirical), axis=(1, 2))
    beta = (beta_prime / n_samples - delta_prime) / (n_features * n_samples)
    delta = (
        delta_prime
        - 2.0 * mu * empirical_trace.sum(axis=1)
        + n_features * np.square(mu)
    ) / n_features
    beta = np.minimum(beta, delta)
    shrinkage = np.divide(beta, delta, out=np.zeros_like(beta), where=delta != 0.0)
    shrunk = (1.0 - shrinkage[:, None, None]) * empirical
    diagonal = np.arange(n_features)
    shrunk[:, diagonal, diagonal] += shrinkage[:, None] * mu[:, None]
    shrunk *= safe_scale[:, :, None] * safe_scale[:, None, :]
    if not np.isfinite(shrunk).all():
        raise FloatingPointError("Non-finite auto-shrink covariance")
    return shrunk.sum(axis=0, dtype=np.float64)


def _write_selected_epochs(events: list[SelectedEvent], path: Path, *, accumulate_covariance: bool) -> tuple[float, np.ndarray | None]:
    import mne

    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(events), N_CHANNELS, N_TIMES))
    by_bdf: dict[Path, list[SelectedEvent]] = defaultdict(list)
    for event in events:
        by_bdf[event.bdf_path].append(event)
    covariance_sum = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64) if accumulate_covariance else None
    covariance_count = 0
    for bdf_path in sorted(by_bdf):
        raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose="ERROR")
        if abs(float(raw.info["sfreq"]) - 1000.0) > 1e-9:
            raise ValueError(f"{bdf_path}: expected 1000 Hz, got {raw.info['sfreq']}")
        missing = [name for name in CHANNELS_63 if name not in raw.ch_names]
        if missing:
            raise ValueError(f"{bdf_path}: missing EEG channels {missing}")
        raw.pick_channels(list(CHANNELS_63), ordered=True, verbose="ERROR")
        raw_data = raw.get_data()
        rows = by_bdf[bdf_path]
        for start in range(0, len(rows), 64):
            chunk_rows = rows[start : start + 64]
            samples = np.asarray([row.sample - raw.first_samp for row in chunk_rows], dtype=np.int64)
            chunk = _epoch_chunk(raw_data, samples)
            output_indices = np.asarray([row.output_index for row in chunk_rows], dtype=np.int64)
            output[output_indices] = chunk
            if covariance_sum is not None:
                covariance_sum += _auto_shrink_covariance_sum(chunk)
                covariance_count += len(chunk)
        del raw_data, raw
        gc.collect()
    output.flush()
    if covariance_sum is not None and covariance_count != len(events):
        raise AssertionError((covariance_count, len(events)))
    return float(covariance_count), covariance_sum


def _inverse_sqrt(covariance: np.ndarray) -> np.ndarray:
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    if values.min() <= 0.0 or not np.isfinite(values).all():
        raise FloatingPointError(f"MVNN covariance is not positive definite; minimum eigenvalue={values.min()}")
    inverse = (vectors * np.power(values, -0.5)[None, :]) @ vectors.T
    if not np.isfinite(inverse).all():
        raise FloatingPointError("Non-finite MVNN inverse square root")
    return inverse


def _accumulate_whitened(
    destination_sum: np.ndarray,
    destination_count: np.ndarray,
    events: list[SelectedEvent],
    epoch_path: Path,
    whitening: np.ndarray,
) -> None:
    epochs = np.load(epoch_path, mmap_mode="r")
    for start in range(0, len(events), 128):
        stop = min(start + 128, len(events))
        chunk = np.asarray(epochs[start:stop], dtype=np.float64)
        whitened = np.einsum("cd,bdt->bct", whitening, chunk, optimize=True)
        if not np.isfinite(whitened).all():
            raise FloatingPointError("Non-finite whitened EEG")
        for local_index, event in enumerate(events[start:stop]):
            target = event.item_number - 1
            destination_sum[target] += whitened[local_index]
            destination_count[target] += 1
    del epochs


def _stimulus_metadata(raw_root: Path, partition: str) -> list[dict[str, object]]:
    rows = _read_tsv(raw_root / "stimuli" / "stimuli.tsv")
    prefix = "stim-train" if partition == "train" else "stim-test"
    chosen = [row for row in rows if row["stimulus_id"].startswith(prefix)]
    expected = N_TRAIN_IMAGES if partition == "train" else N_OFFICIAL_IMAGES
    if len(chosen) != expected:
        raise ValueError(f"Stimulus table {partition}: expected {expected}, found {len(chosen)}")
    result: list[dict[str, object]] = []
    for index, row in enumerate(chosen, start=1):
        stimulus_number = int(re.search(r"(\d+)$", row["stimulus_id"]).group(1))  # type: ignore[union-attr]
        if stimulus_number != index:
            raise ValueError(f"Non-canonical {partition} stimulus order at {row['stimulus_id']}")
        original_match = re.search(r'original filename "([^"]+)"', row["description"])
        if original_match is None:
            raise ValueError(f"Cannot recover original filename from {row['description']}")
        original_filename = Path(original_match.group(1)).name
        original = Path(original_filename).stem
        # The ZIP archives retain the original THINGS filename inside the
        # canonical concept directory; stimuli.tsv's generic filename is not
        # the extracted archive member name.
        relative_image_path = str(
            Path(str(row["filename"])).with_name(original_filename)
        )
        if partition == "train":
            concept_directory = Path(relative_image_path).parent.name
            concept_id = int(concept_directory.split("_", 1)[0]) - 1
        else:
            concept_id = index - 1
        result.append(
            {
                "item_number": index,
                "image_id": original,
                "concept_id": concept_id,
                "image_path": relative_image_path,
            }
        )
    if len({str(row["image_id"]) for row in result}) != expected:
        raise ValueError(f"Duplicate {partition} image IDs in stimuli.tsv")
    if partition == "train":
        concept_counts = Counter(int(row["concept_id"]) for row in result)
        if len(concept_counts) != 1_654 or set(concept_counts.values()) != {10}:
            raise ValueError("Training stimuli must contain 1,654 concepts with exactly 10 images each")
    return result


def prepare_subject(paths: Paths, subject: int) -> None:
    if subject not in SUBJECTS:
        raise ValueError(subject)
    output_root = paths.processed / f"sub-{subject:02d}"
    work_root = paths.processed / "_work" / f"sub-{subject:02d}"
    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    train_sum = np.zeros((N_TRAIN_IMAGES, N_CHANNELS, N_TIMES), dtype=np.float64)
    train_count = np.zeros(N_TRAIN_IMAGES, dtype=np.int16)
    official_sum = np.zeros((N_OFFICIAL_IMAGES, N_CHANNELS, N_TIMES), dtype=np.float64)
    official_count = np.zeros(N_OFFICIAL_IMAGES, dtype=np.int16)

    for session in range(1, 5):
        train_events = _select_events(paths.raw, subject, session, "train")
        test_events = _select_events(paths.raw, subject, session, "test")
        train_path = work_root / f"ses-{session:02d}_train.npy"
        test_path = work_root / f"ses-{session:02d}_test.npy"
        covariance_count, covariance_sum = _write_selected_epochs(
            train_events, train_path, accumulate_covariance=True
        )
        if covariance_sum is None or covariance_count <= 0:
            raise AssertionError("Missing train-only covariance")
        whitening = _inverse_sqrt(covariance_sum / covariance_count)
        _accumulate_whitened(train_sum, train_count, train_events, train_path, whitening)
        _write_selected_epochs(test_events, test_path, accumulate_covariance=False)
        _accumulate_whitened(official_sum, official_count, test_events, test_path, whitening)
        train_path.unlink()
        test_path.unlink()

    if not np.all(train_count == 4):
        bad = np.flatnonzero(train_count != 4)
        raise ValueError(f"sub-{subject:02d}: train mean4 failed for {len(bad)} images")
    if not np.all(official_count == 80):
        bad = np.flatnonzero(official_count != 80)
        raise ValueError(f"sub-{subject:02d}: official mean80 failed for {len(bad)} images")
    train_mean = (train_sum / train_count[:, None, None]).astype(np.float32)
    official_mean = (official_sum / official_count[:, None, None]).astype(np.float32)
    if not np.isfinite(train_mean).all() or not np.isfinite(official_mean).all():
        raise FloatingPointError(f"sub-{subject:02d}: non-finite mean EEG")
    np.save(output_root / "train_eeg.npy", train_mean, allow_pickle=False)
    np.save(output_root / "official_eeg.npy", official_mean, allow_pickle=False)
    (output_root / "channels.txt").write_text("\n".join(CHANNELS_63) + "\n", encoding="utf-8")
    write_rows(
        output_root / "train_items.tsv",
        _stimulus_metadata(paths.raw, "train"),
        ("item_number", "image_id", "concept_id", "image_path"),
    )
    write_rows(
        output_root / "official_items.tsv",
        _stimulus_metadata(paths.raw, "test"),
        ("item_number", "image_id", "concept_id", "image_path"),
    )
    shutil.rmtree(work_root)


def prepare_data(paths: Paths, subjects: tuple[int, ...] = SUBJECTS, workers: int = 1) -> None:
    if workers <= 1:
        for subject in subjects:
            prepare_subject(paths, subject)
        return
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(prepare_subject, paths, subject) for subject in subjects]
        for future in futures:
            future.result()
