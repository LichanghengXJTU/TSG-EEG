"""Canonical EEG rows, native trial processing, and shared epoch schedules.

No route or subject enters the training schedule RNG.  G17 is selected from
the raw recording, then has its own covariance fit; slicing whitened G63 is
not an implementation of G17.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import numpy as np
from scipy import signal

from .io import read_json, sha, verify_tree
from .protocol import CHANNELS_17

CHANNELS_63 = tuple("Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 F2 F4 F6 F8 FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 T7 C5 C3 C1 Cz C2 C4 C6 T8 TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split())
MONTAGES = {"G63": CHANNELS_63, "G17": tuple(CHANNELS_17)}
TRAIN_COUNT, TEST_COUNT, N_TIMES = 16540, 200, 250
DATA_SCHEMA = "tsg-eeg-reconstruction-data-1"
GROUP_ALGORITHM = "image_then_session_pcg64_2024_on_native_selected_event_order_v1"
SCHEDULE_ALGORITHM = "seedsequence_seed_epoch_101_least_loaded_distinct_concepts_v1"


def concept_split(concepts):
    """Frozen RNG2024, concept-disjoint split in canonical image row order."""
    concepts = np.asarray(concepts, dtype=np.int64)
    canonical = np.asarray(list(dict.fromkeys(map(int, concepts))), dtype=np.int64)
    if concepts.shape != (TRAIN_COUNT,) or canonical.shape != (1654,):
        raise ValueError("Expected 16540 images from 1654 concepts")
    if any(np.count_nonzero(concepts == c) != 10 for c in canonical):
        raise ValueError("Each training concept must have exactly ten images")
    order = np.random.Generator(np.random.PCG64(2024)).permutation(canonical)
    groups = {"fit": order[:1324], "validation": order[1324:1489], "reserve": order[1489:]}
    result = {name: np.flatnonzero(np.isin(concepts, values)).tolist()
              for name, values in groups.items()}
    result["formal"] = list(range(TRAIN_COUNT))
    result["development_panel"] = [int(np.flatnonzero(concepts == c)[0])
                                   for c in groups["validation"]]
    result["concepts"] = {name: values.tolist() for name, values in groups.items()}
    result["seed"] = 2024
    return result


class EpisodeSchedule:
    """Visit each chosen image once, with at most one image/concept/batch.

    Batch lengths may differ, and no examples are invented to fill a batch.
    ``batches(epoch)`` returns absolute canonical image row indices.  The
    schedule works for both the 13240-image fit and 16540-image formal sets.
    """
    algorithm = SCHEDULE_ALGORITHM

    def __init__(self, image_ids, concept_ids, indices, batch_size=1024, seed=2024):
        self.image_ids = tuple(map(str, image_ids))
        self.concept_ids = np.asarray(concept_ids)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seed, self.batch_size = int(seed), int(batch_size)
        if self.seed < 0 or self.batch_size < 1 or self.indices.ndim != 1 or not len(self.indices):
            raise ValueError("Need nonnegative seed, positive batch size, and nonempty 1D rows")
        if len(self.image_ids) != len(self.concept_ids) or len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("Image IDs must be unique and aligned with concepts")
        if (len(np.unique(self.indices)) != len(self.indices) or self.indices.min() < 0
                or self.indices.max() >= len(self.image_ids)):
            raise ValueError("Training indices must be unique valid image rows")
        self.groups = defaultdict(list)
        for index in self.indices:
            self.groups[str(self.concept_ids[index])].append(int(index))
        self.concepts = tuple(sorted(self.groups))
        for rows in self.groups.values():
            rows.sort(key=lambda index: self.image_ids[index])
        self.batch_count = max(math.ceil(len(self.indices) / self.batch_size),
                               max(map(len, self.groups.values())))

    def batches(self, epoch):
        if int(epoch) != epoch or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, int(epoch), 101])))
        batches = [[] for _ in range(self.batch_count)]
        loads = np.zeros(self.batch_count, dtype=np.int64)
        for c in rng.permutation(len(self.concepts)):
            rows = rng.permutation(self.groups[self.concepts[int(c)]])
            # Random tie order is independent of method, subject, and montage.
            bins = np.lexsort((rng.random(self.batch_count), loads))[:len(rows)]
            for index, destination in zip(rows, bins):
                batches[int(destination)].append(int(index))
                loads[destination] += 1
        result = tuple(np.asarray(rng.permutation(batch), dtype=np.int64) for batch in batches)
        if any(not len(batch) or len(batch) > self.batch_size for batch in result):
            raise AssertionError("Invalid batch capacity")
        return result

    def __len__(self):
        return self.batch_count


def epoch_chunk(raw_data, samples):
    """1000 Hz [-200,1000), 201-point baseline, Fourier 1200→300, [50:300]."""
    raw_data, samples = np.asarray(raw_data), np.asarray(samples, dtype=np.int64)
    if raw_data.ndim != 2 or samples.ndim != 1 or not len(samples):
        raise ValueError("Expected raw [channel,time] and nonempty sample vector")
    indices = samples[:, None] + np.arange(-200, 1000, dtype=np.int64)[None, :]
    if indices.min() < 0 or indices.max() >= raw_data.shape[1]:
        raise IndexError("An EEG epoch crosses a BDF boundary")
    epochs = raw_data[:, indices].transpose(1, 0, 2).astype(np.float64, copy=False)
    epochs -= epochs[:, :, :201].mean(axis=2, keepdims=True)
    cropped = signal.resample(epochs, 300, axis=2)[:, :, 50:300]
    if cropped.shape[1:] != (raw_data.shape[0], N_TIMES) or not np.isfinite(cropped).all():
        raise FloatingPointError("Invalid/nonfinite epoched EEG")
    return cropped.astype(np.float32)


def auto_shrink_covariance_sum(epochs):
    """Native per-trial StandardScaler + LedoitWolf(auto), in float64.

    Channels have already been selected before calling this function.  Only
    native training trials may contribute to the session covariance.
    """
    # Copy before transposing: retain the native reduction strides, while
    # never centering the caller's array in place when it is already float64.
    x = np.array(epochs, dtype=np.float64, copy=True).transpose(0, 2, 1)
    if x.ndim != 3 or not len(x) or x.shape[1] < 2:
        raise ValueError("Expected nonempty [trials,channels,time] epochs")
    x -= x.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(np.square(x), axis=1))
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    standardized = x / safe_scale[:, None, :]
    n_samples, n_features = standardized.shape[1:]
    empirical = np.einsum("btc,btd->bcd", standardized, standardized, optimize=True) / n_samples
    empirical_trace = np.mean(np.square(standardized), axis=1)
    mu = empirical_trace.sum(axis=1) / n_features
    beta_prime = np.sum(np.square(np.square(standardized).sum(axis=2)), axis=1)
    delta_prime = np.sum(np.square(empirical), axis=(1, 2))
    beta = (beta_prime / n_samples - delta_prime) / (n_features * n_samples)
    delta = (delta_prime - 2.0 * mu * empirical_trace.sum(axis=1)
             + n_features * np.square(mu)) / n_features
    beta = np.minimum(beta, delta)
    shrinkage = np.divide(beta, delta, out=np.zeros_like(beta), where=delta != 0.0)
    shrunk = (1.0 - shrinkage[:, None, None]) * empirical
    diagonal = np.arange(n_features)
    shrunk[:, diagonal, diagonal] += shrinkage[:, None] * mu[:, None]
    shrunk *= safe_scale[:, :, None] * safe_scale[:, None, :]
    if not np.isfinite(shrunk).all():
        raise FloatingPointError("Nonfinite auto-shrink covariance")
    return shrunk.sum(axis=0, dtype=np.float64)


def inverse_sqrt(covariance):
    covariance = np.asarray(covariance, dtype=np.float64)
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    if values.min() <= 0.0 or not np.isfinite(values).all():
        raise FloatingPointError("MVNN covariance is not finite positive definite")
    result = (vectors * np.power(values, -0.5)[None, :]) @ vectors.T
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite MVNN inverse square root")
    return result


def test_group_map(test_events, n_images=TEST_COUNT):
    """Map [group,image,session] to the flat selected test-event record.

    The native RNG20200220 selection happens first.  Within each image and
    session, its selected 20 events are sorted by source file/TSV row.  A
    single PCG64(2024) stream permutes these lists, visiting images then
    sessions in ascending order.  Both montages use this exact same map.
    """
    grouped = defaultdict(list)
    for index, row in enumerate(test_events):
        grouped[(int(row["item_number"]), int(row["session"]))].append(index)
    expected = {(item, session) for item in range(1, n_images + 1) for session in range(1, 5)}
    if set(grouped) != expected:
        raise ValueError("Test image/session coverage is not canonical")
    rng = np.random.Generator(np.random.PCG64(2024))
    result = np.empty((20, n_images, 4), dtype=np.int64)
    for item in range(1, n_images + 1):
        for session in range(1, 5):
            rows = grouped[(item, session)]
            if len(rows) != 20:
                raise ValueError(f"Test item {item} session {session} must have 20 selected trials")
            rows.sort(key=lambda i: (test_events[i]["event_file"], test_events[i]["source_row"]))
            keys = [(test_events[i]["bdf_file"], test_events[i]["sample"]) for i in rows]
            if len(set(keys)) != 20:
                raise ValueError("Repeated BDF/sample inside a selected test image/session")
            result[:, item - 1, session - 1] = np.asarray(rows)[rng.permutation(20)]
    if not np.array_equal(np.sort(result.ravel()), np.arange(len(test_events))):
        raise AssertionError("Test groups must cover every selected event exactly once")
    return result


# Do not let pytest mistake the public helper for a test when imported.
test_group_map.__test__ = False


def verify_mean4_identity(mean4, mean80, *, chunk_rows=8):
    """Every selected 80-trial image is covered exactly once by 20 means."""
    if mean4.shape != (20, *mean80.shape):
        raise ValueError("Mean4/mean80 geometry mismatch")
    maximum = 0.0
    for start in range(0, len(mean80), chunk_rows):
        end = min(start + chunk_rows, len(mean80))
        observed = np.asarray(mean4[:, start:end], dtype=np.float64).mean(axis=0)
        reference = np.asarray(mean80[start:end], dtype=np.float64)
        maximum = max(maximum, float(np.max(np.abs(observed - reference))))
        if not np.isfinite(observed).all() or not np.allclose(observed, reference, atol=1e-6, rtol=1e-5):
            raise ValueError("Mean of the 20 mean4 groups does not equal native mean80")
    return {"passed": True, "atol": 1e-6, "rtol": 1e-5, "max_abs_diff": maximum}


def compare_waveforms(candidate, reference, *, chunk_rows=64):
    """Exhaustive array comparison, never a sample or shape-only validation."""
    if candidate.shape != reference.shape or candidate.dtype != np.float32 or reference.dtype != np.float32:
        raise ValueError("Native G63 cache geometry/dtype differs")
    maximum, difference_square, reference_square = 0.0, 0.0, 0.0
    for start in range(0, len(reference), chunk_rows):
        x = np.asarray(candidate[start:start + chunk_rows], dtype=np.float64)
        y = np.asarray(reference[start:start + chunk_rows], dtype=np.float64)
        delta = x - y
        maximum = max(maximum, float(np.max(np.abs(delta))))
        difference_square += float(np.square(delta).sum())
        reference_square += float(np.square(y).sum())
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(x, y, atol=1e-6, rtol=1e-5):
            raise ValueError(f"Native G63 waveform mismatch in rows {start}:{start + len(x)}")
    return {"passed": True, "compared_values": int(reference.size), "atol": 1e-6,
            "rtol": 1e-5, "max_abs_diff": maximum,
            "relative_l2_error": (math.sqrt(difference_square / reference_square) if reference_square
                                  else (0.0 if not difference_square else None))}


class PreparedData:
    """Read-only, receipt-bound subject arrays; visual targets live separately."""
    def __init__(self, root, subject, channels="G63", *, verify=True):
        if int(subject) not in range(1, 11) or channels not in MONTAGES:
            raise ValueError("Expected subject 1..10 and G63/G17")
        self.root, self.subject, self.channels = Path(root), int(subject), channels
        self.shared = self.root / "shared"
        self.subject_root = self.root / f"sub-{self.subject:02d}"
        self.receipt = read_json(self.subject_root / "receipt.json")
        if self.receipt.get("schema") != DATA_SCHEMA or self.receipt.get("subject") != self.subject:
            raise ValueError("Wrong/missing subject data receipt")
        shared_receipt = read_json(self.shared / "receipt.json")
        if sha(self.shared / "receipt.json") != self.receipt["shared_receipt_sha256"]:
            raise ValueError("Subject data refers to a different shared row/split binding")
        if verify:
            verify_tree(self.subject_root, self.receipt["artifacts"])
            verify_tree(self.shared, shared_receipt["artifacts"])
        self.image_ids = tuple(read_json(self.shared / "train_ids.json"))
        self.official_ids = tuple(read_json(self.shared / "official_ids.json"))
        self.concept_ids = np.load(self.shared / "concept_ids.npy", allow_pickle=False)
        self.split = read_json(self.shared / "split.json")
        if len(self.image_ids) != TRAIN_COUNT or len(self.official_ids) != TEST_COUNT:
            raise ValueError("Prepared image IDs are not canonical")
        if self.split != concept_split(self.concept_ids):
            raise ValueError("Prepared split differs from frozen RNG2024")

    def eeg(self, split="train"):
        names = {"train": "train_eeg.npy", "test_mean80": "test_mean80.npy", "test_mean4": "test_mean4.npy"}
        if split not in names:
            raise ValueError(split)
        shape = {"train": (TRAIN_COUNT, len(MONTAGES[self.channels]), N_TIMES),
                 "test_mean80": (TEST_COUNT, len(MONTAGES[self.channels]), N_TIMES),
                 "test_mean4": (20, TEST_COUNT, len(MONTAGES[self.channels]), N_TIMES)}[split]
        array = np.load(self.subject_root / self.channels / names[split], mmap_mode="r", allow_pickle=False)
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"Prepared {split} geometry/dtype differs: {array.shape}, {array.dtype}")
        return array

    def split_indices(self, split="fit"):
        if split not in ("fit", "validation", "reserve", "formal", "development_panel"):
            raise ValueError(split)
        return np.asarray(self.split[split], dtype=np.int64)
