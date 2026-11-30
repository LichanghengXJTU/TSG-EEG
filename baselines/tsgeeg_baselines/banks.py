from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contract import CHANNELS_63, N_CHANNELS, N_OFFICIAL_IMAGES, N_TIMES, N_TRAIN_IMAGES, Paths


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path: Path, rows: list[dict[str, object]], fieldnames: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class EEGBank:
    train_eeg: np.ndarray
    official_eeg: np.ndarray
    train_image_ids: tuple[str, ...]
    official_image_ids: tuple[str, ...]
    train_concept_ids: np.ndarray
    official_concept_ids: np.ndarray
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class EEGTrainingBank:
    eeg: np.ndarray
    image_ids: tuple[str, ...]
    concept_ids: np.ndarray
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class EEGOfficialBank:
    eeg: np.ndarray
    image_ids: tuple[str, ...]
    concept_ids: np.ndarray
    channel_names: tuple[str, ...]


def load_eeg_training(paths: Paths, subject: int, mmap_mode: str | None = "r") -> EEGTrainingBank:
    root = paths.processed / f"sub-{subject:02d}"
    eeg = np.load(root / "train_eeg.npy", mmap_mode=mmap_mode, allow_pickle=False)
    if eeg.dtype != np.float32 or not np.isfinite(eeg).all():
        raise ValueError("Training EEG must be finite float32")
    rows = read_rows(root / "train_items.tsv")
    channel_names = tuple((root / "channels.txt").read_text(encoding="utf-8").splitlines())
    if eeg.shape != (N_TRAIN_IMAGES, N_CHANNELS, N_TIMES):
        raise ValueError(f"sub-{subject:02d} train shape {eeg.shape}")
    image_ids = tuple(row["image_id"] for row in rows)
    if len(image_ids) != N_TRAIN_IMAGES or len(set(image_ids)) != N_TRAIN_IMAGES:
        raise ValueError(f"sub-{subject:02d} invalid train image IDs")
    if channel_names != CHANNELS_63:
        raise ValueError(f"Expected {N_CHANNELS} channels, got {len(channel_names)}")
    return EEGTrainingBank(
        eeg=eeg,
        image_ids=image_ids,
        concept_ids=np.asarray([int(row["concept_id"]) for row in rows], dtype=np.int64),
        channel_names=channel_names,
    )


def load_eeg_official(paths: Paths, subject: int, mmap_mode: str | None = "r") -> EEGOfficialBank:
    root = paths.processed / f"sub-{subject:02d}"
    eeg = np.load(root / "official_eeg.npy", mmap_mode=mmap_mode, allow_pickle=False)
    if eeg.dtype != np.float32 or not np.isfinite(eeg).all():
        raise ValueError("Official EEG must be finite float32")
    rows = read_rows(root / "official_items.tsv")
    channel_names = tuple((root / "channels.txt").read_text(encoding="utf-8").splitlines())
    if eeg.shape != (N_OFFICIAL_IMAGES, N_CHANNELS, N_TIMES):
        raise ValueError(f"sub-{subject:02d} official shape {eeg.shape}")
    image_ids = tuple(row["image_id"] for row in rows)
    if len(image_ids) != N_OFFICIAL_IMAGES or len(set(image_ids)) != N_OFFICIAL_IMAGES:
        raise ValueError(f"sub-{subject:02d} invalid official image IDs")
    if channel_names != CHANNELS_63:
        raise ValueError(f"Expected {N_CHANNELS} channels, got {len(channel_names)}")
    return EEGOfficialBank(
        eeg=eeg,
        image_ids=image_ids,
        concept_ids=np.asarray([int(row["concept_id"]) for row in rows], dtype=np.int64),
        channel_names=channel_names,
    )


def load_eeg_bank(paths: Paths, subject: int, mmap_mode: str | None = "r") -> EEGBank:
    root = paths.processed / f"sub-{subject:02d}"
    train = np.load(root / "train_eeg.npy", mmap_mode=mmap_mode)
    official = np.load(root / "official_eeg.npy", mmap_mode=mmap_mode)
    train_rows = read_rows(root / "train_items.tsv")
    official_rows = read_rows(root / "official_items.tsv")
    channel_names = tuple((root / "channels.txt").read_text(encoding="utf-8").splitlines())
    if train.shape != (N_TRAIN_IMAGES, N_CHANNELS, N_TIMES):
        raise ValueError(f"sub-{subject:02d} train shape {train.shape}")
    if official.shape != (N_OFFICIAL_IMAGES, N_CHANNELS, N_TIMES):
        raise ValueError(f"sub-{subject:02d} official shape {official.shape}")
    if len(train_rows) != N_TRAIN_IMAGES or len(official_rows) != N_OFFICIAL_IMAGES:
        raise ValueError(f"sub-{subject:02d} metadata row count mismatch")
    if len(set(row["image_id"] for row in train_rows)) != N_TRAIN_IMAGES:
        raise ValueError("Duplicate train image IDs")
    if len(set(row["image_id"] for row in official_rows)) != N_OFFICIAL_IMAGES:
        raise ValueError("Duplicate official image IDs")
    if channel_names != CHANNELS_63:
        raise ValueError(f"Expected {N_CHANNELS} channels, got {len(channel_names)}")
    return EEGBank(
        train_eeg=train,
        official_eeg=official,
        train_image_ids=tuple(row["image_id"] for row in train_rows),
        official_image_ids=tuple(row["image_id"] for row in official_rows),
        train_concept_ids=np.asarray([int(row["concept_id"]) for row in train_rows], dtype=np.int64),
        official_concept_ids=np.asarray([int(row["concept_id"]) for row in official_rows], dtype=np.int64),
        channel_names=channel_names,
    )


@dataclass(frozen=True)
class VisualBank:
    train: np.ndarray
    official: np.ndarray
    train_image_ids: tuple[str, ...]
    official_image_ids: tuple[str, ...]


@dataclass(frozen=True)
class VisualTrainingBank:
    features: np.ndarray
    image_ids: tuple[str, ...]


@dataclass(frozen=True)
class VisualOfficialBank:
    features: np.ndarray
    image_ids: tuple[str, ...]


def load_visual_training(paths: Paths, key: str, mmap_mode: str | None = "r", *, development: bool = False) -> VisualTrainingBank:
    root = paths.visuals / key
    filename = "development.npy" if development else "train.npy"
    features = np.load(root / filename, mmap_mode=mmap_mode)
    image_ids = tuple((root / "train_ids.txt").read_text(encoding="utf-8").splitlines())
    if features.shape[0] != N_TRAIN_IMAGES or len(image_ids) != N_TRAIN_IMAGES:
        raise ValueError(f"Visual training bank {key} has invalid dimensions")
    if not np.isfinite(features).all():
        raise FloatingPointError(f"Visual training bank {key} contains non-finite values")
    return VisualTrainingBank(features=features, image_ids=image_ids)


def load_visual_official(paths: Paths, key: str, mmap_mode: str | None = "r") -> VisualOfficialBank:
    root = paths.visuals / key
    features = np.load(root / "official.npy", mmap_mode=mmap_mode)
    image_ids = tuple((root / "official_ids.txt").read_text(encoding="utf-8").splitlines())
    if features.shape[0] != N_OFFICIAL_IMAGES or len(image_ids) != N_OFFICIAL_IMAGES:
        raise ValueError(f"Visual official bank {key} has invalid dimensions")
    if not np.isfinite(features).all():
        raise FloatingPointError(f"Visual official bank {key} contains non-finite values")
    return VisualOfficialBank(features=features, image_ids=image_ids)


def load_visual_bank(paths: Paths, key: str, mmap_mode: str | None = "r") -> VisualBank:
    root = paths.visuals / key
    train = np.load(root / "train.npy", mmap_mode=mmap_mode)
    official = np.load(root / "official.npy", mmap_mode=mmap_mode)
    train_ids = tuple((root / "train_ids.txt").read_text(encoding="utf-8").splitlines())
    official_ids = tuple((root / "official_ids.txt").read_text(encoding="utf-8").splitlines())
    if train.shape[0] != N_TRAIN_IMAGES or official.shape[0] != N_OFFICIAL_IMAGES:
        raise ValueError(f"Visual bank {key} has invalid leading dimensions {train.shape}, {official.shape}")
    if len(train_ids) != N_TRAIN_IMAGES or len(official_ids) != N_OFFICIAL_IMAGES:
        raise ValueError(f"Visual bank {key} ID count mismatch")
    if not np.isfinite(train).all() or not np.isfinite(official).all():
        raise FloatingPointError(f"Visual bank {key} contains non-finite values")
    return VisualBank(train=train, official=official, train_image_ids=train_ids, official_image_ids=official_ids)


def assert_eeg_visual_alignment(eeg: EEGBank, visual: VisualBank) -> None:
    if eeg.train_image_ids != visual.train_image_ids:
        raise ValueError("Train EEG/visual image ID order mismatch")
    if eeg.official_image_ids != visual.official_image_ids:
        raise ValueError("Official EEG/visual image ID order mismatch")
