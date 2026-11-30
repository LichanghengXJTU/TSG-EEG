from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import numpy as np
Subject = int
Protocol = Literal["within", "calibrated_loso"]
SUBJECTS: tuple[Subject, ...] = tuple(range(1, 11))

FORMAL_SEEDS: tuple[int, ...] = (2025, 2026, 2027, 2028, 2029)

TUNING_SEED = 2024

PREPROCESSING_SEED = 20200220

PROTOCOLS: tuple[Protocol, ...] = ("within", "calibrated_loso")

N_TRAIN_IMAGES = 16_540

N_OFFICIAL_IMAGES = 200

N_CHANNELS = 63

N_TIMES = 250

N_CONCEPTS = 1_654

IMAGES_PER_CONCEPT = 10

TRAIN_CONCEPTS = 1_324

VALIDATION_CONCEPTS = 165

CHANNELS_63: tuple[str, ...] = (
    "Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3",
    "F1", "F2", "F4", "F6", "F8", "FT9", "FT7", "FC5", "FC3", "FC1",
    "FCz", "FC2", "FC4", "FC6", "FT8", "FT10", "T7", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "T8", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPz", "CP2", "CP4", "CP6", "TP8", "TP10", "P7", "P5", "P3", "P1",
    "Pz", "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
)

CHANNELS_17: tuple[str, ...] = (
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
)

G17_INDICES = tuple(CHANNELS_63.index(name) for name in CHANNELS_17)

@dataclass(frozen=True)
class ConceptSplit:
    train: np.ndarray
    validation: np.ndarray
    reserved: np.ndarray

def frozen_concept_split(concept_ids: np.ndarray | list[int] | tuple[int, ...]) -> ConceptSplit:
    canonical = np.asarray(concept_ids, dtype=np.int64)
    if canonical.shape != (N_CONCEPTS,) or len(np.unique(canonical)) != N_CONCEPTS:
        raise ValueError(f"Expected {N_CONCEPTS} unique canonical concepts, got {canonical.shape}")
    shuffled = np.random.default_rng(TUNING_SEED).permutation(canonical)
    train = shuffled[:TRAIN_CONCEPTS]
    validation = shuffled[TRAIN_CONCEPTS : TRAIN_CONCEPTS + VALIDATION_CONCEPTS]
    reserved = shuffled[TRAIN_CONCEPTS + VALIDATION_CONCEPTS :]
    if set(train) & set(validation) or set(train) & set(reserved) or set(validation) & set(reserved):
        raise AssertionError("Concept split overlap")
    return ConceptSplit(train=train, validation=validation, reserved=reserved)

def validation_panel_indices(
    image_concept_ids: np.ndarray | list[int] | tuple[int, ...],
    validation_concepts: np.ndarray | list[int] | tuple[int, ...],
) -> tuple[np.ndarray, ...]:
    """Map each validation concept's q-th canonical image to its real row."""

    image_concepts = np.asarray(image_concept_ids, dtype=np.int64)
    validation = np.asarray(validation_concepts, dtype=np.int64)
    if image_concepts.shape != (N_TRAIN_IMAGES,):
        raise ValueError(
            f"Expected {N_TRAIN_IMAGES} per-image concept IDs, got {image_concepts.shape}"
        )
    positions = {
        int(concept): np.flatnonzero(image_concepts == concept)
        for concept in np.unique(image_concepts)
    }
    if len(positions) != N_CONCEPTS or any(
        rows.shape != (IMAGES_PER_CONCEPT,) for rows in positions.values()
    ):
        raise ValueError("Canonical training bank must contain 1,654 concepts with 10 images each")
    if set(map(int, validation)) - set(positions):
        raise ValueError("Validation split contains a concept absent from the image bank")
    return tuple(
        np.asarray([positions[int(concept)][panel] for concept in validation], dtype=np.int64)
        for panel in range(IMAGES_PER_CONCEPT)
    )

def source_subjects(target_subject: int) -> tuple[int, ...]:
    if target_subject not in SUBJECTS:
        raise ValueError(target_subject)
    return tuple(subject for subject in SUBJECTS if subject != target_subject)

def select_channels(eeg: np.ndarray, channels: int) -> np.ndarray:
    if eeg.ndim != 3 or eeg.shape[1:] != (N_CHANNELS, N_TIMES):
        raise ValueError(f"Expected EEG [N,{N_CHANNELS},{N_TIMES}], got {eeg.shape}")
    if channels == 63:
        return eeg
    if channels == 17:
        return eeg[:, G17_INDICES, :]
    raise ValueError(channels)

@dataclass(frozen=True)
class Paths:
    root: Path
    asset_root: Path | None = None
    @classmethod
    def resolve(cls, value, asset_root=None):
        return cls(Path(value).expanduser().resolve(), None if asset_root is None else Path(asset_root).expanduser().resolve())
    @property
    def raw(self): return self.root / "data/raw/nm000232"
    @property
    def processed(self): return self.root / "data/processed"
    @property
    def visuals(self): return self.root / "data/visual"
    @property
    def assets(self): return self.asset_root or self.root / "assets"

@dataclass(frozen=True)
class MethodRow:
    row_id: str
    family: str
    channels: int
    visual_key: str
    precision: str

METHOD_ROWS = (
    MethodRow("hive_paper_rn50_b32_vae_g17", "hive", 17, "hive_paper", "bf16"),
    MethodRow("hive_release_synclr_b32_vae_g17", "hive", 17, "hive_release", "bf16"),
    MethodRow("vieeg_paper_birefnet_h14_g63", "vieeg", 63, "vieeg_paper", "fp32"),
    MethodRow("vieeg_release_birefnet_h14_g63", "vieeg", 63, "vieeg_release", "fp32"),
)
ROW_BY_ID = {row.row_id: row for row in METHOD_ROWS}
ROW_IDS = tuple(ROW_BY_ID)
SELECTORS = ("strict_within", "strict_loso", "nb_intra", "nb_inter", "eegit_intra", "eegit_leak")

def row_spec(row_id):
    if row_id not in ROW_BY_ID: raise ValueError(f"Unknown baseline: {row_id}")
    return ROW_BY_ID[row_id]

def base_protocol(selector):
    if selector not in SELECTORS: raise ValueError(f"Unknown selector: {selector}")
    return "within" if selector in {"strict_within", "nb_intra", "eegit_intra"} else "calibrated_loso"

def maximum_epoch(row_id, selector):
    row = row_spec(row_id)
    if row.family == "hive": return 25
    return 40 if row_id == "vieeg_paper_birefnet_h14_g63" and base_protocol(selector) == "calibrated_loso" else 80
