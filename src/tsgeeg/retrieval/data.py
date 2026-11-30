"""Read-only canonical banks and image-complete, concept-distinct panels.

Array rows always follow the benchmark's metadata order.  Source identities,
visual fitting scope, and exact image IDs are part of the input binding.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .io import digest, file_hash
from tsgeeg.models.config import ModelConfig
from tsgeeg.models.grid import grid_for

BLOCKS = (6, 11, 16, 24, 32)
N_TRAIN_IMAGES = 16540
N_OFFICIAL_IMAGES = 200
N_CONCEPTS = 1654
N_TRAIN_CONCEPTS = 1324
N_VALIDATION_CONCEPTS = 165
IMAGES_PER_CONCEPT = 10
VISUAL_SCHEMA = "tsg-eeg-visual-v1"
CELL_VISUAL_SCHEMA = "tsg-eeg-cell-visual-v1"


@dataclass(frozen=True)
class Panel:
    indices: np.ndarray
    filler: np.ndarray


def concept_split(concepts):
    """Exactly the benchmark RNG2024 split, preserving canonical row order."""
    concepts = np.asarray(concepts, dtype=np.int64)
    canonical = np.asarray(list(dict.fromkeys(map(int, concepts))), dtype=np.int64)
    if len(concepts) != N_TRAIN_IMAGES or canonical.shape != (N_CONCEPTS,):
        raise ValueError("Expected 1654 concepts and 16540 canonical images")
    if any(np.count_nonzero(concepts == c) != IMAGES_PER_CONCEPT for c in canonical):
        raise ValueError("Every canonical concept must contain ten images")
    shuffled = np.random.default_rng(2024).permutation(canonical)
    train = shuffled[:N_TRAIN_CONCEPTS]
    validation = shuffled[N_TRAIN_CONCEPTS:N_TRAIN_CONCEPTS + N_VALIDATION_CONCEPTS]
    reserved = shuffled[N_TRAIN_CONCEPTS + N_VALIDATION_CONCEPTS:]
    indices = np.flatnonzero(np.isin(concepts, train))
    panels = tuple(np.asarray([np.flatnonzero(concepts == c)[q] for c in validation], dtype=np.int64)
                   for q in range(IMAGES_PER_CONCEPT))
    return indices, panels, reserved


class EpisodeSchedule:
    """200 distinct concepts per panel, each genuine image exactly once.

The epoch controls BOTH concept order and the image order inside each concept.
Thus each epoch regroups deterministic full retrieval panels without changing
which genuine images contribute; in-scope fillers also enter the NCE.
The same schedule is shared by all subjects; no subject IDs enter its RNG.
"""
    def __init__(self, image_ids, concept_ids, indices, seed, panel_size=200):
        self.image_ids = tuple(map(str, image_ids))
        self.concept_ids = np.asarray(concept_ids)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seed = int(seed)
        self.panel_size = int(panel_size)
        if self.seed < 0 or self.panel_size < 1 or len(self.indices) == 0:
            raise ValueError("Nonnegative seed and nonempty positive-size panels required")
        if len(self.concept_ids) != len(self.image_ids) or len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("Image/concept metadata must be aligned and unique")
        if len(np.unique(self.indices)) != len(self.indices) or self.indices.min() < 0 or self.indices.max() >= len(self.image_ids):
            raise ValueError("Fit indices must be unique valid image rows")
        self.groups = {}
        for i in self.indices:
            self.groups.setdefault(str(self.concept_ids[i]), []).append(int(i))
        self.concepts = tuple(sorted(self.groups))
        if len(self.concepts) < self.panel_size or any(len(v) != IMAGES_PER_CONCEPT for v in self.groups.values()):
            raise ValueError("Need at least panel_size concepts, each with ten images")
        for rows in self.groups.values():
            rows.sort(key=lambda i: self.image_ids[i])
        self.panel_count = math.ceil(len(self.indices) / self.panel_size)
        if self.panel_count < IMAGES_PER_CONCEPT:
            raise ValueError("Not enough panels to keep ten images of one concept separate")
        self._epoch = None
        self._base = None

    def _rng(self, epoch, panel, purpose):
        if int(epoch) < 0:
            raise ValueError("Epoch/context round must be nonnegative")
        return np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), int(panel), int(purpose)]))

    def _bases(self, epoch):
        if self._epoch != int(epoch):
            rng = self._rng(epoch, 0, 101)
            concepts = rng.permutation(len(self.concepts))
            base = [[] for _ in range(self.panel_count)]
            # Cyclic diagonal placement spreads every concept's ten different
            # images over ten different panels without overfilling any panel.
            for position, c in enumerate(concepts):
                rows = rng.permutation(self.groups[self.concepts[int(c)]])
                for j, index in enumerate(rows):
                    base[(position + j) % self.panel_count].append(int(index))
            if max(map(len, base)) > self.panel_size:
                raise ValueError("Diagonal panel schedule overflows requested panel size")
            self._base, self._epoch = base, int(epoch)
        return self._base

    def panel(self, epoch, panel):
        panel = int(panel)
        if not 0 <= panel < self.panel_count:
            raise IndexError("Panel index outside epoch")
        base = self._bases(epoch)[panel]
        used = {str(self.concept_ids[i]) for i in base}
        if len(used) != len(base):
            raise AssertionError("Repeated concept in genuine panel")
        rng = self._rng(epoch, panel, 202)
        available = [c for c in self.concepts if c not in used]
        count = self.panel_size - len(base)
        extra_concepts = rng.choice(available, count, replace=False)
        extra = [self.groups[str(c)][int(rng.integers(IMAGES_PER_CONCEPT))] for c in extra_concepts]
        indices = np.asarray(base + extra, dtype=np.int64)
        filler = np.arange(self.panel_size) >= len(base)
        order = rng.permutation(self.panel_size)
        return Panel(indices[order], filler[order])

    def panels(self, epoch):
        for index in range(self.panel_count):
            yield self.panel(epoch, index)

    def within(self, epoch, panel):
        return self.panel(epoch, panel)


def validate_visual_manifest(manifest, image_ids, concepts, *, development, grid_size=5, blocks=None):
    """Fail closed on fitting-ID drift even when bank dimensions still match."""
    blocks = tuple(BLOCKS if blocks is None else blocks)
    schema = manifest.get("schema_version")
    if schema == VISUAL_SCHEMA:
        if grid_size != 5 or blocks != BLOCKS:
            raise ValueError("Legacy five-level visual schema is only valid for grid 5")
    elif schema != CELL_VISUAL_SCHEMA or manifest.get("grid_size") != grid_size:
        raise ValueError("Wrong grid visual schema or grid identity")
    elif manifest.get("grid_identity") != grid_for(grid_size).identity:
        raise ValueError("Visual grid geometry or fixed PCA seeds differ")
    if tuple(manifest.get("blocks", ())) != blocks:
        raise ValueError("Wrong visual block order")
    if manifest.get("target_dim") != 256 or manifest.get("train_image_ids_sha256") != digest(list(image_ids)):
        raise ValueError("Visual bank image identities/target dimensions mismatch")
    if manifest.get("concept_ids_sha256") != digest(np.asarray(concepts).astype(int).tolist()):
        raise ValueError("Visual bank concept identity mismatch")
    fit, _, _ = concept_split(concepts)
    if not development:
        fit = np.arange(len(image_ids))
    scope = "development" if development else "refit"
    record = manifest.get("scopes", {}).get(scope, {})
    expected = [image_ids[int(i)] for i in fit]
    if record.get("fit_image_count") != len(expected) or record.get("fit_image_ids_sha256") != digest(expected):
        raise ValueError(f"{scope} PCA fitting IDs differ from the exact training split")
    return record


class CanonicalBanks:
    def __init__(self, benchmark_root, visual_root, task, provenance_cache=None):
        self.root = Path(benchmark_root).resolve()
        self.visual_root = Path(visual_root).resolve()
        self.task = task
        self.model_config = ModelConfig.from_value(task.get("model_config", {"grid_size": task.get("grid_size", 5)}))
        self.grid_size = self.model_config.grid_size
        self.blocks = tuple(self.model_config.clip_layers)
        if "grid_size" in task and task["grid_size"] != self.grid_size:
            raise ValueError("Task grid identity differs from model configuration")
        if "grid_spec" in task and task["grid_spec"] != grid_for(self.grid_size).identity:
            raise ValueError("Task grid specification differs from model configuration")
        if not (self.visual_root / "manifest.json").is_file():
            self.visual_root = self.visual_root / f"grid-{self.grid_size}"
        self.sources = tuple(map(int, task["source_subjects"]))
        if not self.sources or len(set(self.sources)) != len(self.sources) or not set(self.sources) <= set(range(1, 11)):
            raise ValueError("Source subjects must be unique members of 1..10")
        if task["data_scope"] not in {"development", "refit", "official", "formal"}:
            raise ValueError("Unknown data scope")
        self.development = task["data_scope"] == "development"
        self.hashes, self.cache = {}, provenance_cache
        self.train, self.official = {}, {}
        self.image_ids = self.concepts = self.channels = None
        for subject in sorted(set(self.sources) | set(map(int, task.get("development_subjects", [])))):
            self._load_training(subject)
        self.manifest = json.loads((self.visual_root / "manifest.json").read_text())
        self.scope_record = validate_visual_manifest(self.manifest, self.image_ids, self.concepts,
            development=self.development, grid_size=self.grid_size, blocks=self.blocks)
        self._bind(self.visual_root / "manifest.json")
        filename = "development.npy" if self.development else "train.npy"
        self.visual = self._array(self.visual_root / filename, (N_TRAIN_IMAGES, len(self.blocks), 256))
        self._check_visual_hash(filename)
        pca_name = self.scope_record.get("pca_file")
        if not pca_name or Path(pca_name).name != pca_name or self._bind(self.visual_root / pca_name) != self.scope_record["pca_sha256"]:
            raise ValueError("PCA artifact SHA mismatch")
        ids_path = self.visual_root / "train_ids.txt"
        if tuple(ids_path.read_text().splitlines()) != self.image_ids:
            raise ValueError("Visual/EEG training image order mismatch")
        self._bind(ids_path)
        dev, self.validation_panels, self.reserved = concept_split(self.concepts)
        self.fit_indices = dev if self.development else np.arange(N_TRAIN_IMAGES)
        self.schedule = EpisodeSchedule(self.image_ids, self.concepts, self.fit_indices, task["seed"])
        self.official_visual = self.official_ids = None

    def _bind(self, path):
        # Keep the configured namespace for read-only input symlinks; file_hash
        # separately binds the resolved inode and content.
        path = Path(path).absolute()
        if path.is_relative_to(self.visual_root):
            key = "visual/" + str(path.relative_to(self.visual_root))
        else:
            key = "benchmark/" + str(path.relative_to(self.root))
        self.hashes[key] = file_hash(path, self.cache)
        return self.hashes[key]

    def _check_visual_hash(self, filename):
        expected = self.manifest.get("files", {}).get(filename)
        if not expected or self._bind(self.visual_root / filename) != expected:
            raise ValueError(f"Visual file SHA mismatch: {filename}")

    def _array(self, path, shape):
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(f"Invalid bank {path}: {value.shape}, {value.dtype}")
        self._bind(path)
        return value

    def _load_training(self, subject):
        if subject not in range(1, 11):
            raise ValueError("Invalid subject")
        root = self.root / "data/processed" / f"sub-{subject:02d}"
        meta = root / "train_items.tsv"
        with meta.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        ids = tuple(r["image_id"] for r in rows)
        concepts = np.asarray([int(r["concept_id"]) for r in rows])
        channels = tuple((root / "channels.txt").read_text().splitlines())
        if len(ids) != N_TRAIN_IMAGES or len(set(ids)) != N_TRAIN_IMAGES or len(channels) != 63:
            raise ValueError("Invalid canonical EEG metadata")
        if self.image_ids is None:
            self.image_ids, self.concepts, self.channels = ids, concepts, channels
        elif ids != self.image_ids or not np.array_equal(concepts, self.concepts) or channels != self.channels:
            raise ValueError("Across-subject image/concept/channel alignment mismatch")
        self.train[subject] = self._array(root / "train_eeg.npy", (N_TRAIN_IMAGES, 63, 250))
        self._bind(meta)
        self._bind(root / "channels.txt")

    def open_official(self, subject):
        subject = int(subject)
        if self.development:
            raise PermissionError("Development tasks cannot open official EEG")
        allowed = {int(r["evaluation_subject"]) for r in self.task.get("selector_routes", [])
                   if r.get("selection_scope") == "official"}
        if subject not in allowed:
            raise PermissionError("Official subject is outside explicit task routes")
        root = self.root / "data/processed" / f"sub-{subject:02d}"
        meta = root / "official_items.tsv"
        with meta.open() as stream:
            ids = tuple(r["image_id"] for r in csv.DictReader(stream, delimiter="\t"))
        if self.official_visual is None:
            self.official_visual = self._array(self.visual_root / "official.npy", (N_OFFICIAL_IMAGES, len(self.blocks), 256))
            self._check_visual_hash("official.npy")
            ids_path = self.visual_root / "official_ids.txt"
            self.official_ids = tuple(ids_path.read_text().splitlines())
            self._bind(ids_path)
            if self.manifest.get("official_image_ids_sha256") != digest(list(self.official_ids)):
                raise ValueError("Official image identity SHA mismatch")
            if self.manifest.get("official_pca_sha256") != self.manifest["scopes"]["refit"]["pca_sha256"]:
                raise ValueError("Official visual bank was not transformed with exact refit PCA")
        if ids != self.official_ids:
            raise ValueError("Official EEG/visual alignment mismatch")
        if subject not in self.official:
            self.official[subject] = self._array(root / "official_eeg.npy", (N_OFFICIAL_IMAGES, 63, 250))
            self._bind(meta)
        return self.official[subject], self.official_visual

    def eeg(self, subjects, indices, device):
        subjects = tuple(map(int, subjects))
        if not subjects or len(set(subjects)) != len(subjects) or not set(subjects) <= set(self.train):
            raise PermissionError("Subjects not loaded in task scope or repeated")
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or len(indices) == 0 or indices.min() < 0 or indices.max() >= N_TRAIN_IMAGES:
            raise ValueError("Invalid EEG image indices")
        array = np.concatenate([np.asarray(self.train[s][indices]) for s in subjects], axis=0)
        tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError("Non-finite EEG")
        return tensor

    def batch(self, subjects, indices, device):
        indices = np.asarray(indices, dtype=np.int64)
        visual = torch.tensor(np.asarray(self.visual[indices]), device=device)
        if not bool(torch.isfinite(visual).all()):
            raise FloatingPointError("Non-finite visual targets")
        return {"eeg": self.eeg(subjects, indices, device), "visual": visual,
                "targets": torch.arange(len(indices), device=device).repeat(len(subjects))}

    def binding(self):
        return {"input_sha256": dict(sorted(self.hashes.items())), "data_scope": self.task["data_scope"],
                "fit_indices_sha256": digest(self.fit_indices.tolist()), "source_subjects": list(self.sources),
                "grid_size": self.grid_size, "grid_spec": grid_for(self.grid_size).identity,
                "visual_blocks": list(self.blocks),
                "window_slices": [list(v) for v in self.model_config.window_slices],
                "cell_count": self.model_config.cell_count, "pca_sha256": self.scope_record["pca_sha256"],
                "mvnn": "per_subject_training_eeg_calibration", "development_way": 165,
                "formal_way": 200, "train_mean": 4, "official_mean": 80}
