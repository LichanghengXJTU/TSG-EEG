import copy

import numpy as np
import pytest

from tsgeeg.retrieval.data import (BLOCKS, VISUAL_SCHEMA, CanonicalBanks, EpisodeSchedule,
                            concept_split, validate_visual_manifest)
from tsgeeg.retrieval.io import digest
from tsgeeg.models.grid import grid_for
from tsgeeg.retrieval.data import CELL_VISUAL_SCHEMA


def metadata():
    concepts = np.repeat(np.arange(1654), 10)
    ids = tuple(f"concept-{c:04d}-image-{i:02d}" for c in range(1654) for i in range(10))
    return ids, concepts


def test_exact_benchmark_split_and_complete_contexts():
    ids, concepts = metadata()
    fit, validation, reserved = concept_split(concepts)
    expected = np.random.default_rng(2024).permutation(np.arange(1654))
    assert set(concepts[fit]) == set(expected[:1324])
    assert all(np.array_equal(concepts[p], expected[1324:1489]) for p in validation)
    assert np.array_equal(reserved, expected[1489:])
    schedule = EpisodeSchedule(ids, concepts, fit, seed=2025)
    assert schedule.panel_count == 67
    signatures = []
    for context in range(4):
        panels = list(schedule.panels(context))
        genuine = np.concatenate([p.indices[~p.filler] for p in panels])
        assert np.array_equal(np.sort(genuine), fit)
        assert sum(p.filler.sum() for p in panels) == 160
        assert all(len(p.indices) == len(set(concepts[p.indices])) == 200 for p in panels)
        repeated = list(EpisodeSchedule(ids, concepts, fit, seed=2025).panels(context))
        assert all(np.array_equal(a.indices, b.indices) and np.array_equal(a.filler, b.filler)
                   for a, b in zip(panels, repeated))
        signatures.append(digest([p.indices.tolist() for p in panels]))
    assert len(set(signatures)) == 4


def test_refit_panels_and_no_filler_training_records():
    ids, concepts = metadata()
    schedule = EpisodeSchedule(ids, concepts, np.arange(len(ids)), seed=2025)
    panels = list(schedule.panels(2))
    assert len(panels) == 83
    assert sum(int(p.filler.sum()) for p in panels) == 60
    real = np.concatenate([p.indices[~p.filler] for p in panels])
    assert len(np.unique(real)) == len(ids) == len(real)
    assert [len(np.arange(len(ids))[i:i + 200]) for i in range(0, len(ids), 200)][-1] == 140
    fit, _, _ = concept_split(concepts)
    assert len(fit[-(len(fit) % 200):]) == 40


def test_manifest_rejects_same_size_wrong_pca_fit_ids():
    ids, concepts = metadata()
    fit, val, _ = concept_split(concepts)
    manifest = {"schema_version": VISUAL_SCHEMA, "blocks": list(BLOCKS), "target_dim": 256,
                "train_image_ids_sha256": digest(list(ids)), "concept_ids_sha256": digest(concepts.tolist()),
                "scopes": {"development": {"fit_image_count": len(fit),
                    "fit_image_ids_sha256": digest([ids[i] for i in fit])},
                    "refit": {"fit_image_count": len(ids), "fit_image_ids_sha256": digest(list(ids))}}}
    validate_visual_manifest(manifest, ids, concepts, development=True)
    validate_visual_manifest(manifest, ids, concepts, development=False)
    altered = copy.deepcopy(manifest)
    wrong = fit.copy(); wrong[0] = val[0][0]
    altered["scopes"]["development"]["fit_image_ids_sha256"] = digest([ids[i] for i in wrong])
    with pytest.raises(ValueError, match="fitting IDs"):
        validate_visual_manifest(altered, ids, concepts, development=True)
    altered = copy.deepcopy(manifest); altered["blocks"] = list(reversed(BLOCKS))
    with pytest.raises(ValueError, match="block order"):
        validate_visual_manifest(altered, ids, concepts, development=True)


def test_official_access_and_unloaded_subject_fail_before_io():
    banks = CanonicalBanks.__new__(CanonicalBanks)
    banks.development = True
    with pytest.raises(PermissionError, match="Development"):
        banks.open_official(1)
    banks.development = False
    banks.task = {"selector_routes": [{"evaluation_subject": 2, "selection_scope": "official"}]}
    with pytest.raises(PermissionError, match="routes"):
        banks.open_official(1)
    banks.train = {1: None}
    with pytest.raises(PermissionError, match="scope"):
        banks.eeg([2], [0], "cpu")


def test_binding_preserves_readonly_symlink_namespace(tmp_path):
    outside = tmp_path / "original"; outside.mkdir(); (outside / "bank").write_bytes(b"input")
    root = tmp_path / "benchmark"; root.mkdir(); (root / "data").symlink_to(outside, target_is_directory=True)
    banks = CanonicalBanks.__new__(CanonicalBanks)
    banks.root, banks.visual_root, banks.cache, banks.hashes = root, tmp_path / "visual", None, {}
    banks._bind(root / "data/bank")
    assert "benchmark/data/bank" in banks.hashes


def test_grid_manifest_requires_exact_grid_and_reference_is_five_only():
    ids, concepts = metadata()
    fit, _, _ = concept_split(concepts)
    manifest = {"schema_version": CELL_VISUAL_SCHEMA, "grid_size": 3,
                "grid_identity": grid_for(3).identity,
                "blocks": list(grid_for(3).clip_layers), "target_dim": 256,
                "train_image_ids_sha256": digest(list(ids)), "concept_ids_sha256": digest(concepts.tolist()),
                "scopes": {"development": {"fit_image_count": len(fit),
                    "fit_image_ids_sha256": digest([ids[i] for i in fit])}}}
    validate_visual_manifest(manifest, ids, concepts, development=True, grid_size=3, blocks=grid_for(3).clip_layers)
    with pytest.raises(ValueError, match="grid identity"):
        validate_visual_manifest(manifest, ids, concepts, development=True, grid_size=4, blocks=grid_for(4).clip_layers)
    manifest["schema_version"] = VISUAL_SCHEMA
    with pytest.raises(ValueError, match="only valid for grid 5"):
        validate_visual_manifest(manifest, ids, concepts, development=True, grid_size=3, blocks=grid_for(3).clip_layers)
