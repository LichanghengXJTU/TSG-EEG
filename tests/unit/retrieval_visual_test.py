import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tsgeeg.retrieval import data, visual, visual_bank
from tsgeeg.retrieval.io import digest, file_hash
from tsgeeg.models.grid import BLOCK_PCA_SEEDS, GRID_SIZES, grid_for


def test_real_intermediate_blocks_and_cls_exclusion():
    class Add(torch.nn.Module):
        def forward(self, value):
            return value + 1
    class Tower:
        transformer = SimpleNamespace(resblocks=[Add() for _ in range(32)], batch_first=True)
        def _embeds(self, pixels):
            result = torch.zeros(len(pixels), 257, 4)
            result[:, 0] = 100000
            return result
    output = visual.extract_tower_blocks(Tower(), torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 5, 64)
    for i, block in enumerate(data.BLOCKS):
        torch.testing.assert_close(output[:, i], torch.full((2, 64), float(block)))


def test_pool_flatten_order_is_spatial_then_hidden():
    tokens = torch.arange(257 * 3, dtype=torch.float32).reshape(1, 257, 3)
    got = visual.pool_patch_tokens(tokens, hidden_size=3).reshape(4, 4, 3)
    grid = tokens[0, 1:].reshape(16, 16, 3)
    for y in range(4):
        for x in range(4):
            torch.testing.assert_close(got[y, x], grid[y*4:y*4+4, x*4:x*4+4].mean((0, 1)))


def test_pca_is_deterministic_and_transform_uses_frozen_statistics():
    rng = np.random.default_rng(19)
    fit = rng.normal(size=(30, 12))
    test = rng.normal(size=(4, 12)) + 5
    a = visual.fit_pca_level(fit, output_dim=5, seed=7)
    b = visual.fit_pca_level(fit.copy(), output_dim=5, seed=7)
    for first, second in zip(a, b):
        np.testing.assert_array_equal(first, second)
    transformed = visual.transform_pca_level(test, a[0], a[1], chunk_rows=2)
    direct = (test - fit.mean(0)) @ a[1].T
    direct /= np.linalg.norm(direct, axis=1, keepdims=True)
    np.testing.assert_allclose(transformed, direct, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1, atol=1e-7)
    with pytest.raises(ValueError, match="zero-norm"):
        visual.transform_pca_level(a[0][None], a[0], a[1])


def small_scope(monkeypatch):
    monkeypatch.setattr(data, "N_TRAIN_IMAGES", 40)
    monkeypatch.setattr(data, "N_CONCEPTS", 4)
    monkeypatch.setattr(data, "N_TRAIN_CONCEPTS", 2)
    monkeypatch.setattr(data, "N_VALIDATION_CONCEPTS", 1)
    monkeypatch.setattr(visual, "N_TRAIN_IMAGES", 40)
    monkeypatch.setattr(visual, "BLOCKS", (1, 2))
    monkeypatch.setattr(visual, "TARGET_DIM", 3)
    ids = tuple(f"c{c}-i{i}" for c in range(4) for i in range(10))
    return ids, np.repeat(np.arange(4), 10)


def test_development_pca_never_fits_validation_or_reserved(monkeypatch, tmp_path):
    ids, concepts = small_scope(monkeypatch)
    raw = np.random.default_rng(3).normal(size=(40, 2, 8)).astype(np.float32)
    fit, _, _ = data.concept_split(concepts)
    inventory = {"image_ids": ids, "concept_ids": concepts}
    first = tmp_path / "first"; first.mkdir()
    record = visual.build_scope(raw, inventory, first, "development", raw_sha256="original")
    assert record["fit_image_count"] == 20
    assert record["fit_image_ids_sha256"] == digest([ids[i] for i in fit])
    changed = raw.copy(); changed[np.setdiff1d(np.arange(40), fit)] += 100
    second = tmp_path / "second"; second.mkdir()
    visual.build_scope(changed, inventory, second, "development", raw_sha256="changed")
    with np.load(first / "pca_development.npz") as a, np.load(second / "pca_development.npz") as b:
        np.testing.assert_array_equal(a["means"], b["means"])
        np.testing.assert_array_equal(a["components"], b["components"])
        assert tuple(a["fit_image_ids"]) == tuple(ids[i] for i in fit)
    np.testing.assert_array_equal(np.load(first / "development.npy")[fit], np.load(second / "development.npy")[fit])


def test_rgb_inventory_exact_ids_and_content_hashes(monkeypatch, tmp_path):
    ids, concepts = small_scope(monkeypatch)
    meta = tmp_path / "data/processed/sub-01"; meta.mkdir(parents=True)
    stimuli = tmp_path / "data/raw/nm000232/stimuli/training_images"; stimuli.mkdir(parents=True)
    with (meta / "train_items.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "concept_id", "image_path"], delimiter="\t")
        writer.writeheader()
        for image_id, concept in zip(ids, concepts):
            Image.new("RGB", (4, 4), (int(concept), 0, 0)).save(stimuli / f"{image_id}.jpg")
            writer.writerow({"image_id": image_id, "concept_id": int(concept), "image_path": f"training_images/{image_id}.jpg"})
    inventory = visual.image_inventory(tmp_path)
    assert inventory["image_ids"] == ids
    assert all(len(row["sha256"]) == 64 for row in inventory["images"])
    Image.new("RGB", (4, 4)).save(stimuli / "unexpected.jpg")
    with pytest.raises(ValueError, match="one-to-one"):
        visual.image_inventory(tmp_path)


def test_raw_extraction_resumes_only_committed_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(visual, "BLOCKS", (1, 2))
    monkeypatch.setattr(visual, "RAW_DIM", 3)
    inventory = {"paths": list(range(5)), "image_ids": list("abcde"),
                 "image_inventory_sha256": "five-exact-images"}
    monkeypatch.setattr(visual, "_image_batch", lambda paths, preprocess, device: paths)
    calls = []
    def interrupted_forward(tower, paths):
        calls.append(paths)
        if paths[0] == 2:
            raise RuntimeError("simulated interruption")
        return np.broadcast_to(np.asarray(paths)[:, None, None], (len(paths), 2, 3)).astype(np.float32)
    monkeypatch.setattr(visual, "_forward", interrupted_forward)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        visual.extract_raw(inventory, tmp_path, "training", None, None, {}, device="cpu", batch_size=2)
    progress = json.loads((tmp_path / "raw/training.progress.json").read_text())
    assert progress["completed_rows"] == 2
    calls.clear()
    def resumed_forward(tower, paths):
        calls.append(paths)
        return np.broadcast_to(np.asarray(paths)[:, None, None], (len(paths), 2, 3)).astype(np.float32)
    monkeypatch.setattr(visual, "_forward", resumed_forward)
    raw, receipt = visual.extract_raw(inventory, tmp_path, "training", None, None, {}, device="cpu", batch_size=2)
    assert calls == [[2, 3], [4]]
    np.testing.assert_array_equal(raw[:, 0, 0], np.arange(5))
    assert receipt["shape"] == [5, 2, 3]
    assert not (tmp_path / "raw/training.progress.json").exists()
    altered = dict(inventory, image_inventory_sha256="different-images")
    with pytest.raises(ValueError, match="incompatible provenance"):
        visual.extract_raw(altered, tmp_path, "training", None, None, {}, device="cpu", batch_size=2)


def test_extra_raw_extraction_binds_requested_blocks(monkeypatch, tmp_path):
    monkeypatch.setattr(visual, "RAW_DIM", 3)
    monkeypatch.setattr(visual, "_image_batch", lambda paths, preprocess, device: paths)
    seen = []
    def forward(tower, paths, blocks=None):
        seen.append(blocks)
        return np.broadcast_to(np.asarray(blocks)[None, :, None], (len(paths), len(blocks), 3)).astype(np.float32)
    monkeypatch.setattr(visual, "_forward", forward)
    inventory = {"paths": [0, 1], "image_ids": ["a", "b"], "image_inventory_sha256": "bound"}
    raw, receipt = visual.extract_raw(inventory, tmp_path, "training", None, None, {"blocks": list(data.BLOCKS)},
                                      device="cpu", blocks=visual_bank.ADDED_BLOCKS)
    assert seen == [visual_bank.ADDED_BLOCKS]
    assert receipt["visual_identity"]["blocks"] == list(visual_bank.ADDED_BLOCKS)
    np.testing.assert_array_equal(raw[0, :, 0], visual_bank.ADDED_BLOCKS)
    with pytest.raises(ValueError, match="incompatible provenance"):
        visual.extract_raw(inventory, tmp_path, "training", None, None, {}, device="cpu", blocks=data.BLOCKS)


def tiny_grid_sources(monkeypatch, tmp_path):
    for name, value in (("N_TRAIN_IMAGES", 40), ("N_CONCEPTS", 4), ("N_TRAIN_CONCEPTS", 2), ("N_VALIDATION_CONCEPTS", 1)):
        monkeypatch.setattr(data, name, value)
    ids = tuple(f"c{c}-i{i}" for c in range(4) for i in range(10))
    concepts = np.repeat(np.arange(4), 10)
    inventory = {"image_ids": ids, "concept_ids": concepts}
    reference, root = tmp_path / "reference", tmp_path / "new"
    added = root / "added"
    reference.mkdir(); added.mkdir(parents=True)
    manifest = {"schema_version": data.VISUAL_SCHEMA, "blocks": list(data.BLOCKS), "target_dim": 256,
                "train_image_ids_sha256": digest(list(ids)), "concept_ids_sha256": digest(concepts.tolist()),
                "official_image_ids_sha256": digest(["x", "y"]), "visual_identity": {"checkpoint_sha256": "pinned"},
                "scopes": {}, "files": {}}
    rng = np.random.default_rng(8)
    for name, values in (("train_ids.txt", ids), ("official_ids.txt", ["x", "y"])):
        (reference / name).write_text("\n".join(values) + "\n")
        manifest["files"][name] = file_hash(reference / name)
    for scope in ("development", "refit"):
        fit = data.concept_split(concepts)[0] if scope == "development" else np.arange(40)
        fit_ids = [ids[int(i)] for i in fit]
        bank_name = "development.npy" if scope == "development" else "train.npy"
        pca_name = f"pca_{scope}.npz"
        for directory, blocks in ((reference, data.BLOCKS), (added, visual_bank.ADDED_BLOCKS)):
            np.save(directory / bank_name, rng.normal(size=(40, 5, 256)).astype(np.float32))
            np.savez(directory / pca_name, means=rng.normal(size=(5, 8)), components=rng.normal(size=(5, 256, 8)),
                     singular_values=rng.normal(size=(5, 256)), blocks=np.asarray(blocks), fit_image_ids=np.asarray(fit_ids),
                     definition_json=np.asarray("frozen-source"))
            record = {"scope": scope, "fit_image_count": len(fit), "fit_image_ids_sha256": digest(fit_ids),
                      "pca_file": pca_name, "pca_sha256": file_hash(directory / pca_name),
                      "bank_file": bank_name, "bank_sha256": file_hash(directory / bank_name)}
            (directory / f"{scope}.json").write_text(json.dumps(record))
            if directory == reference:
                manifest["scopes"][scope] = record
                manifest["files"].update({pca_name: record["pca_sha256"], bank_name: record["bank_sha256"]})
    for directory in (reference, added):
        np.save(directory / "official.npy", rng.normal(size=(2, 5, 256)).astype(np.float32))
    manifest["files"]["official.npy"] = file_hash(reference / "official.npy")
    manifest["official_pca_sha256"] = manifest["scopes"]["refit"]["pca_sha256"]
    (reference / "manifest.json").write_text(json.dumps(manifest))
    (added / "official.json").write_text(json.dumps({"bank_sha256": file_hash(added / "official.npy"),
        "pca_sha256": file_hash(added / "pca_refit.npz")}))
    return reference, added, root, inventory


def test_grid_assembly_preserves_reference_bytes_and_shared_columns(monkeypatch, tmp_path):
    reference, added, root, inventory = tiny_grid_sources(monkeypatch, tmp_path)
    before = {p.name: file_hash(p) for p in reference.iterdir()}
    hashes = visual_bank.assemble_grids(reference, added, root, inventory, ("development", "refit"))
    (root / "bank_manifest.json").write_text(json.dumps({"grid_manifests": hashes}))
    assert visual_bank.verify(root)["complete"]
    for name in ("development.npy", "train.npy", "official.npy", "pca_development.npz", "pca_refit.npz"):
        assert file_hash(root / "grid-5" / name) == before[name]
    for size in GRID_SIZES:
        blocks = grid_for(size).clip_layers
        for name in ("development.npy", "train.npy", "official.npy"):
            result = np.load(root / f"grid-{size}" / name)
            for j, block in enumerate(blocks):
                source = reference if block in data.BLOCKS else added
                index = (data.BLOCKS if block in data.BLOCKS else visual_bank.ADDED_BLOCKS).index(block)
                np.testing.assert_array_equal(result[:, j], np.load(source / name)[:, index])
        with np.load(root / f"grid-{size}" / "pca_development.npz") as result:
            for j, block in enumerate(blocks):
                source = reference if block in data.BLOCKS else added
                index = (data.BLOCKS if block in data.BLOCKS else visual_bank.ADDED_BLOCKS).index(block)
                with np.load(source / "pca_development.npz") as original:
                    for key in ("means", "components", "singular_values"):
                        np.testing.assert_array_equal(result[key][j], original[key][index])
    assert {p.name: file_hash(p) for p in reference.iterdir()} == before
    assert visual_bank.assemble_grids(reference, added, root, inventory, ("development", "refit")) == hashes
    with (root / "grid-3/development.npy").open("r+b") as stream:
        stream.seek(-1, 2); stream.write(b"Z")
    with pytest.raises(ValueError, match="SHA mismatch"):
        visual_bank.verify(root)


def test_added_pca_fixed_block_seeds_and_scope_isolation(monkeypatch, tmp_path):
    ids, concepts = small_scope(monkeypatch)
    raw = np.random.default_rng(3).normal(size=(40, 5, 8)).astype(np.float32)
    seeds = []
    original = visual.fit_pca_level
    def fit(matrix, **kwargs):
        seeds.append(kwargs["seed"])
        return original(matrix, **kwargs)
    monkeypatch.setattr(visual, "fit_pca_level", fit)
    inventory = {"image_ids": ids, "concept_ids": concepts}
    a, b = tmp_path / "a", tmp_path / "b"
    visual_bank.build_added_scope(raw, inventory, a, "development", raw_sha256="first")
    assert seeds == [BLOCK_PCA_SEEDS[block] for block in visual_bank.ADDED_BLOCKS]
    fit_ids = data.concept_split(concepts)[0]
    raw[np.setdiff1d(np.arange(40), fit_ids)] += 100
    visual_bank.build_added_scope(raw, inventory, b, "development", raw_sha256="second")
    with np.load(a / "pca_development.npz") as first, np.load(b / "pca_development.npz") as second:
        for key in ("means", "components", "singular_values", "fit_image_ids"):
            np.testing.assert_array_equal(first[key], second[key])


def test_visual_output_rejects_input_trees_and_symlink_outputs(tmp_path):
    source = tmp_path / "old"; source.mkdir()
    for output in (source, source / "nested", tmp_path):
        with pytest.raises(ValueError, match="independent tree"):
            visual_bank.isolated_output(output, source)
    output = tmp_path / "new"; output.mkdir()
    (output / "added").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        visual_bank._no_output_symlinks(output)


def test_canonical_banks_selects_task_grid_and_scope(monkeypatch, tmp_path):
    reference, added, root, inventory = tiny_grid_sources(monkeypatch, tmp_path)
    visual_bank.assemble_grids(reference, added, root, inventory, ("development", "refit"))
    monkeypatch.setattr(data, "N_OFFICIAL_IMAGES", 2)
    monkeypatch.setattr(data, "EpisodeSchedule", lambda *args, **kwargs: None)
    benchmark = tmp_path / "benchmark"
    subject = benchmark / "data/processed/sub-01"; subject.mkdir(parents=True)
    (subject / "channels.txt").write_text("\n".join(f"c{i}" for i in range(63)) + "\n")
    for partition, ids, concepts in (("train", inventory["image_ids"], inventory["concept_ids"]),
                                     ("official", ["x", "y"], [0, 1])):
        with (subject / f"{partition}_items.tsv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "concept_id"], delimiter="\t")
            writer.writeheader(); writer.writerows({"image_id": i, "concept_id": int(c)} for i, c in zip(ids, concepts))
        np.save(subject / f"{partition}_eeg.npy", np.zeros((len(ids), 63, 250), dtype=np.float32))
    task = {"source_subjects": [1], "data_scope": "development", "seed": 2025,
            "model_config": {"grid_size": 3}, "grid_spec": grid_for(3).identity,
            "selector_routes": [{"selection_scope": "official", "evaluation_subject": 1}]}
    banks = data.CanonicalBanks(benchmark, root, task)
    assert banks.visual.shape == (40, 3, 256)
    np.testing.assert_array_equal(banks.visual, np.load(root / "grid-3/development.npy"))
    assert banks.binding()["cell_count"] == 9
    assert banks.binding()["grid_spec"] == grid_for(3).identity
    with pytest.raises(PermissionError, match="Development"):
        banks.open_official(1)
    banks = data.CanonicalBanks(benchmark, root, dict(task, data_scope="formal"))
    _, official = banks.open_official(1)
    assert official.shape == (2, 3, 256)
    np.testing.assert_array_equal(banks.visual, np.load(root / "grid-3/train.npy"))
    with pytest.raises(ValueError, match="only valid for grid 5"):
        data.CanonicalBanks(benchmark, reference, task)
    baseline = data.CanonicalBanks(benchmark, reference, dict(task, model_config={"grid_size": 5}, grid_spec=grid_for(5).identity))
    assert baseline.visual.shape == (40, 5, 256)


def test_inventory_discovers_prepared_sub08_and_checks_other_subjects(monkeypatch, tmp_path):
    import shutil
    monkeypatch.setattr(visual, "N_OFFICIAL_IMAGES", 2)
    meta = tmp_path / "data/processed/sub-08"; meta.mkdir(parents=True)
    stimuli = tmp_path / "data/raw/nm000232/stimuli/test_images"; stimuli.mkdir(parents=True)
    rows = [{"image_id": f"image-{i}", "concept_id": str(i), "image_path": f"test_images/image-{i}.jpg"}
            for i in range(2)]
    def write(directory, values):
        with (directory / "official_items.tsv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "concept_id", "image_path"], delimiter="\t")
            writer.writeheader(); writer.writerows(values)
    write(meta, rows)
    for row in rows:
        Image.new("RGB", (2, 2)).save(stimuli / f"{row['image_id']}.jpg")
    found = visual.image_inventory(tmp_path, "official")
    assert found["metadata_subject"] == 8
    assert found["image_ids"] == ("image-0", "image-1")
    other = tmp_path / "data/processed/sub-09"; other.mkdir()
    shutil.copyfile(meta / "official_items.tsv", other / "official_items.tsv")
    chosen = visual.image_inventory(tmp_path, "official", metadata_subject=9)
    assert chosen["metadata_subject"] == 9
    assert chosen["image_inventory_sha256"] == found["image_inventory_sha256"]
    with pytest.raises(FileNotFoundError, match="not prepared"):
        visual.image_inventory(tmp_path, "official", metadata_subject=1)
    write(other, rows[::-1])
    with pytest.raises(ValueError, match="different official image IDs"):
        visual.image_inventory(tmp_path, "official")


def test_inventory_reports_no_prepared_subject(tmp_path):
    with pytest.raises(FileNotFoundError, match="No prepared subject"):
        visual.image_inventory(tmp_path)
