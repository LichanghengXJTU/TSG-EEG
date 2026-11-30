import json
import random

import numpy as np
import pytest
import torch

from tsgeeg.retrieval.io import (ResumeStore, atomic_json, atomic_numpy, atomic_torch,
                          file_hash, restore_rng, rng_state, seed_everything)


def test_atomic_artifacts_roundtrip_and_content_hash(tmp_path):
    atomic_json(tmp_path / "meta.json", {"stage": "B", "epoch": 10})
    assert json.loads((tmp_path / "meta.json").read_text()) == {"stage": "B", "epoch": 10}
    value = np.arange(12, dtype=np.float32).reshape(3, 4)
    atomic_numpy(tmp_path / "array.npy", value)
    np.testing.assert_array_equal(np.load(tmp_path / "array.npy", allow_pickle=False), value)
    atomic_torch(tmp_path / "weights.pt", {"weight": torch.from_numpy(value)})
    torch.testing.assert_close(torch.load(tmp_path / "weights.pt", weights_only=False)["weight"], torch.from_numpy(value))
    before = file_hash(tmp_path / "weights.pt", tmp_path / "cache")
    atomic_torch(tmp_path / "weights.pt", {"weight": torch.from_numpy(value + 1)})
    assert file_hash(tmp_path / "weights.pt", tmp_path / "cache") != before
    assert not list(tmp_path.glob("*.pt.*"))


def test_random_states_restore_exactly():
    seed_everything(91)
    saved = rng_state()
    first = (random.random(), np.random.randn(4), torch.randn(4))
    restore_rng(saved)
    second = (random.random(), np.random.randn(4), torch.randn(4))
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    torch.testing.assert_close(first[2], second[2], atol=0, rtol=0)


def test_resume_keeps_previous_complete_generation(tmp_path):
    store = ResumeStore(tmp_path, {"stage": "A", "subjects": [1, 2]})
    assert store.load() is None
    store.save({"step": 20, "tensor": torch.tensor([1.0])})
    store.save({"step": 40, "tensor": torch.tensor([2.0])})
    assert store.load()["step"] == 40
    assert torch.load(tmp_path / "resume.prev.pt", weights_only=False)["step"] == 20
    (tmp_path / "resume.pt").write_bytes(b"corrupt checkpoint")
    assert store.load()["step"] == 20
    store.save({"step": 60})
    assert store.load()["step"] == 60
    # Saving after fallback must not rotate the corrupt newest file over the
    # last good generation.
    assert torch.load(tmp_path / "resume.prev.pt", weights_only=False)["step"] == 20


def test_binding_mismatch_never_falls_back_to_another_trajectory(tmp_path):
    original = ResumeStore(tmp_path, {"source_subjects": [1, 2], "seed": 71})
    original.save({"step": 20})
    altered = ResumeStore(tmp_path, {"source_subjects": [1], "seed": 71})
    altered.save({"step": 40})
    with pytest.raises(ValueError, match="mismatch"):
        original.load()


def test_all_corrupt_resume_generations_fail_instead_of_restarting(tmp_path):
    store = ResumeStore(tmp_path, {"same": "trajectory"})
    store.save({"step": 20})
    store.save({"step": 40})
    (tmp_path / "resume.pt").write_bytes(b"")
    (tmp_path / "resume.prev.pt").write_bytes(b"")
    with pytest.raises(RuntimeError, match="No readable complete resume"):
        store.load()


@pytest.mark.parametrize("field", ["tensor", "optimizer", "scheduler", "rng", "step", "history"])
def test_readable_payload_corruption_falls_back_and_preserves_good_generation(tmp_path, field):
    store = ResumeStore(tmp_path, {"stage": "C", "sources": [1, 2]})
    state = {"tensor": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
             "optimizer": {"state": {0: {"exp_avg": torch.tensor([1.])}}},
             "scheduler": {"last_epoch": 2}, "rng": rng_state(),
             "history": [{"loss": 0.5}], "step": 20}
    store.save(state)
    store.save({**state, "step": 40})
    path = tmp_path / "resume.pt"
    damaged = torch.load(path, weights_only=False)
    if field == "tensor":
        damaged["tensor"][0, 0] += 1
    elif field == "optimizer":
        damaged["optimizer"]["state"][0]["exp_avg"][0] += 1
    elif field == "scheduler":
        damaged["scheduler"]["last_epoch"] += 1
    elif field == "rng":
        damaged["rng"]["numpy"][1][0] ^= np.uint32(1)
    elif field == "step":
        damaged["step"] += 1
    else:
        damaged["history"][0]["loss"] += 0.1
    atomic_torch(path, damaged)
    assert torch.load(path, weights_only=False)["integrity_sha256"] == damaged["integrity_sha256"]
    assert store.load()["step"] == 20
    store.save({**state, "step": 60})
    assert store.load()["step"] == 60
    assert torch.load(tmp_path / "resume.prev.pt", weights_only=False)["step"] == 20


def test_integrity_is_required_and_all_readable_corrupt_generations_fail(tmp_path):
    store = ResumeStore(tmp_path, {"scope": "fixed"})
    store.save({"step": 20})
    store.save({"step": 40})
    for name in ("resume.pt", "resume.prev.pt"):
        path = tmp_path / name
        value = torch.load(path, weights_only=False)
        del value["integrity_sha256"]
        atomic_torch(path, value)
    with pytest.raises(RuntimeError, match="integrity checksum mismatch"):
        store.load()


def test_resume_integrity_covers_tensor_dtype_shape_and_scalar_values(tmp_path):
    store = ResumeStore(tmp_path, {"scope": "typed-state"})
    state = {"scalar": torch.tensor(0.5), "empty": torch.empty(0),
             "transposed": torch.arange(12).reshape(3, 4).T,
             "numpy_scalar": np.uint32(42), "tuple": (True, None, b"data", -0.0)}
    store.save(state)
    loaded = store.load()
    torch.testing.assert_close(loaded["scalar"], state["scalar"])
    torch.testing.assert_close(loaded["transposed"], state["transposed"])
    path = tmp_path / "resume.pt"
    loaded["scalar"] = loaded["scalar"].reshape(1)
    atomic_torch(path, loaded)
    with pytest.raises(RuntimeError, match="integrity checksum mismatch"):
        store.load()


def test_resume_state_cannot_override_integrity_or_binding(tmp_path):
    store = ResumeStore(tmp_path, {"scope": "fixed"})
    with pytest.raises(ValueError, match="envelope fields"):
        store.save({"step": 1, "binding": {"scope": "different"}})
