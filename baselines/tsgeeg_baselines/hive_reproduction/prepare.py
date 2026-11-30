"""Prepare author EEG using the executed averaging, channel, and ID contract."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import zipfile

EEG_REPO = "Haitao999/things-eeg"
EEG_REVISION = "944f0d50e37e125eb6b7b98d14a41571c9ed0ef7"
CHANNELS = "P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()
BRANCHES = {"CLIP-ViT-B-32-laion2B-s34B-b79K": 512,
            "CLIP-ViT-H-14-laion2B-s32B-b79K": 1024, "vae": 1024}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    from tsgeeg.reconstruction.io import atomic_json as write
    write(path, value)


def load_manifest(path):
    from tsgeeg.runtime.paths import load_config
    value = load_config(path)
    if value.get("repo") != EEG_REPO or value.get("eeg_revision") != EEG_REVISION:
        raise ValueError("Author EEG repository/revision differs from the executed recipe")
    return value


def subject_inputs(manifest, subject):
    if subject not in range(1, 11):
        raise ValueError("Expected subject 1..10")
    item = manifest["subjects"][str(subject)]
    for split in ("train", "test"):
        row = item[split]
        if row["repo_path"] != f"Preprocessed_data_250Hz_whiten/sub-{subject:02d}/{split}.pt":
            raise ValueError("Author EEG subject/split does not match its repository object")
        if len(row["sha256"]) != 64 or row["bytes"] <= 0:
            raise ValueError("Every author EEG object needs SHA256 and byte length")
    return item


def validate_prepared(output, manifest_path, subject):
    import numpy as np
    output = Path(output)
    manifest = load_manifest(manifest_path)
    subject_inputs(manifest, subject)
    receipt, completed = read_json(output / "data_receipt.json"), read_json(output / "completed.json")
    if (receipt.get("subject") != subject or receipt.get("eeg_revision") != EEG_REVISION
            or receipt.get("input_manifest_sha256") != sha(manifest_path)
            or completed.get("data_receipt_sha256") != sha(output / "data_receipt.json")
            or completed.get("complete") is not True):
        raise ValueError("Prepared author EEG receipt changed")
    for split, count in (("train", 16540), ("test", 200)):
        part = receipt["splits"][split]
        if sha(output / f"{split}_eeg.npy") != part["eeg_sha256"] or sha(output / f"{split}_ids.json") != part["ids_sha256"]:
            raise ValueError("Prepared EEG or IDs changed")
        eeg = np.load(output / f"{split}_eeg.npy", mmap_mode="r", allow_pickle=False)
        if eeg.shape != (count, 17, 250) or eeg.dtype != np.float32 or not np.isfinite(eeg).all():
            raise ValueError("Prepared author EEG shape/dtype/values changed")
        for branch, width in BRANCHES.items():
            path = output / f"{split}_{branch}.npy"
            if sha(path) != part["branches"][branch]["sha256"]:
                raise ValueError("Frozen author visual cache changed")
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if value.shape != (count, width) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("Author visual cache shape/dtype/values differ")
    return receipt


def average_author_eeg(eeg, channel_names):
    """Preserve source-dtype torch.mean before selecting G17 and casting FP32."""
    import torch
    names = list(channel_names)
    if len(names) != len(set(names)) or len(names) != 63:
        raise ValueError("Author channel names missing or duplicated")
    indices = [names.index(name) for name in CHANNELS]
    return torch.as_tensor(eeg.copy()).mean(dim=1)[:, indices].float().numpy(), indices


def prepare_visuals(manifest, split, ids):
    """Reproduce the executed Parquet float32 conversion and image-ID reordering."""
    import numpy as np
    visual = manifest["visual"][split]
    ids_path = Path(visual["ids"])
    if not ids_path.exists():
        atomic_json(ids_path, ids)
    if sha(ids_path) != visual["ids_sha256"] or read_json(ids_path) != ids:
        raise ValueError("Author EEG and visual cache ID binding differs")
    for branch, width in BRANCHES.items():
        item = visual["branches"][branch]
        target = Path(item["path"])
        if not target.exists():
            import pyarrow.parquet as pq
            arrays, all_ids = [], []
            for file in item["source_files"]:
                path = Path(manifest["visual_parquet_root"]) / file["name"]
                if not path.is_file() or sha(path) != file["sha256"]:
                    raise ValueError(f"Missing or changed author Parquet: {path}")
                table = pq.read_table(path, columns=["image_id", "emb"])
                all_ids.extend(table["image_id"].to_pylist())
                arrays.append(np.asarray(table["emb"].to_pylist(), dtype=np.float32).reshape(table.num_rows, width))
            if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(ids):
                raise ValueError("Author Parquet image identities differ")
            lookup = {key: index for index, key in enumerate(all_ids)}
            value = np.concatenate(arrays)[[lookup[key] for key in ids]]
            if list(value.shape) != item["shape"] or not np.isfinite(value).all():
                raise ValueError("Author visual geometry/values differ")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".npy.tmp")
            with temporary.open("wb") as stream:
                np.save(stream, value, allow_pickle=False)
            os.replace(temporary, target)
        if sha(target) != item["sha256"]:
            raise ValueError(f"Author visual cache digest differs: {branch}")


def prepare(subject, manifest_path, output):
    import numpy as np
    import torch
    from . import safe_numpy_pickle as parser
    manifest, output = load_manifest(manifest_path), Path(output)
    raw_inputs = subject_inputs(manifest, subject)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "completed.json").exists():
            return validate_prepared(output, manifest_path, subject)
        receipt = {"schema": "hive-author-prepared-1", "subject": subject, "eeg_repo": EEG_REPO,
                   "eeg_revision": EEG_REVISION, "input_manifest_sha256": sha(manifest_path),
                   "channels": CHANNELS, "splits": {}, "pickle_execution": False,
                   "averaging": "torch.mean original dtype; named G17 selection; float32", "additional_preprocessing": False}
        for split, count, repeats in (("train", 16540, 4), ("test", 200, 80)):
            raw = raw_inputs[split]
            path = Path(raw["path"])
            if not path.is_file() or path.stat().st_size != raw["bytes"] or sha(path) != raw["sha256"]:
                raise ValueError(f"Author EEG input missing or changed: {path}")
            with zipfile.ZipFile(path) as archive:
                names = [name for name in archive.namelist() if name.endswith("/data.pkl")]
                if len(names) != 1:
                    raise ValueError("Expected one data.pkl inside author EEG archive")
                symbolic, globals_seen = parser.data_only_parse(archive.read(names[0]))
            values = {key: parser.decode(value) for key, value in symbolic.items()}
            eeg = values["eeg"]
            if eeg.shape != (count, repeats, 63, 250):
                raise ValueError("Author EEG geometry differs")
            mean, indices = average_author_eeg(eeg, values["ch_names"])
            if not np.isfinite(mean).all():
                raise ValueError("Nonfinite prepared EEG")
            images = np.asarray(values["img"])
            if images.ndim == 2:
                if images.shape != (count, repeats) or not all(len(set(map(str, row))) == 1 for row in images):
                    raise ValueError("Trial image identity differs")
                images = images[:, 0]
            ids = [Path(str(value)).stem for value in images.reshape(-1)]
            prepare_visuals(manifest, split, ids)
            visual = manifest["visual"][split]
            if sha(visual["ids"]) != visual["ids_sha256"] or ids != read_json(visual["ids"]) or len(set(ids)) != count:
                raise ValueError("EEG/image cache ordered IDs differ")
            target = output / f"{split}_eeg.npy"
            with target.with_suffix(".npy.tmp").open("wb") as stream:
                np.save(stream, mean, allow_pickle=False)
            os.replace(target.with_suffix(".npy.tmp"), target)
            atomic_json(output / f"{split}_ids.json", ids)
            part = {"rows": count, "repeats": repeats, "raw_dtype": str(eeg.dtype), "raw_shape": list(eeg.shape),
                    "raw_sha256": raw["sha256"], "channel_indices": indices, "globals_seen": globals_seen,
                    "eeg_sha256": sha(target), "ids_sha256": sha(output / f"{split}_ids.json"), "branches": {}}
            for branch in BRANCHES:
                source = visual["branches"][branch]
                if sha(source["path"]) != source["sha256"]:
                    raise ValueError(f"Author visual input changed: {branch}")
                link = output / f"{split}_{branch}.npy"
                if link.exists() or link.is_symlink():
                    if sha(link) != source["sha256"]:
                        raise ValueError("Existing prepared visual differs")
                else:
                    link.symlink_to(Path(source["path"]).resolve())
                part["branches"][branch] = {"sha256": source["sha256"]}
            receipt["splits"][split] = part
            del eeg, mean, values, symbolic
        atomic_json(output / "data_receipt.json", receipt)
        atomic_json(output / "completed.json", {"complete": True, "subject": subject, "data_receipt_sha256": sha(output / "data_receipt.json")})
        return validate_prepared(output, manifest_path, subject)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return prepare(args.subject, args.input_manifest, args.output)


if __name__ == "__main__":
    main()
