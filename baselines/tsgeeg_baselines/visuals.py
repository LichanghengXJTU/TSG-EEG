from __future__ import annotations

import gc
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .banks import read_rows
from types import SimpleNamespace
from .contract import N_OFFICIAL_IMAGES, N_TRAIN_IMAGES, Paths


def _save_ids(root: Path, train_ids: Iterable[str], official_ids: Iterable[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "train_ids.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (root / "official_ids.txt").write_text("\n".join(official_ids) + "\n", encoding="utf-8")


def _load_torch_payload(path: Path) -> dict[str, object]:
    import torch

    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dictionary payload at {path}")
    return payload


def _payload_features(payload: dict[str, object], expected: tuple[int, ...]) -> np.ndarray:
    value = payload.get("features")
    if value is None:
        raise KeyError("Visual payload lacks features")
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array, dtype=np.float32)
    if array.shape != expected or not np.isfinite(array).all():
        raise ValueError(f"Visual payload expected {expected}, got {array.shape}")
    return array


def _payload_ids(payload: dict[str, object], expected: int) -> tuple[str, ...]:
    values = tuple(str(value) for value in payload.get("image_ids", []))  # type: ignore[arg-type]
    if len(values) != expected or len(set(values)) != expected:
        raise ValueError(f"Visual payload has {len(values)} non-unique/invalid IDs; expected {expected}")
    return values


def prepare_reused_banks(paths: Paths) -> None:
    eeg = _reference_metadata(paths)
    reuse = paths.assets / "reuse"

    hive_train = _load_torch_payload(reuse / "hive" / "hive_refit_native.pt")
    hive_official = _load_torch_payload(reuse / "hive" / "hive_official_native.pt")
    hive_train_ids = _payload_ids(hive_train, N_TRAIN_IMAGES)
    hive_official_ids = _payload_ids(hive_official, N_OFFICIAL_IMAGES)
    if hive_train_ids != eeg.train_image_ids or hive_official_ids != eeg.official_image_ids:
        raise ValueError("HIVE/EEG ID order mismatch")
    release_root = paths.visuals / "hive_release"
    release_root.mkdir(parents=True, exist_ok=True)
    np.save(release_root / "train.npy", _payload_features(hive_train, (N_TRAIN_IMAGES, 2304)), allow_pickle=False)
    np.save(release_root / "official.npy", _payload_features(hive_official, (N_OFFICIAL_IMAGES, 2304)), allow_pickle=False)
    _save_ids(release_root, hive_train_ids, hive_official_ids)


def _image_paths(paths: Paths, partition: str) -> list[Path]:
    eeg = _reference_metadata(paths)
    rows = eeg.train_image_ids if partition == "train" else eeg.official_image_ids
    metadata_name = "train_items.tsv" if partition == "train" else "official_items.tsv"
    from .banks import read_rows

    metadata = read_rows(eeg.root / metadata_name)
    if tuple(row["image_id"] for row in metadata) != rows:
        raise ValueError(f"{partition} image metadata order mismatch")
    result = [paths.raw / "stimuli" / row["image_path"] for row in metadata]
    missing = [path for path in result if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} stimulus images; first={missing[0]}")
    return result


def _openclip_model(model_name: str, checkpoint: Path, device: str):
    import open_clip
    import torch

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or any(
        not str(key).startswith("visual.") for key in state
    ):
        raise ValueError(f"Expected a visual-only OpenCLIP state dictionary at {checkpoint}")
    incompatible = model.load_state_dict(state, strict=False)
    missing_visual = [key for key in incompatible.missing_keys if key.startswith("visual.")]
    if missing_visual or incompatible.unexpected_keys:
        raise ValueError(
            f"Visual checkpoint/model mismatch: missing={missing_visual[:3]}, "
            f"unexpected={incompatible.unexpected_keys[:3]}"
        )
    model = model.eval().to(device)
    return model, preprocess


def _extract_openclip(
    image_paths: list[Path],
    output_path: Path,
    *,
    model_name: str,
    checkpoint: Path,
    dimension: int,
    device: str,
    batch_size: int,
) -> None:
    import torch

    model, preprocess = _openclip_model(model_name, checkpoint, device)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(len(image_paths), dimension))
    for start in range(0, len(image_paths), batch_size):
        stop = min(start + batch_size, len(image_paths))
        images = [preprocess(Image.open(path).convert("RGB")) for path in image_paths[start:stop]]
        batch = torch.stack(images).to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            features = model.encode_image(batch)
        # HIVE's native visual builder stores each branch before normalisation;
        # branch-specific projections learn from those original magnitudes.
        features = features.float()
        if features.shape != (stop - start, dimension) or not torch.isfinite(features).all():
            raise ValueError(f"{model_name} emitted invalid features {features.shape}")
        output[start:stop] = features.cpu().numpy()
    output.flush()
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def prepare_hive_paper(paths: Paths, device: str = "cuda:0") -> None:
    release_root = paths.visuals / "hive_release"
    paper_root = paths.visuals / "hive_paper"
    paper_root.mkdir(parents=True, exist_ok=True)
    train_ids = tuple((release_root / "train_ids.txt").read_text(encoding="utf-8").splitlines())
    official_ids = tuple((release_root / "official_ids.txt").read_text(encoding="utf-8").splitlines())
    rn50_root = paths.visuals / "_rn50"
    rn50_root.mkdir(parents=True, exist_ok=True)
    _extract_openclip(
        _image_paths(paths, "train"), rn50_root / "train.npy",
        model_name="RN50", checkpoint=paths.assets / "models" / "openai" / "RN50_visual.pt",
        dimension=1024, device=device, batch_size=256,
    )
    _extract_openclip(
        _image_paths(paths, "official"), rn50_root / "official.npy",
        model_name="RN50", checkpoint=paths.assets / "models" / "openai" / "RN50_visual.pt",
        dimension=1024, device=device, batch_size=256,
    )
    for partition, count in (("train", N_TRAIN_IMAGES), ("official", N_OFFICIAL_IMAGES)):
        release = np.load(release_root / f"{partition}.npy", mmap_mode="r")
        rn50 = np.load(rn50_root / f"{partition}.npy", mmap_mode="r")
        output = np.lib.format.open_memmap(paper_root / f"{partition}.npy", mode="w+", dtype=np.float32, shape=(count, 2560))
        output[:, :1024] = rn50
        output[:, 1024:] = release[:, 768:]
        output.flush()
    _save_ids(paper_root, train_ids, official_ids)


def _load_birefnet(paths: Paths, device: str):
    import torch
    from transformers import AutoModelForImageSegmentation

    model_root = paths.assets / "models" / "BiRefNet"
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    model = AutoModelForImageSegmentation.from_pretrained(
        str(model_root), trust_remote_code=True, local_files_only=True
    )
    # BiRefNet's deformable-convolution CUDA path supports FP16 but not BF16
    # in the frozen torchvision build.
    return model.eval().to(device).to(torch.float16 if device.startswith("cuda") else torch.float32)


def _segmentation_tensor(images: list[Image.Image], device: str, input_size: int):
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as tvf

    rows = []
    for image in images:
        value = tvf.resize(
            image, [input_size, input_size], interpolation=InterpolationMode.BILINEAR
        )
        value = tvf.to_tensor(value)
        value = tvf.normalize(value, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        rows.append(value)
    return torch.stack(rows).to(device, non_blocking=True)


def _birefnet_probabilities(
    model,
    images: list[Image.Image],
    device: str,
    *,
    input_size: int,
) -> list[np.ndarray]:
    import torch

    original_sizes = [image.size for image in images]
    batch = _segmentation_tensor(images, device, input_size)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        prediction = model(batch)
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[-1]
    if hasattr(prediction, "logits"):
        prediction = prediction.logits
    prediction = prediction.sigmoid().float().cpu()
    if prediction.ndim == 3:
        prediction = prediction[:, None]
    if prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError(f"BiRefNet emitted invalid mask shape {tuple(prediction.shape)}")
    values: list[np.ndarray] = []
    for row, size in zip(prediction, original_sizes):
        mask = torch.nn.functional.interpolate(row[None], size=(size[1], size[0]), mode="bilinear", align_corners=False)[0, 0]
        array = mask.clamp(0, 1).numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError("Non-finite BiRefNet mask")
        values.append(array)
    return values


def _encode_pil_views(model, preprocess, views: list[list[Image.Image]], device: str) -> np.ndarray:
    import torch
    import torch.nn.functional as functional

    flattened = [preprocess(image) for image_group in views for image in image_group]
    batch = torch.stack(flattened).to(device, non_blocking=True)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        encoded = model.encode_image(batch)
    encoded = functional.normalize(encoded.float(), dim=-1)
    n_views, n_images = len(views), len(views[0])
    encoded = encoded.reshape(n_views, n_images, -1).transpose(0, 1)
    if encoded.shape != (n_images, n_views, 1024) or not torch.isfinite(encoded).all():
        raise ValueError(f"H14 emitted invalid view features {encoded.shape}")
    return encoded.cpu().numpy().astype(np.float32)


def _prepare_vieeg_partition(paths: Paths, partition: str, device: str) -> None:
    import torch

    image_paths = _image_paths(paths, partition)
    count = len(image_paths)
    paper_root = paths.visuals / "vieeg_paper"
    release_root = paths.visuals / "vieeg_release"
    paper_root.mkdir(parents=True, exist_ok=True)
    release_root.mkdir(parents=True, exist_ok=True)
    paper_output = np.lib.format.open_memmap(paper_root / f"{partition}.npy", mode="w+", dtype=np.float32, shape=(count, 3, 1024))
    release_output = np.lib.format.open_memmap(release_root / f"{partition}.npy", mode="w+", dtype=np.float32, shape=(count, 3, 1024))
    segmenter = _load_birefnet(paths, device)
    clip_model, clip_preprocess = _openclip_model(
        "ViT-H-14", paths.assets / "models" / "clip-h14" / "visual.pt", device
    )
    for start in range(0, count, 4):
        stop = min(start + 4, count)
        raw_images = [Image.open(path).convert("RGB") for path in image_paths[start:stop]]
        paper_probabilities = _birefnet_probabilities(
            segmenter, raw_images, device, input_size=1024
        )
        # The public release first resizes the source PIL image to 512, runs
        # BiRefNet at 512, then quantizes through ToPILImage before CLIP.
        release_inputs = [image.resize((512, 512), Image.Resampling.BILINEAR) for image in raw_images]
        release_probabilities = _birefnet_probabilities(
            segmenter, release_inputs, device, input_size=512
        )
        paper_foregrounds: list[Image.Image] = []
        paper_masks: list[Image.Image] = []
        release_masks: list[Image.Image] = []
        for image, paper_probability, release_probability in zip(
            raw_images, paper_probabilities, release_probabilities
        ):
            raw = np.asarray(image, dtype=np.uint8)
            binary = paper_probability >= 0.5
            foreground = (raw * binary[:, :, None]).astype(np.uint8)
            paper_foregrounds.append(Image.fromarray(foreground, mode="RGB"))
            paper_masks.append(Image.fromarray((binary.astype(np.uint8) * 255), mode="L").convert("RGB"))
            release_mask_8bit = (release_probability * 255.0).astype(np.uint8)
            release_masks.append(
                Image.fromarray(release_mask_8bit, mode="L").convert("RGB")
            )
        encoded = _encode_pil_views(
            clip_model, clip_preprocess,
            [raw_images, paper_foregrounds, paper_masks, release_masks], device,
        )
        paper_output[start:stop] = encoded[:, [0, 1, 2], :]
        # Release code places a soft alpha on RGBA and immediately converts to RGB;
        # the alpha is discarded, so its foreground feature is exactly the raw feature.
        release_output[start:stop, 0] = encoded[:, 0]
        release_output[start:stop, 1] = encoded[:, 0]
        release_output[start:stop, 2] = encoded[:, 3]
    paper_output.flush()
    release_output.flush()
    del segmenter, clip_model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def prepare_vieeg(paths: Paths, device: str = "cuda:0") -> None:
    eeg = _reference_metadata(paths)
    _prepare_vieeg_partition(paths, "train", device)
    _prepare_vieeg_partition(paths, "official", device)
    for key in ("vieeg_paper", "vieeg_release"):
        _save_ids(paths.visuals / key, eeg.train_image_ids, eeg.official_image_ids)


def prepare_visuals(paths: Paths, device: str = "cuda:0") -> None:
    prepare_reused_banks(paths)
    prepare_hive_paper(paths, device=device)
    prepare_vieeg(paths, device=device)


def _reference_metadata(paths):
    """Any prepared subject supplies the common canonical image metadata."""
    subjects = sorted(paths.processed.glob('sub-*/train_items.tsv'))
    if not subjects:
        raise FileNotFoundError('Prepare at least one EEG subject first')
    root = subjects[0].parent
    train = read_rows(root / 'train_items.tsv')
    official = read_rows(root / 'official_items.tsv')
    if len(train) != N_TRAIN_IMAGES or len(official) != N_OFFICIAL_IMAGES:
        raise ValueError('Canonical image metadata is incomplete')
    return SimpleNamespace(train_image_ids=tuple(x['image_id'] for x in train),
                           official_image_ids=tuple(x['image_id'] for x in official), root=root)
