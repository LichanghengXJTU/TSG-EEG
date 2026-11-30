"""Validate a generation request against its immutable trained checkpoint.

This guard has no model or CUDA imports. Training source fingerprints remain
unchanged when generation admission is tightened.
"""
from pathlib import Path

from .io import canonical_sha, read_json, sha
from .protocol import DEV_SEEDS, EPOCHS, FORMAL_SEEDS, HORIZON, PCA_SHA256, ROUTES, protocol_sha, route_config


def validate_checkpoint_identity(config, checkpoint, route_id, subject, phase, seed,
                                 *, config_id=None, epoch=None):
    """Reject a correctly hashed checkpoint belonging to another request.

    Formal callers may omit config/epoch: their exact values come from the
    selection receipt to which the fresh formal trajectory was bound.
    """
    if route_id not in ROUTES or subject not in range(1, 11):
        raise ValueError("Generation checkpoint request has an invalid route/subject")
    if phase not in ("development", "formal"):
        raise ValueError("Generation checkpoint request has an invalid phase")
    if seed not in (DEV_SEEDS if phase == "development" else FORMAL_SEEDS):
        raise ValueError("Generation checkpoint seed differs from its phase")
    if config.get("protocol_sha256") != protocol_sha():
        raise ValueError("Generation protocol differs from this implementation")
    root, checkpoint = Path(config["root"]), Path(checkpoint)
    selection_digest = None
    if phase == "formal":
        selection_path = root / "selections" / route_id / f"sub-{subject:02d}.json"
        selected = read_json(selection_path)
        expected_selection = {"complete": True, "route_id": route_id, "subject": subject,
                              "phase": "development", "protocol_sha256": protocol_sha(),
                              "candidate_count": 48, "scheduler_horizon": HORIZON,
                              "dev_seeds": list(DEV_SEEDS)}
        if any(selected.get(k) != v for k, v in expected_selection.items()):
            raise ValueError("Formal checkpoint requires its complete frozen development selection")
        if config_id is not None and config_id != selected["config_id"]:
            raise ValueError("Formal requested config differs from the frozen selection")
        if epoch is not None and epoch != selected["selected_epoch"]:
            raise ValueError("Formal requested epoch differs from the frozen selection")
        config_id, epoch = selected["config_id"], selected["selected_epoch"]
        selection_digest = sha(selection_path)
        expected_path = root / "formal" / route_id / f"sub-{subject:02d}" / f"seed-{seed}" / "training/final"
        training_dir = checkpoint.parent
    else:
        expected_path = (root / "development" / route_id / f"sub-{subject:02d}" / str(config_id)
                         / f"seed-{seed}" / "training/candidates" / f"epoch-{epoch:03d}") if epoch in EPOCHS else None
        training_dir = checkpoint.parent.parent
    if epoch not in EPOCHS:
        raise ValueError("Generation checkpoint epoch is not a declared candidate")
    if config_id not in {candidate["id"] for candidate in ROUTES[route_id]["configs"]}:
        raise ValueError("Generation checkpoint config is not a declared candidate")
    candidate = route_config(route_id, config_id)
    if expected_path is None or checkpoint.resolve() != expected_path.resolve():
        raise ValueError("Generation checkpoint path differs from its requested identity")

    metadata = read_json(checkpoint / "model.json")
    binding = metadata["binding"]
    expected = {"route_id": route_id, "subject": subject, "phase": phase, "seed": seed,
                "config_id": config_id, "epoch": epoch, "protocol_sha256": protocol_sha()}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Generation checkpoint identity differs from request: {key}")
        if key != "epoch" and binding.get(key) != value:
            raise ValueError(f"Generation checkpoint training binding differs from request: {key}")
    if (metadata.get("binding_sha256") != canonical_sha(binding)
            or read_json(training_dir / "binding.json") != binding):
        raise ValueError("Checkpoint metadata and its immutable training trajectory disagree")
    data_root = config.get("prepared_root", config.get("data_root"))
    if not data_root:
        raise ValueError("Generation checkpoint requires the current prepared-data root")
    data_root = Path(data_root)
    if config.get("data_root") and Path(config["data_root"]).resolve() != data_root.resolve():
        raise ValueError("Training and generation prepared-data roots disagree")
    data_files = {"data_receipt_sha256": data_root / f"sub-{subject:02d}" / "receipt.json",
                  "shared_receipt_sha256": data_root / "shared/receipt.json",
                  "train_ids_sha256": data_root / "shared/train_ids.json"}
    for key, path in data_files.items():
        if binding.get(key) != sha(path):
            raise ValueError(f"Checkpoint training data differs from the current prepared data: {key}")
    assets = config["assets"]
    prior = assets["priors"][ROUTES[route_id]["prior_key"]]
    manifest = read_json(prior["manifest"]) if isinstance(prior["manifest"], str) else prior["manifest"]
    if binding.get("prior_manifest") != manifest:
        raise ValueError("Checkpoint prior differs from the frozen generation prior")
    if binding.get("visual_sha256") != prior["train_visual_sha256"]:
        raise ValueError("Checkpoint visual target bank differs from the frozen asset binding")
    if ROUTES[route_id]["family"] == "tsg_eeg":
        if (binding.get("tsg_raw_sha256") != assets["tsg_raw_sha256"]
                or binding.get("pca_sha256") != assets["pca_sha256"]
                or assets["pca_sha256"] != PCA_SHA256):
            raise ValueError("Checkpoint TSG-EEG raw/PCA targets differ from the frozen assets")
    target_epoch = HORIZON if phase == "development" else epoch
    if (binding.get("horizon") != HORIZON or binding.get("target_epoch") != target_epoch
            or binding.get("optimizer", {}).get("horizon_epochs") != HORIZON
            or binding.get("candidate") != candidate):
        raise ValueError("Checkpoint horizon/config differs from the frozen training contract")
    if metadata.get("teacher_state_sha256") != binding.get("teacher_sha256"):
        raise ValueError("Checkpoint teacher identity differs from its training binding")
    weights_digest = sha(checkpoint / "model.safetensors")
    if metadata.get("model_sha256") != weights_digest:
        raise ValueError("Generation checkpoint weights changed")
    if phase == "formal":
        completed = read_json(training_dir / "completed.json")
        if binding.get("selection_sha256") != selection_digest:
            raise ValueError("Formal checkpoint was trained under another frozen selection")
        if (completed.get("complete") is not True or completed.get("teacher_unchanged") is not True
                or completed.get("scheduler_horizon") != HORIZON
                or completed.get("epoch") != epoch
                or completed.get("global_step") != epoch * binding["steps_per_epoch"]
                or completed.get("binding_sha256") != metadata["binding_sha256"]
                or completed.get("model_sha256") != weights_digest):
            raise ValueError("Formal checkpoint lacks its matching completed training receipt")
    return {**expected, "model_sha256": weights_digest,
            "checkpoint_metadata_sha256": sha(checkpoint / "model.json"),
            "training_binding_sha256": metadata["binding_sha256"],
            "selection_sha256": selection_digest}
