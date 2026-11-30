"""Local entry point for the independent published HIVE recipe."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "generate", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--subject", type=int, choices=range(1, 11), default=8)
    parser.add_argument("--seed", type=int, choices=range(2025, 2030), default=2025)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--golden", action="store_true")
    args = parser.parse_args(argv)
    from tsgeeg.runtime.paths import load_config, relative_to_config
    config = load_config(args.config)
    data = Path(config["data_root"]) / f"sub-{args.subject:02d}"
    root = Path(config["root"]) / f"sub-{args.subject:02d}" / f"seed-{args.seed}"
    manifest = relative_to_config(config["input_manifest"], config)
    if args.command == "prepare":
        from .prepare import prepare
        return prepare(args.subject, manifest, data)
    from tsgeeg.runtime.paths import load_json
    assets = load_json(relative_to_config(config["asset_manifest"], config), variables=config.get("_paths"))
    if args.command in ("train", "generate"):
        from tsgeeg.reconstruction.models import verify_prior
        spec = assets["priors"]["hive_h14"]
        if Path(spec["path"]).resolve() != Path(config["prior"]).resolve():
            raise ValueError("HIVE reproduction prior path differs from its explicit manifest")
        verify_prior(spec)
    if args.command == "generate":
        from tsgeeg.reconstruction.assets import verify_external
        if Path(assets["external"]["turbo"]["path"]).resolve() != Path(config["turbo"]).resolve():
            raise ValueError("HIVE reproduction Turbo path differs from its explicit manifest")
        verify_external({"assets": assets}, ("turbo",))
    if args.command == "evaluate":
        from tsgeeg.reconstruction.assets import verify_external, validate_evaluator_cache
        validate_evaluator_cache({"assets": assets, "eval_cache_json": config["eval_cache_json"]})
        for config_key, asset_key in (("clip_source", "clip_source"), ("gt_root", "ground_truth")):
            if Path(config[config_key]).resolve() != Path(assets["external"][asset_key]["path"]).resolve():
                raise ValueError(f"HIVE evaluator path differs from asset manifest: {config_key}")
        verify_external({"assets": assets}, ("eval_weights", "clip_checkpoint", "swav_checkpoint", "swav_source", "clip_source", "ground_truth"))
    if args.command == "train":
        from tsgeeg.reconstruction.runner import require_cuda
        require_cuda(args.device)
        from .train import main as train
        command = ["--source-dir", config["source_dir"], "--data", str(data), "--prior", config["prior"],
                   "--output", str(root / "training"), "--seed", str(args.seed), "--subject", str(args.subject),
                   "--input-manifest", str(manifest)]
        if args.resume:
            command += ["--resume", str(args.resume)]
        return train(command)
    if args.command == "generate":
        from .generate import main as generate
        return generate(["--source-dir", config["source_dir"], "--eeg-npy", str(data / "test_eeg.npy"),
                         "--ids-json", str(data / "test_ids.json"), "--brain-model", str(root / "training/final"),
                         "--prior", config["prior"], "--turbo", config["turbo"], "--output", str(root / "generation"),
                         "--seed", str(args.seed), "--subject", str(args.subject), "--device", args.device])
    from .evaluate import main as evaluate
    command = ["--source-root", config["source_dir"], "--clip-source", config["clip_source"],
               "--generation-root", str(root / "generation"), "--gt-root", config["gt_root"],
               "--cache-json", config["eval_cache_json"], "--device", args.device]
    if args.golden:
        command += ["--golden"]
    return evaluate(command)


if __name__ == "__main__":
    main()
