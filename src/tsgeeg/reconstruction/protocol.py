"""The user-approved protocol. Scientific choices have no runtime auto-tuning."""
from __future__ import annotations

import copy
from .io import canonical_sha

SCHEMA = "tsg-eeg-reconstruction"
DEV_SEEDS = (2023, 2024)
FORMAL_SEEDS = (2025, 2026, 2027, 2028, 2029)
EPOCHS = (1, 2, 5, 10, 20, 40, 60, 80)
HORIZON = 80
SUBJECTS = (8, 1, 2, 3, 4, 5, 6, 7, 9, 10)
PCA_SHA256 = "5a7295b2a85bcb464364af1244ec4600e578c44186e530b32120bdad86b41ede"
HIVE_LRS = (2.5e-4, 5e-4, 1e-3)
CHANNELS_17 = "P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()


def _route(method, family, montage, objective, lrs, *, alphas=None):
    return {"method": method, "family": family, "montage": montage,
            "objective": objective, "prior_key": "hive_h14" if method == "tsg_eeg" else method,
            "configs": [{"id": f"c{i}", "lr": lr,
                         "alpha_mse": 0.0 if alphas is None else alphas[i],
                         "lambda_cell": 1.0 if method == "tsg_eeg" and objective == "native" else 0.0}
                        for i, lr in enumerate(lrs)]}


ROUTES = {
    "tsg_eeg_g63_main": _route("tsg_eeg", "tsg_eeg", "G63", "native", (5e-4,) * 3, alphas=(0.0, .1, 1.0)),
    "hive_h14_g63": _route("hive_h14", "hive", "G63", "common_nce", HIVE_LRS),
    "hive_h14_g17": _route("hive_h14", "hive", "G17", "common_nce", HIVE_LRS),
    "hive_rn50_g63": _route("hive_rn50", "hive", "G63", "common_nce", HIVE_LRS),
    "hive_rn50_g17": _route("hive_rn50", "hive", "G17", "common_nce", HIVE_LRS),
    "vieeg_paper_g63_main": _route("vieeg_paper", "vieeg", "G63", "native", (.001, .002, .004)),
    "vieeg_release_g63_main": _route("vieeg_release", "vieeg", "G63", "native", (.0001, .0002, .0004)),
    "tsg_eeg_g63_control": _route("tsg_eeg", "tsg_eeg", "G63", "common_nce", HIVE_LRS),
    "vieeg_paper_g63_control": _route("vieeg_paper", "vieeg", "G63", "common_nce", HIVE_LRS),
    "vieeg_release_g63_control": _route("vieeg_release", "vieeg", "G63", "common_nce", HIVE_LRS),
}
MAIN_G63 = ("tsg_eeg_g63_main", "hive_h14_g63", "hive_rn50_g63", "vieeg_paper_g63_main", "vieeg_release_g63_main")
CONTROL_G63 = ("tsg_eeg_g63_control", "hive_h14_g63", "hive_rn50_g63", "vieeg_paper_g63_control", "vieeg_release_g63_control")
SAMPLING = {"resolution": 512, "steps": 4, "guidance_scale": 0.0, "ip_scale": 1.0,
            "prompt": "", "scheduler": "EulerAncestralDiscreteScheduler", "diffusion_dtype": "bfloat16"}


def scientific_protocol():
    return copy.deepcopy({
        "schema": SCHEMA, "subjects": SUBJECTS, "routes": ROUTES,
        "main_g63": MAIN_G63, "control_g63": CONTROL_G63,
        "dev_seeds": DEV_SEEDS, "formal_seeds": FORMAL_SEEDS,
        "candidate_epochs": EPOCHS, "scheduler_horizon": HORIZON,
        "data": {"split_seed": 2024, "train_count": 16540, "fit_count": 13240,
                 "validation_count": 1650, "reserved_count": 1650, "dev_panel_count": 165,
                 "test_count": 200, "train_mean": 4, "primary_test_mean": 80,
                 "mean4_groups": 20, "native_trial_selection_seed": 20200220,
                 "group_rng": "numpy.PCG64", "group_seed": 2024,
                 "mvnn": "subject-session training stimuli including development validation; no test fitting",
                 "montage_selection": "before separate MVNN", "pca_sha256": PCA_SHA256,
                 "sampling_hz": 250, "times_ms": [0, 996], "samples": 250,
                 "train_mean4": "two sessions, two trials each", "test_mean4": "four sessions, one trial each",
                 "group_identity_tolerance": {"atol": 1e-6, "rtol": 1e-5},
                 "shared_pca": "five 256D raw targets; existing 13240 fit-image PCA; never refit"},
        "training": {"batch_cap": 1024, "one_true_image_per_epoch": True,
                     "concept_distinct_batches": True, "filler": False, "teacher_mode": "eval",
                     "fresh_formal_init": True, "formal_scheduler_horizon": 80,
                     "initialization": "all EEG networks and new condition head random; native dropout retained",
                     "tsg_microbatch": 64, "nce_denominator": "entire logical batch",
                     "vieeg_batchnorm": "entire logical batch, no sample microbatch split",
                     "main_tsg": {"optimizer": "AdamW", "betas": [.9, .995], "epsilon": 1e-8,
                         "weight_decay": .05, "no_decay": "LayerNorm and Linear.bias", "clip_norm": 1.,
                         "warmup_steps": 10, "first_lr_fraction": .1, "scheduler": "80-epoch cosine",
                         "precision": "BF16 encoder; FP32 heads, teacher targets, normalization, loss, masters and moments",
                         "condition_temperature": "log(1/.07), exp clamped 1..100",
                         "cell_temperature": "log(1/.07), exp clamped 1..100",
                         "mse": "unnormalized 1024D pre-adapter; mean over batch and 1024; alpha grid; cell weight 1"},
                     "hive_and_common": {"optimizer": "AdamW", "betas": [.9, .995], "epsilon": 1e-8,
                         "weight_decay": .05, "no_decay": "bias and LayerNorm", "clip_norm": 1.,
                         "warmup_steps": 10, "first_lr_fraction": 0., "scheduler": "80-epoch cosine",
                         "precision": "BF16 forward; FP32 normalization, logits, loss, masters and moments",
                         "condition_temperature_init": 2.6592, "temperature_clamp": False,
                         "unused_cell_temperature": False, "loss": "pre-adapter condition symmetric NCE only"},
                     "main_vieeg": {"optimizer": "Adam", "betas": [.5, .999], "epsilon": 1e-8,
                         "weight_decay": 0., "clip_norm": None, "warmup_steps": 0, "precision": "FP32",
                         "scheduler": "80-epoch cosine", "loss": "native three-branch one-way joint CE"}},
        "condition_path": {"tsg_eeg": "EEG > full TSG-EEG five-window/five-depth router and raw heads > 1280D > Linear(1280,1024) > affine LayerNorm(eps=1e-6) > HIVE adapter once > IP projection > Turbo",
                           "tsg_teacher": "H14+B32+VAE through frozen HIVE vision_model, pre-adapter 1024D",
                           "frozen": "all visual teachers, priors, IP components, Turbo; teachers always eval",
                           "vieeg_common": "predicted branches pass through frozen differentiable vision_model",
                           "formal_inference": "EEG only; no paired true image or target feature read"},
        "selection": {"order": ["top1_desc", "mrr_desc", "epoch_asc", "config_order"],
                      "round_digits": 12, "development_repeats": 2, "full_panel_every_candidate": True},
        "sampling": SAMPLING, "formal_repeats": 10,
        "noise_keys": ["phase", "image_id", "repeat"],
        "noise_sharing": "all methods, subjects, training seeds, mean80 and all mean4 groups; train seeds separate",
        "generation_batches": {"development": 2, "formal": 10},
        "noise_evidence": "generator state before/after and actual initial+four ancestral draw shape/dtype/SHA",
        "shuffle": {"rng": "numpy.PCG64", "seed": 424242, "fixed_points": 0},
        "statistics": {"bootstrap_repeats": 10000, "confidence": .95,
                       "fixed_candidate_gallery": True, "equal_subject_weight": True,
                       "within_subject_bootstrap": "paired training seed and stimulus resampling",
                       "overall_bootstrap": "subject and stimulus resampling; seeds nested within sampled subject",
                       "aggregation": "repeat mean, then group mean for mean4, then five seed mean and sample SD(ddof=1)",
                       "metric_directions": {"higher": ["PixCorr", "SSIM", "Alex2", "Alex5", "Inception", "CLIP", "Top1", "Top5", "MRR"],
                                             "lower": ["EffNet correlation distance", "SwAV correlation distance", "mean_rank"]},
                       "retrieval": "official CLIP Pearson matrix; pessimistic ties; fixed 200-way; not class accuracy",
                       "two_way_identity": "(200-mean_rank)/199", "best_of": False},
        "retention": {"mean80": "all", "shuffle_mean80": "all", "mean4": {"group": 0, "repeat": 0},
                      "development": "selected config and epoch, both seeds and repeats",
                      "all_per_image_metrics_and_clip_features": True,
                      "development_models": "selected configuration and epoch for both dev seeds; retain all metadata, scores, hashes and selection evidence",
                      "formal_models": "all", "formal_metrics": "all retained"},
        "oracle": {"unique_priors": 4, "development": [165, 2], "formal": [200, 10]},
        "labels": {"tsg_eeg": "TSG-EEG + frozen HIVE-H14 prior variant",
                   "vieeg": "paper/release encoders with unified derived reconstruction"},
    })


def protocol_sha():
    return canonical_sha(scientific_protocol())


def route_config(route_id, config_id):
    route = ROUTES[route_id]
    return copy.deepcopy(next(c for c in route["configs"] if c["id"] == config_id))


def validate_config(config):
    if config.get("schema") != SCHEMA or config.get("protocol_sha256") != protocol_sha():
        raise ValueError("Campaign does not match the declared scientific protocol")
    return config
