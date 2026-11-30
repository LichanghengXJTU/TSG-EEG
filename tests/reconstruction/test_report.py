"""Statistical units, paired resampling, and evidence-completeness gates."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest


from tsgeeg.reconstruction.evaluate import METRICS, identity_rows
from tsgeeg.reconstruction.io import atomic_json, canonical_sha, read_json, sha
from tsgeeg.reconstruction.protocol import FORMAL_SEEDS, ROUTES, SCHEMA, SUBJECTS, protocol_sha
from tsgeeg.reconstruction.report import (AGGREGATIONS, METRIC_NAMES, Evaluation, aggregate_evaluations, gallery,
                              load_evaluation, overall_report, paired_bootstrap, subject_report, summarize)


def test_bootstrap_is_paired_across_methods_and_aggregations():
    rng = np.random.default_rng(71)
    base = rng.normal(size=(1, 1, 1, 5, 200, 2))
    cube = np.broadcast_to(base, (1, 2, 3, 5, 200, 2)).copy()
    cube[:, 1] += 7
    cube[:, :, 1] -= 3
    samples = paired_bootstrap(cube, repeats=10000)
    np.testing.assert_allclose(samples[:, 1] - samples[:, 0], 7, atol=1e-13)
    np.testing.assert_allclose(samples[:, :, 1] - samples[:, :, 0], -3, atol=1e-13)
    # BLAS reduction order can differ across platforms for equal slices.
    np.testing.assert_allclose(samples[:, :, 0], samples[:, :, 2], rtol=0, atol=1e-13)
    # The Monte Carlo interval collapses exactly for a paired constant effect,
    # despite substantial between-image and between-seed baseline variability.
    bounds = np.quantile(samples[:, 1, 0] - samples[:, 0, 0], [.025, .975], axis=0)
    np.testing.assert_allclose(bounds, 7, atol=1e-13)


def test_nested_subject_bootstrap_matches_direct_sampling_and_is_block_invariant():
    cube = np.random.default_rng(110).normal(size=(3, 2, 2, 5, 7, 2))
    actual = paired_bootstrap(cube, repeats=30, seed=99, block_size=7)
    rng = np.random.Generator(np.random.PCG64(99))
    expected = []
    for _ in range(30):
        selected_subjects = rng.integers(3, size=3)
        selected_seeds = [rng.integers(5, size=5) for _ in selected_subjects]
        images = rng.integers(7, size=7)
        # Direct averaging of nested sampling slots is independent of the
        # weighted linear algebra used by the implementation.
        slots = [np.take(np.take(cube[subject], seeds, axis=2), images, axis=3).mean(axis=(2, 3))
                 for subject, seeds in zip(selected_subjects, selected_seeds)]
        expected.append(np.mean(slots, axis=0))
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(actual, paired_bootstrap(cube, repeats=30, seed=99, block_size=11), atol=1e-14)


def test_sample_sd_is_across_five_training_seeds_not_repeat_image_rows():
    cube = np.zeros((2, 1, 3, 5, 200, len(METRIC_NAMES)))
    cube[0] = np.arange(5)[None, None, :, None, None]
    cube[1] = cube[0] + 10
    bootstrap = paired_bootstrap(cube, repeats=50)
    result, _ = summarize(cube, bootstrap, ["example"])
    row = result["example"]["mean80"][METRIC_NAMES[0]]
    assert row["mean"] == 7
    assert row["sample_sd_seeds"] == pytest.approx(np.std(np.arange(5), ddof=1))
    assert row["sample_sd_subjects"] == pytest.approx(np.std([2, 12], ddof=1))
    assert list(row["per_seed"].values()) == [5, 6, 7, 8, 9]


def test_mean4_uses_all_twenty_groups_and_all_ten_repeats():
    arrays = []
    for group in range(20):
        value = np.zeros((10, 200, len(METRIC_NAMES)))
        value[:] = group + np.arange(10)[:, None, None]
        arrays.append(value)
    result = aggregate_evaluations(arrays, "mean4")
    np.testing.assert_array_equal(result, np.full((200, len(METRIC_NAMES)), 9.5 + 4.5))
    with pytest.raises(ValueError, match="Missing required mean4 groups"):
        aggregate_evaluations(arrays[:-1], "mean4")
    with pytest.raises(ValueError, match="all repeats"):
        aggregate_evaluations([arrays[0][:-1]], "mean80")


def _evaluation(root, *, determinism=None):
    directory = root / "evaluation"
    directory.mkdir(parents=True)
    ids = [f"image-{i:03d}" for i in range(200)]
    binding = {"ordered_ids": ids, "phase": "formal", "repeats": 10, "protocol_sha256": protocol_sha(),
               "route": "hive_h14_g63", "subject": 8, "train_seed": 2025, "aggregation": "mean80", "group": None,
               "oracle_prior": None, "model_sha256": "weights-sha", "checkpoint_sha256": "metadata-sha"}
    manifest = {"complete": True, "protocol_sha256": protocol_sha(), "binding_sha256": canonical_sha(binding),
                "num_stimuli": 200, "num_repeats": 10, "num_images": 2000,
                "images": [{"index": i, "repeat": r, "image_id": ids[i], "path": f"retired/{i}-{r}.png", "sha256": "old-png-sha"}
                           for i in range(200) for r in range(10)]}
    atomic_json(root / "binding.json", binding)
    atomic_json(root / "manifest.json", manifest)
    provenance = {"generation_binding_sha256": canonical_sha(binding), "generation_manifest_sha256": sha(root / "manifest.json"),
                  "candidate_count": 200, "num_repeats": 10, "protocol_sha256": protocol_sha(),
                  "ground_truth": [{"index": i, "image_id": item, "sha256": f"gt-{i}"} for i, item in enumerate(ids)],
                  "assets": {"clip": "weights"}, "versions": {"numpy": np.__version__}, "implementation_sha256": "evaluator-code",
                  "determinism": determinism if determinism is not None else {"cudnn_deterministic": True}}
    atomic_json(directory / "provenance.json", provenance)
    files = [{"path": "provenance.json", "sha256": sha(directory / "provenance.json")}]
    collected = []
    for repeat in range(10):
        ranks = np.roll(np.arange(1, 201), repeat)
        arrays = {metric: np.linspace(.1, .8, 200) for metric in METRICS}
        arrays["eval_clip"] = (200 - ranks) / 199
        arrays.update({f"clip_200way_{key}": value for key, value in identity_rows(ranks).items()})
        arrays["clip_ranks"] = ranks
        archive = directory / f"repeat-{repeat:02d}-per-image.npz"
        np.savez_compressed(archive, **arrays)
        metrics, identity = ({name: float(arrays[name].mean()) for name in METRICS},
                             {name: float(arrays[name].mean()) for name in METRIC_NAMES if name not in METRICS})
        record = {"repeat": repeat, "binding_sha256": canonical_sha(provenance), "arrays_sha256": sha(archive),
                  "metrics": metrics, "identity": identity}
        destination = directory / f"repeat-{repeat:02d}.json"
        atomic_json(destination, record)
        files.extend({"path": p.name, "sha256": sha(p)} for p in (destination, archive))
        collected.append(np.stack([arrays[name] for name in METRIC_NAMES], axis=-1))
    summary = {"complete": True, "protocol_sha256": protocol_sha(), "generation_manifest_sha256": sha(root / "manifest.json"),
               "num_stimuli": 200, "num_repeats": 10, "route_id": binding["route"], "subject": 8, "seed": 2025, "phase": "formal",
               "aggregation": "mean80", "group": None, "oracle_prior": None, "model_sha256": "weights-sha",
               "checkpoint_metadata_sha256": "metadata-sha", "files": files,
               "metrics": metrics, "identity": identity}
    atomic_json(directory / "summary.json", summary)
    return ids, np.stack(collected)


def test_report_reader_uses_retained_metrics_even_when_all_pngs_are_absent(tmp_path):
    ids, expected = _evaluation(tmp_path)
    assert not list(tmp_path.rglob("*.png"))
    observed = load_evaluation(tmp_path, ids)
    np.testing.assert_array_equal(observed.values, expected)
    assert observed.values.shape == (10, 200, 12)
    # 2-way scores survive unchanged; they are not replaced with 200-way Top1.
    assert observed.values[:, :, METRIC_NAMES.index("eval_clip")].mean() == pytest.approx(.5)
    assert observed.values[:, :, METRIC_NAMES.index("clip_200way_top1")].mean() == pytest.approx(.005)


def test_backend_determinism_changes_evaluator_identity_and_blocks_comparison(tmp_path, monkeypatch):
    import tsgeeg.reconstruction.report as module
    ids, _ = _evaluation(tmp_path/'a', determinism={"cudnn_deterministic": True})
    _evaluation(tmp_path/'b', determinism={"cudnn_deterministic": False})
    first = load_evaluation(tmp_path/'a', ids)
    second = load_evaluation(tmp_path/'b', ids)
    assert first.evaluator_identity != second.evaluator_identity
    # Exercise the publication gate with equal numbers but unequal backends;
    # identical scores cannot make the two evaluator contracts interchangeable.
    first.binding = second.binding = {}
    monkeypatch.setattr(module, '_model_evidence', lambda *args: ({}, {}))
    monkeypatch.setattr(module, 'load_evaluation', lambda *args, **kwargs:
                        second if kwargs['expected'].get('route') == 'tsg_eeg_g63_main' else first)
    config = _config(tmp_path/'comparison')
    with pytest.raises(ValueError, match='backend determinism'):
        subject_report(config, 8)
    assert read_json(Path(config['root'])/'reports/sub-08/status.json')['complete'] is False


def test_report_reader_rejects_missing_repeat_even_if_summary_claims_complete(tmp_path):
    ids, _ = _evaluation(tmp_path)
    (tmp_path / "evaluation/repeat-09-per-image.npz").unlink()
    with pytest.raises(ValueError, match="Missing or escaping"):
        load_evaluation(tmp_path, ids)


def test_report_reader_rejects_changed_metrics_and_reordered_gallery(tmp_path):
    ids, _ = _evaluation(tmp_path)
    with pytest.raises(ValueError, match="Incomplete, reordered"):
        load_evaluation(tmp_path, ids[::-1])
    with (tmp_path / "evaluation/repeat-00-per-image.npz").open("ab") as handle:
        handle.write(b"altered")
    with pytest.raises(ValueError, match="Changed per-image"):
        load_evaluation(tmp_path, ids)


def _config(tmp_path):
    data = tmp_path / "data/shared"
    data.mkdir(parents=True)
    atomic_json(data / "official_ids.json", [f"image-{i:03d}" for i in range(200)])
    return {"schema": SCHEMA, "protocol_sha256": protocol_sha(), "root": str(tmp_path / "campaign"),
            "data_root": str(tmp_path / "data"), "release_sha256": "release", "assets_sha256": "assets"}


def test_incomplete_subject_cannot_publish_complete_report(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(FileNotFoundError):
        subject_report(config, 8)
    output = Path(config["root"]) / "reports/sub-08"
    assert not (output / "report.json").exists()
    assert read_json(output / "status.json")["complete"] is False


def test_overall_requires_all_ten_complete_subject_reports(tmp_path):
    config = _config(tmp_path)
    # Nine complete bound artifacts must still not produce a ten-subject report.
    cube = np.zeros((1, len(ROUTES), 3, 5, 200, len(METRIC_NAMES)))
    oracle = np.zeros((4, 200, len(METRIC_NAMES)))
    for subject in SUBJECTS[:-1]:
        directory = Path(config["root"]) / "reports" / f"sub-{subject:02d}"
        directory.mkdir(parents=True)
        np.savez_compressed(directory / "per-image.npz", values=cube, oracle=oracle)
        report = {"complete": True, "scope": "subject", "subjects": [subject], "protocol_sha256": protocol_sha(),
                  "release_sha256": "release", "assets_sha256": "assets", "routes": list(ROUTES),
                  "formal_seeds": list(FORMAL_SEEDS), "aggregations": list(AGGREGATIONS),
                  "ordered_ids": [f"image-{i:03d}" for i in range(200)], "evaluator_identity": "same-evaluator",
                  "oracle_keys": ["hive_h14", "hive_rn50", "vieeg_paper", "vieeg_release"],
                  "per_image": {"path": "per-image.npz", "sha256": sha(directory / "per-image.npz"), "metric_order": list(METRIC_NAMES)}}
        atomic_json(directory / "report.json", report)
        atomic_json(directory / "status.json", {"complete": True, "report_sha256": sha(directory / "report.json")})
    with pytest.raises(FileNotFoundError):
        overall_report(config)
    output = Path(config["root"]) / "reports/overall"
    assert not (output / "report.json").exists()
    assert read_json(output / "status.json")["complete"] is False
    assert read_json(output / "status.json")["complete_subjects"] == 9


def test_gallery_includes_all_200_in_fixed_order_and_only_retained_views(tmp_path):
    ids = [f"image-{i:03d}" for i in range(200)]
    gt = tmp_path / "gt"
    gt.mkdir()
    source = tmp_path / "generated"
    source.mkdir()
    ground_truth, rows = [], []
    for index, image in enumerate(ids):
        real = gt / f"{image}.png"
        real.write_bytes(f"ground truth {index}".encode())
        fake = source / f"{image}.png"
        fake.write_bytes(f"reconstruction {index}".encode())
        ground_truth.append({"index": index, "image_id": image, "sha256": sha(real)})
        rows.append({"index": index, "image_id": image, "repeat": 0, "path": fake.name, "sha256": sha(fake)})
    retained = {}
    for route in ROUTES:
        for aggregation in AGGREGATIONS:
            retained[(route, aggregation)] = Evaluation(np.empty(0),
                {"train_seed": 2025, "route": route, "aggregation": aggregation,
                 "group": 0 if aggregation == "mean4" else None},
                {"images": rows}, {"generation_root": str(source)}, "fixed-evaluator", ground_truth)
    output = tmp_path / "report/gallery.html"
    record = gallery({"gt_root": str(gt)}, 8, ids, output, retained)
    text = output.read_text()
    assert record["rows"] == 200 and len(record["retained_images"]) == 200 * 3 * len(ROUTES)
    assert text.count("<tr><td>") == 600
    assert text.index("000<br>image-000") < text.index("199<br>image-199")
    assert "repeat-01" not in text and "group-01" not in text
    (gt / "image-199.png").write_bytes(b"changed ground truth")
    with pytest.raises(ValueError, match="Gallery ground truth differs"):
        gallery({"gt_root": str(gt)}, 8, ids, output, retained)
