import copy

import pytest

from tsgeeg.retrieval.campaign import (build_coarse_campaign, build_development_campaign,
    build_formal_campaign, build_official_hpo_campaign, make_selection_lock,
    seal, validate_campaign, validate_selection_lock)
from tsgeeg.retrieval.campaign import select_development, select_official_hpo
from tsgeeg.retrieval.protocols import COARSE_HPARAMS, SUBJECTS


def lock(official_eta=.1):
    strict = [{"target_subject": s, "hparams": dict(COARSE_HPARAMS), "epoch": 3,
               "selection_scope": "development"} for s in SUBJECTS]
    official = [{"target_subject": s, "hparams": {**COARSE_HPARAMS, "eta": official_eta},
                 "epoch": 7, "selection_scope": "official"} for s in SUBJECTS]
    return make_selection_lock(strict, official)


def test_coarse_exact_counts_and_official_fixed_recipe():
    result = build_coarse_campaign()
    assert result["base_fit_count"] == 325
    assert result["gate_fit_count"] == 50
    assert result["task_counts"] == {"evaluate": 100, "train_A": 325,
        "train_B": 325, "train_C": 50}
    assert result["cell_count"] == 300
    assert {t["data_scope"] for t in result["tasks"]} == {"refit"}
    assert {t["selection_scope"] for t in result["tasks"] if t["kind"] == "evaluate"} == {"official"}
    assert result["content_sha256"] == build_coarse_campaign()["content_sha256"]
    altered = copy.deepcopy(result)
    altered["tasks"][0]["data_scope"] = "development"
    altered["tasks"][0] = seal(altered["tasks"][0])
    with pytest.raises(ValueError, match="refit training"):
        validate_campaign(seal(altered))


def test_development_true_nested_oof_and_eta_reuses_c():
    one = dict(COARSE_HPARAMS)
    two = {**one, "eta": .3}
    result = build_development_campaign(configurations=[one, two])
    assert result["task_counts"]["train_A"] == 175
    assert result["task_counts"]["train_B"] == 175
    assert result["task_counts"]["train_C"] == 45
    assert "utility" not in result["task_counts"]
    assert {len(t["source_subjects"]) for t in result["tasks"] if t["kind"] == "train_B"} == {1, 7, 8}
    lookup = {t["task_id"]: t for t in result["tasks"]}
    cohorts = set()
    for task in result["tasks"]:
        if task["kind"] == "train_C":
            assert task["train_config"] == {"eta_train": .1}
            assert len(task["teacher_pairs"]) == 8
            for pair in task["teacher_pairs"]:
                teacher = lookup[pair["teacher_task_id"]]
                assert set(teacher["source_subjects"]) == set(task["source_subjects"]) - {pair["heldout_subject"]}
                cohorts.add(tuple(teacher["source_subjects"]))
    assert len(cohorts) == 120
    for task in result["tasks"]:
        if task["kind"] != "evaluate":
            continue
        for route in task["selector_routes"]:
            assert route["target_subject"] not in task["source_subjects"]
            assert task["selection_scope"] == "development"


def test_official_hpo_requires_strict_lock_and_8_9_oof():
    selection = lock()
    result = build_official_hpo_campaign(selection, configurations=[COARSE_HPARAMS])
    assert result["base_fit_count"] == 55
    assert result["gate_fit_count"] == 10
    assert {len(t["source_subjects"]) for t in result["tasks"] if t["kind"] == "train_B"} == {8, 9}
    assert all(r["selector"] == "eegit_leak" for t in result["tasks"] if t["kind"] == "evaluate" for r in t["selector_routes"])
    bad = dict(selection, search_seed=2025)
    with pytest.raises(ValueError):
        build_official_hpo_campaign(seal(bad))


def test_formal_300_routes_share_fit_and_eta_never_retrains():
    result = build_formal_campaign(lock(official_eta=.3))
    assert result["cell_count"] == 300
    assert result["base_fit_count"] == 325
    assert result["gate_fit_count"] == 50
    assert result["task_counts"]["evaluate"] == 150
    for cell in result["cells"]:
        domain = cell["checkpoint_epochs"]
        if cell["selector"] == "nb_intra":
            assert domain == list(range(1, 11))
        elif cell["selector"] in {"nb_inter", "eegit_leak"}:
            assert domain == list(range(1, 16))
        elif cell["selector"] == "strict_loso":
            assert domain == [3]
        else:
            assert domain == [10]


def test_nb_cannot_reselect_eta_and_teacher_cannot_include_held_subject():
    bad = copy.deepcopy(lock())
    row = next(r for r in bad["selections"] if r["selector"] == "nb_inter")
    row["hparams"]["eta"] = .3
    with pytest.raises(ValueError):
        validate_selection_lock(seal(bad))
    bad = build_coarse_campaign(seeds=[2025])
    task = next(t for t in bad["tasks"] if t["kind"] == "train_C")
    task["teacher_pairs"][0]["heldout_subject"] = next(s for s in SUBJECTS if s not in task["source_subjects"])
    task.update(seal(task))
    with pytest.raises(ValueError, match="subject OOF"):
        validate_campaign(seal(bad))


def test_complete_scoped_observations_produce_both_selection_locks():
    def observations(manifest):
        return [{"task_id": t["task_id"], "epoch": epoch, "stage": t["stage"],
                 "seed": t["seed"], "evaluation_subject": t["evaluation_subject"],
                 "selection_scope": t["selection_scope"],
                 "metrics": {"mrr": .75 if t["stage"] == "B" else .25+epoch*.001,
                             "top1": .4 if epoch == 2 else .2}}
                for t in manifest["tasks"] if t["kind"] == "evaluate" for epoch in t["checkpoint_epochs"]]
    development = build_development_campaign(configurations=[COARSE_HPARAMS])
    records = observations(development)
    strict = select_development(development, records)
    assert len(strict["selections"]) == 50
    assert all(r["epoch"] == 15 for r in strict["strict_winners"])
    with pytest.raises(ValueError, match="Every candidate"):
        select_development(development, records[:-1])
    official = build_official_hpo_campaign(strict, configurations=[COARSE_HPARAMS])
    complete = select_official_hpo(official, observations(official), strict)
    assert len(complete["selections"]) == 60
    assert all(r["epoch"] == 2 for r in complete["eegit_winners"])
    assert build_formal_campaign(complete)["cell_count"] == 300


def test_score_retention_matches_phase_and_is_sealed_in_evaluate_identity():
    coarse = build_coarse_campaign(seeds=[2025])
    development = build_development_campaign(configurations=[COARSE_HPARAMS])
    official = build_official_hpo_campaign(lock(), configurations=[COARSE_HPARAMS])
    formal = build_formal_campaign(lock())
    for manifest, expected in ((coarse, True), (development, False), (official, False), (formal, True)):
        assert all(t['save_scores'] is expected for t in manifest['tasks'] if t['kind'] == 'evaluate')
        bad = copy.deepcopy(manifest)
        task = next(t for t in bad['tasks'] if t['kind'] == 'evaluate')
        task['save_scores'] = not expected
        task.update(seal(task))
        with pytest.raises(ValueError, match='score retention'):
            validate_campaign(seal(bad))


def test_coarse_and_formal_are_independent_full_budget_phases():
    coarse, formal = build_coarse_campaign(), build_formal_campaign(lock())
    assert not {t["task_id"] for t in coarse["tasks"]} & {t["task_id"] for t in formal["tasks"]}
    assert all(c["configuration_selection_scope"] == "fixed" for c in coarse["cells"])
    assert all(c["checkpoint_epochs"] == [15] for c in coarse["cells"] if c["selector"] == "strict_loso")
    for t in coarse["tasks"]:
        if t["kind"].startswith("train_"):
            assert t["epochs"] == {"A": 25, "B": 10, "C": 15}[t["stage"]]
        elif t["kind"] == "evaluate":
            assert t["checkpoint_epochs"] == list(range(1, 11 if t["stage"] == "B" else 16))


def test_grid_identity_changes_tasks_but_not_scientific_counts_or_data_splits():
    from tsgeeg.retrieval.protocols import DATA_CONTRACT
    manifests = [build_development_campaign(grid_size=size, configurations=[COARSE_HPARAMS])
                 for size in (3, 4, 5, 6, 10)]
    assert all(m['task_counts'] == manifests[0]['task_counts'] for m in manifests)
    seen = set()
    for size, manifest in zip((3, 4, 5, 6, 10), manifests):
        ids = {t['task_id'] for t in manifest['tasks']}
        assert not seen & ids
        seen |= ids
        assert manifest['grid_spec']['grid_size'] == size
        assert all(t['grid_spec'] == manifest['grid_spec'] for t in manifest['tasks'])
        assert all(t['model_config']['grid_size'] == size for t in manifest['tasks'])
        assert manifest['data_contract']['development_train_images'] == 13240
    assert DATA_CONTRACT['cell_grid'] == [5, 5]
    assert DATA_CONTRACT['clip_blocks'] == [6, 11, 16, 24, 32]


def test_selection_lock_cannot_cross_grid_sizes():
    strict = [{'target_subject': s, 'hparams': dict(COARSE_HPARAMS), 'epoch': 3,
               'selection_scope': 'development'} for s in SUBJECTS]
    selection = make_selection_lock(strict, grid_size=3)
    with pytest.raises(ValueError, match='grid mismatch'):
        build_official_hpo_campaign(selection, configurations=[COARSE_HPARAMS], grid_size=4)
    manifest = build_official_hpo_campaign(selection, configurations=[COARSE_HPARAMS], grid_size=3)
    assert manifest['grid_spec'] == selection['grid_spec']
