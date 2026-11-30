import pytest

from tsgeeg.retrieval.protocols import (COARSE_HPARAMS, candidate_grid, checkpoint_domain,
    checkpoint_key, config_id, select_strict_joint, validate_hparams)


def candidate(epoch, w=.72, l=.28, top1=.17, **h):
    params = {**COARSE_HPARAMS, **h}
    return {"config_id": config_id(params), "hparams": params, "epoch": epoch,
            "metrics": {"within_mrr": w, "loso_mrr": l, "loso_top1": top1}}


def test_frozen_grid_and_explicit_recipe():
    grid = candidate_grid()
    assert len(grid) == len({x["config_id"] for x in grid}) == 162
    assert sum(x["hparams"]["eta"] == 0 for x in grid) == 27
    with pytest.raises(ValueError):
        validate_hparams({"lr_a": .0005})
    with pytest.raises(ValueError):
        validate_hparams({**COARSE_HPARAMS, "eta": .2})


def test_joint_guard_window_and_within_priority():
    candidates = [candidate(1, w=.69, l=.5), candidate(2, w=.71, l=.28),
                  candidate(3, w=.74, l=.278), candidate(4, w=.80, l=.277)]
    winner = select_strict_joint(candidates)
    assert winner["epoch"] == 3
    assert not winner["selection_decision"]["fallback"]
    fallback = select_strict_joint([candidate(1, w=.60, l=.4), candidate(2, w=.65, l=.2)])
    assert fallback["epoch"] == 2
    assert fallback["selection_decision"]["fallback"]


def test_strict_rejects_official_and_c0():
    for row in [{**candidate(1), "selection_scope": "official"}, candidate(0)]:
        with pytest.raises(ValueError):
            select_strict_joint([row])


def test_selector_domains_and_native_ce_no_mrr_tie_break():
    assert checkpoint_domain("nb_intra") == tuple(range(1, 11))
    assert checkpoint_domain("nb_inter") == tuple(range(1, 16))
    assert checkpoint_domain("strict_loso", strict_epoch=7) == (7,)
    assert checkpoint_domain("eegit_intra") == (10,)
    early = {"epoch": 1, "metrics": {"top1": .2, "mrr": .25, "nb_loss": 3.0}}
    late = {"epoch": 2, "metrics": {"top1": .2, "mrr": .5, "nb_loss": 2.9}}
    assert checkpoint_key("eegit_leak", early, COARSE_HPARAMS) < checkpoint_key("eegit_leak", late, COARSE_HPARAMS)
    assert checkpoint_key("nb_inter", late, COARSE_HPARAMS) < checkpoint_key("nb_inter", early, COARSE_HPARAMS)


def test_joint_ties_use_epoch_then_lr_tuple_then_eta():
    candidates = [candidate(2, eta=0), candidate(1, eta=.1), candidate(1, eta=.01)]
    assert select_strict_joint(candidates)["hparams"]["eta"] == .01
