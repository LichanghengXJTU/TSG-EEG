from copy import deepcopy
from pathlib import Path
import sys

import pytest

from tsgeeg.reconstruction.protocol import DEV_SEEDS, EPOCHS, ROUTES, protocol_sha
from tsgeeg.reconstruction.selection import choose


def rows():
    route = "tsg_eeg_g63_main"
    return [{"complete": True, "route_id": route, "subject": 8, "phase": "development",
             "seed": seed, "epoch": epoch, "config_id": c["id"], "num_stimuli": 165, "num_repeats": 2,
             "protocol_sha256": protocol_sha(), "identity": {"clip_165way_top1": .1, "clip_165way_mrr": .2}}
            for c in ROUTES[route]["configs"] for seed in DEV_SEEDS for epoch in EPOCHS]


def test_top1_is_primary_even_when_mrr_prefers_another_model():
    values = rows()
    for row in values:
        if row["config_id"] == "c2" and row["epoch"] == 20:
            row["identity"] = {"clip_165way_top1": .2, "clip_165way_mrr": .21}
        if row["config_id"] == "c1" and row["epoch"] == 1:
            row["identity"] = {"clip_165way_top1": .19, "clip_165way_mrr": .99}
    selected = choose(values, "tsg_eeg_g63_main", 8)
    assert (selected["config_id"], selected["selected_epoch"]) == ("c2", 20)
    assert selected["candidate_count"] == 48 and selected["scheduler_horizon"] == 80


def test_ties_use_mrr_then_earlier_epoch_then_fixed_config_order():
    values = rows()
    assert choose(values, "tsg_eeg_g63_main", 8)["config_id"] == "c0"
    for row in values:
        if row["config_id"] in ("c1", "c2") and row["epoch"] in (2, 5):
            row["identity"]["clip_165way_mrr"] = .3
    selected = choose(values, "tsg_eeg_g63_main", 8)
    assert (selected["config_id"], selected["selected_epoch"]) == ("c1", 2)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong_panel", "test", "incomplete", "nan"])
def test_selection_rejects_incomplete_or_mixed_candidates(damage):
    values = rows()
    if damage == "missing": values.pop()
    if damage == "duplicate": values.append(deepcopy(values[0]))
    if damage == "wrong_panel": values[0]["num_stimuli"] = 32
    if damage == "test": values[0]["phase"] = "formal"
    if damage == "incomplete": values[0]["complete"] = False
    if damage == "nan": values[0]["identity"]["clip_165way_top1"] = float("nan")
    with pytest.raises(ValueError): choose(values, "tsg_eeg_g63_main", 8)
