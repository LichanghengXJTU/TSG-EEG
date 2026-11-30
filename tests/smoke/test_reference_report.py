from pathlib import Path

import pytest

from tsgeeg.runtime.report import aggregate, verify_reference

ROOT = Path(__file__).resolve().parents[2]


def test_reference_tables_recompute():
    result = verify_reference(ROOT / "results/per_subject_seed")
    assert len(result["retrieval"]) == 30
    assert len(result["grid_ablation"]) == 30
    assert len(result["reconstruction"]) == 6
    assert all(r["cells"] == 50 and r["complete"] for rows in result.values() for r in rows)


def test_duplicate_and_incomplete_results_are_rejected():
    row = {"subject": "8", "seed": "2025", "method": "tsg_eeg", "top1": ".9"}
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate([row, row], ["method"], ["top1"])
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate([row], ["method"], ["top1"])
    assert aggregate([row], ["method"], ["top1"], complete=False)[0]["complete"] is False
