"""Synthetic checks for independent groups and train-only screening transforms."""

import math

import pytest
from test_review_screen import query, sample, train

from polymermcp import screen
from polymermcp.domain import Problem


def test_equivalent_aromatic_repeat_bridges_family_and_source_before_splitting():
    rows = [sample(i) for i in range(7)]
    rows[0]["repeat_smiles"] = "*c1ccc(O*)cc1"
    rows[1].update(repeat_smiles="*OC1=CC=C(*)C=C1", related_families=["parent"])
    rows[2]["related_families"] = ["parent"]
    rows[3]["source"] = rows[2]["source"].copy()
    rows[4]["family_id"] = "s2"  # Not a source link.

    report = train(rows[::-1]).report
    assert report["group_counts"] == {"train": 1, "tune": 1, "calibrate": 1, "test": 1}
    joined = [ids for ids in report["splits"].values() if len(ids) > 1]
    assert joined == [["r00", "r01", "r02", "r03"]]
    rows[4]["material_id"] = rows[3]["material_id"]
    with pytest.raises(Problem) as exc:
        train(rows)
    assert exc.value.detail["code"] == "insufficient_groups"


def test_adjacent_training_masses_preserve_standardized_ridge_fit():
    rows = [sample(i) for i in range(40)]
    fit = train(rows).report["splits"]["train"]
    assert len(fit) == 20
    # Ten of each mass in train. Changing the spacing must not affect z = +/-1.
    for row in rows:
        if row["record_id"] in fit[:10]:
            row.update(mn_g_mol=10001, tg_K=350)
    reference = train(rows).report
    for row in rows:
        if row["mn_g_mol"] == 10001:
            row["mn_g_mol"] = math.nextafter(10000.0, math.inf)
    report = train(rows).report
    assert report["features"]["mn_g_mol"]["scale"] == math.ulp(10000.0) / 2
    assert report["baselines"]["ridge"] == reference["baselines"]["ridge"]


def test_supported_duplicates_cannot_replace_an_ineligible_calibration_group():
    rows = [sample(i) for i in range(41)]
    # Seed 1: r08 calibrates; r04 is issued and r00 is too short for training support.
    rows[40].update(repeat_smiles=rows[8]["repeat_smiles"][::-1], tg_K=330)
    rows[4]["tg_K"] = 340
    rows[0]["tg_K"] = 400
    report = train(rows).report
    assert report["calibration"] == {"n_groups": 9, "rank": 9, "radius_K": 30}
    assert report["baselines"]["median"]["test"]["mae_K"] == 28  # (100 + 40) / 5
    assert report["test"] == {
        "n": 4,
        "abstained": 1,
        "mae_K": 10,
        "rmse_K": 20,
        "coverage90": 0.75,
        "mean_width_K": 60,
    }

    # Inside the numeric box, but Cl is absent from train. Nine supported rows now
    # represent only eight independent calibration groups.
    rows[30]["repeat_smiles"] = "*NCCCC(Cl)CCCC*"
    model = train(rows)
    assert model.report["elements"] == report["elements"] == ["*", "C", "N"]
    assert model.report["features"] == report["features"]
    assert model.report["calibration"] == {"n_groups": 8, "rank": 9, "radius_K": None}
    assert model.report["test"] == {
        "n": 0,
        "abstained": 5,
        "mae_K": None,
        "rmse_K": None,
        "coverage90": None,
        "mean_width_K": None,
    }
    assert screen.predict(model, [query(rows[4]), query(rows[30])]) == [
        {"material_id": "m4", "status": "abstain", "reason": "insufficient_calibration"},
        {"material_id": "m30", "status": "abstain", "reason": "outside_training_domain"},
    ]
