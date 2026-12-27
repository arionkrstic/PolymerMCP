"""Public-API checks on synthetic homologues with a known 300 K baseline."""

import pytest

from polymermcp import screen
from polymermcp.domain import Problem


def sample(i):
    return {
        "record_id": f"r{i:02}",
        "material_id": f"m{i}",
        "family_id": f"f{i}",
        "conditions_id": "sim",
        "repeat_smiles": "*N" + "C" * (i + 1) + "*",
        "mn_g_mol": 10000,
        "dispersity": 1.5,
        "tg_K": 300,
        "source": {"id": f"s{i}", "revision": "v1", "kind": "simulated", "evidence_id": "recipe"},
    }


def train(rows):
    subsets = {}
    for row in rows:
        subsets.setdefault(row["source"]["id"], []).append(row)
    for subset in subsets.values():
        digest = screen.source_sha256(subset)
        for row in subset:
            row["source"]["sha256"] = digest
    return screen.train(rows, seed=1)


def query(row):
    return {
        k: row[k]
        for k in ("material_id", "conditions_id", "repeat_smiles", "mn_g_mol", "dispersity")
    }


def test_zero_map_cannot_make_a_duplicate_repeat_an_independent_group():
    rows = [sample(i) for i in range(4)]
    # Without the forbidden map this is r00, not a fourth independent repeat.
    rows[3]["repeat_smiles"] = "[*:0]NC*"
    with pytest.raises(Problem) as exc:
        train(rows)
    assert exc.value.detail["code"] == "unsupported_repeat"


def test_abstain_on_labels_even_if_rdkit_discards_them():
    model = train([sample(i) for i in range(40)])
    base = query(sample(3))
    repeats = ["[*:0]NCCCC*", "*N([H:1])CCCC*", "[0*]NCCCC*", "*N([H+])CCCC*"]
    assert screen.predict(model, [base | {"repeat_smiles": s} for s in repeats]) == [
        {"material_id": "m3", "status": "abstain", "reason": "invalid_descriptor"}
    ] * len(repeats)


def test_equivalent_spelling_at_training_mass_limit():
    model = train([sample(i) for i in range(40)])
    assert "r39" in model.report["splits"]["train"]
    base = query(sample(39))
    reverse = base | {"repeat_smiles": base["repeat_smiles"][::-1]}
    first, second = screen.predict(model, [base, reverse])
    assert first["status"] == "ok"
    assert second == first


def test_coverage_counts_inclusive_issued_endpoints_only():
    rows = [sample(i) for i in range(40)]
    # Seed 1: r08 calibrates the maximum error, r04 is supported test, r00 abstains.
    rows[8]["tg_K"] = 100.4
    rows[4]["tg_K"] = 499.6
    model = train(rows)
    assert model.report["calibration"] == {"n_groups": 9, "rank": 9, "radius_K": 199.6}
    assert "r04" in model.report["splits"]["test"]
    prediction = screen.predict(model, [query(rows[4])])[0]
    assert prediction["upper90"] == rows[4]["tg_K"]
    test = model.report["test"]
    assert (test["n"], test["abstained"]) == (4, 1)
    assert test["coverage90"] == 1.0


def test_ridge_calibration_and_test_use_the_same_estimates_as_predict():
    rows = [sample(i) for i in range(40)]
    for i, row in enumerate(rows):
        row.update(
            tg_K=10 + 10 * i, mn_g_mol=1000 + 300 * i + 3 * (i % 3), dispersity=1.5 + i / 100
        )
    model = train(rows)
    assert model.report["selected"] == "ridge"
    splits = model.report["splits"]
    # Perfect synthetic labels on issued rows: even one ulp matters at zero radius.
    for row in rows:
        if row["record_id"] in splits["calibrate"] + splits["test"]:
            prediction = screen.predict(model, [query(row)])[0]
            if prediction["status"] == "ok":
                row["tg_K"] = prediction["estimate"]
    report = train(rows).report
    assert report["calibration"]["radius_K"] == 0
    assert report["test"]["coverage90"] == 1
    assert report["test"]["mae_K"] == 0


def test_source_family_bridge_contributes_one_supported_maximum():
    rows = [sample(i) for i in range(43)]
    rows[40].update(source=rows[8]["source"], repeat_smiles="*CNCC*", tg_K=310)
    rows[41].update(related_families=["f40"], repeat_smiles="*CCNCC*", tg_K=350)
    rows[42].update(source=rows[41]["source"], repeat_smiles="*CCNCCC*", tg_K=400, mn_g_mol=10001)
    model = train(rows)
    assert {"r08", "r40", "r41", "r42"} <= set(model.report["splits"]["calibrate"])
    # r42 is outside the constant training Mn; r01 is too short. Nine groups remain.
    assert model.report["calibration"] == {"n_groups": 9, "rank": 9, "radius_K": 50}
    rows[30]["mn_g_mol"] = 10001
    small = train(rows)
    assert small.report["calibration"] == {"n_groups": 8, "rank": 9, "radius_K": None}
    assert small.report["test"]["coverage90"] is None
    assert screen.predict(small, [query(rows[41]), query(rows[42])]) == [
        {"material_id": "m41", "status": "abstain", "reason": "insufficient_calibration"},
        {"material_id": "m42", "status": "abstain", "reason": "outside_training_domain"},
    ]
