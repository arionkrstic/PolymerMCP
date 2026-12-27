import hashlib
import json
import math
from statistics import mean, median, pstdev

import pytest

from polymermcp import screen
from polymermcp.domain import Problem


def pin(rows):
    for sid in {r["source"]["id"] for r in rows}:
        subset = [r for r in rows if r["source"]["id"] == sid]
        ordered = sorted(subset, key=lambda r: r["record_id"])
        payload = [{k: v for k, v in r.items() if k != "source"} for r in ordered]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode()).hexdigest()
        for r in subset:
            r["source"]["sha256"] = digest
    return rows


def synthetic(n=96):
    rows = []
    for i in range(n):
        chain = "".join("CO"[(i >> j) & 1] + "C" for j in range(7))
        rows.append(
            {
                "record_id": f"r{i}",
                "material_id": f"m{i}",
                "family_id": f"f{i}",
                "conditions_id": "sim1",
                "repeat_smiles": f"*C{chain}N*",
                "mn_g_mol": 10000 + 100 * i,
                "dispersity": 1.5,
                "tg_K": 250 + 2 * i + i % 3,
                "source": {
                    "id": f"s{i}",
                    "revision": "v1",
                    "kind": "simulated",
                    "evidence_id": "generator_v1",
                },
            }
        )
    return pin(rows)


def query(row):
    return {
        k: row[k]
        for k in ("material_id", "conditions_id", "repeat_smiles", "mn_g_mol", "dispersity")
    }


def partition(model, rows, name):
    ids = model.report["splits"][name]
    return [r for r in rows if r["record_id"] in ids]


def test_pinned_local_subset_and_evidence():
    rows = synthetic(12)
    for row in rows:
        row["source"]["kind"] = "authorized"
    rows[1]["source"] = rows[0]["source"].copy()
    pin(rows)
    assert screen.source_sha256(rows[1::-1]) == rows[0]["source"]["sha256"]
    model = screen.train(rows)
    assert model.report["sources"]["s0"] == rows[0]["source"]
    with pytest.raises(Problem):
        screen.train(rows[1:])
    rows[0]["tg_K"] += 1
    with pytest.raises(Problem):
        screen.train(rows)


@pytest.mark.parametrize(
    "change", [{"kind": "download"}, {"evidence_id": ""}, {"revision": ""}, {"sha256": "latest"}]
)
def test_reject_unpinned_or_unattested(change):
    rows = synthetic(8)
    rows[0]["source"].update(change)
    with pytest.raises(Problem):
        screen.train(rows)


@pytest.mark.parametrize(
    "change",
    [
        {"record_id": "r1"},
        {"conditions_id": "other"},
        {"tg_K": -1},
        {"tg_K": True},
        {"repeat_smiles": "CC"},
        {"mn_g_mol": 0},
        {"dispersity": 0.99},
        {"leaked_target": 300},
    ],
)
def test_reject_invalid_data(change):
    rows = synthetic(12)
    rows[0].update(change)
    with pytest.raises(Problem):
        screen.train(pin(rows))


def test_transitive_groups_and_order_independence():
    rows = synthetic(48)
    rows[1]["source"] = rows[0]["source"].copy()
    rows[2]["family_id"] = "f1"
    rows[2]["related_families"] = ["parent"]
    rows[3]["related_families"] = ["parent", "f4"]
    rows[5]["material_id"] = "m4"
    rows[6]["repeat_smiles"] = rows[5]["repeat_smiles"][::-1]
    rows[6]["group_id"] = rows[7]["group_id"] = "batch"
    pin(rows)
    report = screen.train(rows, seed=12).report
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert screen.train(rows[::-1], seed=12).report == report
    splits = report["splits"]
    assert set(splits) == {"train", "tune", "calibrate", "test"}
    assert all(splits.values())
    assert sorted(i for fold in splits.values() for i in fold) == sorted(
        r["record_id"] for r in rows
    )
    assert any({f"r{i}" for i in range(8)} <= set(ids) for ids in splits.values())
    assert screen.train(rows, seed=13).report["splits"] != splits
    with pytest.raises(Problem):
        screen.train(pin([r | {"family_id": "one"} for r in rows]))


def test_train_only_features_and_untouched_test_set():
    rows = synthetic()
    model = screen.train(rows)
    report = model.report
    train = partition(model, rows, "train")
    features = report["features"]
    x = [r["mn_g_mol"] for r in train]
    assert features["mn_g_mol"]["mean"] == pytest.approx(mean(x))
    assert features["mn_g_mol"]["scale"] == pytest.approx(pstdev(x))
    assert features["repeat_mass_Da"]["max"] > features["repeat_mass_Da"]["min"]
    assert features["dispersity"]["scale"] == 1
    for r in partition(model, rows, "test"):
        r["tg_K"] += 500
        r["mn_g_mol"] += 100000
    changed = screen.train(pin(rows))
    for key in ("features", "selected", "calibration", "splits"):
        assert changed.report[key] == report[key]
    assert changed.report["test"]["coverage90"] is None
    assert screen.predict(model, [query(train[0])]) == screen.predict(changed, [query(train[0])])
    for name in ("tune", "calibrate"):
        for r in partition(model, rows, name):
            r["mn_g_mol"] += 100000
    assert screen.train(pin(rows)).report["features"] == features


def test_physical_metrics_and_intervals():
    rows = synthetic()
    model = screen.train(rows)
    report = model.report
    train = partition(model, rows, "train")
    test = partition(model, rows, "test")
    center = median(r["tg_K"] for r in train)
    errors = [abs(center - r["tg_K"]) for r in test]
    baselines = report["baselines"]
    assert {"median", "ridge"} <= baselines.keys()
    assert baselines["median"]["test"]["mae_K"] == pytest.approx(mean(errors))
    assert baselines["median"]["test"]["rmse_K"] == pytest.approx(
        math.sqrt(mean(x * x for x in errors))
    )
    scores = {k: v["tune"]["mae_K"] for k, v in baselines.items()}
    assert scores[report["selected"]] == min(scores.values())
    predictions = screen.predict(model, [query(r) for r in test])
    ok = [(r, p) for r, p in zip(test, predictions, strict=True) if p["status"] == "ok"]
    assert ok and report["test"]["abstained"] == len(test) - len(ok)
    assert report["test"]["coverage90"] == pytest.approx(
        mean(p["lower90"] <= r["tg_K"] <= p["upper90"] for r, p in ok)
    )
    for r, p in ok:
        assert p["unit"] == "K" and p["material_id"] == r["material_id"]
        assert p["lower90"] <= p["estimate"] <= p["upper90"]
        assert p["upper90"] - p["lower90"] == pytest.approx(report["test"]["mean_width_K"])


def test_group_conformal_uses_one_max_per_component():
    rows = synthetic()
    rows += [r | {"record_id": "copy" + r["record_id"], "tg_K": r["tg_K"] + 25} for r in rows]
    model = screen.train(pin(rows))
    cal = partition(model, rows, "calibrate")
    predictions = screen.predict(model, [query(r) for r in cal])
    maxima = {}
    for r, p in zip(cal, predictions, strict=True):
        if p["status"] == "ok":
            key = r["family_id"]
            maxima[key] = max(maxima.get(key, 0), abs(r["tg_K"] - p["estimate"]))
    rank = math.ceil(0.9 * (len(maxima) + 1))
    assert len(maxima) >= 9
    assert model.report["calibration"]["n_groups"] == len(maxima)
    assert model.report["calibration"]["radius_K"] == pytest.approx(
        sorted(maxima.values())[rank - 1]
    )


def test_abstention_and_invalid_model():
    rows = synthetic()
    model = screen.train(rows)
    base = query(partition(model, rows, "train")[0])
    bad = [
        base | edit
        for edit in [
            {"conditions_id": "other"},
            {"mn_g_mol": 1e7},
            {"repeat_smiles": "*CC*"},
            {"repeat_smiles": "*C.C*"},
            {"repeat_smiles": "*C(*)*"},
            {"dispersity": float("nan")},
        ]
    ]
    for p in screen.predict(model, bad):
        assert set(p) == {"material_id", "reason", "status"}
        assert p["status"] == "abstain" and p["reason"]
    small = screen.train(synthetic(20))
    base = query(partition(small, rows, "train")[0])
    assert screen.predict(small, [base])[0]["reason"] == "insufficient_calibration"
    with pytest.raises(Problem):
        screen.predict({"path": "model.pkl"}, [base])


def test_calibration_boundary_and_label_isolation():
    rows = synthetic(40)
    initial = screen.train(rows)
    cal = partition(initial, rows, "calibrate")
    # Move all but nine supported components outside the training envelope.
    supported = [r for r in cal if screen.predict(initial, [query(r)])[0]["status"] == "ok"]
    assert len(supported) >= 9
    for r in supported[9:]:
        r["mn_g_mol"] = 1e7
    for r in supported[:9]:
        r["tg_K"] += 700
    nine = screen.train(pin(rows))
    assert nine.report["baselines"] == initial.report["baselines"]
    assert nine.report["selected"] == initial.report["selected"]
    assert nine.report["calibration"]["rank"] == 9
    assert nine.report["calibration"]["radius_K"] > 500
    supported[8]["mn_g_mol"] = 1e7
    eight = screen.train(pin(rows))
    assert eight.report["calibration"]["n_groups"] == 8
    assert eight.report["calibration"]["radius_K"] is None
    assert eight.report["test"]["n"] == 0


def test_optional_forest():
    pytest.importorskip("sklearn")
    report = screen.train(synthetic()).report
    assert "random_forest" in report["baselines"]
    assert report["versions"]["sklearn"]
