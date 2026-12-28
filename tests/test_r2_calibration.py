"""Offline screening checks using synthetic, pinned rows only."""

import doctest
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean, median

import pytest

from polymermcp import screen
from polymermcp.domain import Problem
from polymermcp.screen_audit import evaluate


def pin(rows: list[dict]) -> list[dict]:
    subsets = defaultdict(list)
    for row in rows:
        subsets[row["source"]["id"]].append(row)
    for subset in subsets.values():
        digest = screen.source_sha256(subset)
        for row in subset:
            row["source"]["sha256"] = digest
    return rows


def synthetic(n: int = 40) -> list[dict]:
    rows = []
    for i in range(n):
        row = {
            "record_id": f"r{i:02}",
            "material_id": f"m{i}",
            "family_id": f"f{i}",
            "conditions_id": "sim",
            "repeat_smiles": "*N" + "C" * (i + 1) + "*",
            "mn_g_mol": 10000,
            "dispersity": 1.5,
            "tg_K": 300,
            "source": {
                "id": f"s{i}",
                "kind": "simulated",
                "revision": "v1",
                "evidence_id": "recipe",
            },
        }
        rows.append(row)
    return pin(rows)


def test_documented_example():
    doc = Path(__file__).resolve().parents[1] / "docs" / "calibration.md"
    result = doctest.testfile(str(doc), module_relative=False, encoding="utf-8")
    assert result.attempted and not result.failed


def test_replay_and_hand_counted_issued_metrics():
    rows = synthetic()
    # At seed 1 the shortest chain is outside train; r08 calibrates and r04 is issued.
    rows[0]["tg_K"] = 400
    rows[8]["tg_K"] = 330
    rows[4]["tg_K"] = 340
    pin(rows)
    original = deepcopy(rows)
    report = evaluate(rows)
    assert rows == original
    assert report == evaluate(rows[::-1], seed=1)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["endpoint"] == "tg_K" and report["unit"] == "K"
    assert report["evidence"] == "offline_audit" and report["source_evidence"] == "simulated"
    assert report["split_independent"] is True
    assert report["train_median_K"] == 300
    assert report["test"] == {
        "total": 5,
        "n": 4,
        "abstained": 1,
        "abstentions": {"outside_training_domain": 1},
        "mae_K": 10,
        "median_mae_K": 10,
        "median_all_mae_K": 28,
        "covered90": 3,
        "coverage90": 0.75,
        "mean_width_K": 60,
    }
    assert report["by_source"]["s4"]["mae_K"] == 40
    assert report["by_family"]["f0"]["coverage90"] is None
    for groups in (report["by_family"], report["by_source"]):
        for field in ("total", "n", "abstained", "covered90"):
            assert sum(group[field] for group in groups.values()) == report["test"][field]


def test_only_test_queries_and_no_label_or_scaling_leakage(monkeypatch):
    rows = synthetic()
    for i, row in enumerate(rows):
        row.update(
            tg_K=10 + 10 * i, mn_g_mol=1000 + 300 * i + 3 * (i % 3), dispersity=1.5 + i / 100
        )
    real_predict = screen.predict
    calls = []

    def capture(model, queries):
        results = real_predict(model, queries)
        calls.append((queries, results))
        return results

    monkeypatch.setattr(screen, "predict", capture)
    before = evaluate(pin(rows))
    index = {r["record_id"]: r for r in rows}
    train = [index[key] for key in before["splits"]["train"]]
    held = [index[key] for key in before["splits"]["test"]]
    center = median(r["tg_K"] for r in train)
    assert before["train_median_K"] == center
    assert before["selected"] != "median"
    assert len(calls) == 1
    queries, results = calls[0]
    assert [q["material_id"] for q in queries] == [r["material_id"] for r in held]
    assert all("tg_K" not in q and "source" not in q for q in queries)
    issued = [(r, p) for r, p in zip(held, results, strict=True) if p["status"] == "ok"]
    assert issued
    assert before["test"]["mae_K"] == pytest.approx(
        mean(abs(p["estimate"] - r["tg_K"]) for r, p in issued)
    )
    assert before["test"]["median_mae_K"] == pytest.approx(
        mean(abs(center - r["tg_K"]) for r, _ in issued)
    )
    for row in held:
        row["tg_K"] += 1000
    changed = evaluate(pin(rows))
    assert len(calls) == 2 and calls[0] == calls[1]
    for field in ("splits", "features", "selected", "calibration", "train_median_K"):
        assert before[field] == changed[field]
    assert changed["test"]["mae_K"] > before["test"]["mae_K"]
    for row in held:
        row["mn_g_mol"] = 1e8
    outside = evaluate(pin(rows))
    assert outside["features"] == before["features"]
    assert outside["test"]["abstentions"] == {"outside_training_domain": len(held)}
    assert outside["test"]["n"] == 0
    for field in ("mae_K", "median_mae_K", "coverage90", "mean_width_K"):
        assert outside["test"][field] is None


def test_transitive_links_and_independent_verification(monkeypatch):
    rows = synthetic(10)
    rows[1]["repeat_smiles"] = rows[0]["repeat_smiles"][::-1]
    rows[1]["related_families"] = ["ancestor"]
    rows[2]["related_families"] = ["ancestor"]
    rows[3]["source"] = rows[2]["source"].copy()
    rows[4]["material_id"] = rows[3]["material_id"]
    rows[4]["group_id"] = rows[5]["group_id"] = "batch"
    rows[6]["family_id"] = "f5"
    report = evaluate(pin(rows), seed=7)
    assert report["seed"] == 7
    assert sum(report["group_counts"].values()) == 4
    linked = {r["record_id"] for r in rows[:7]}
    assert any(linked <= set(ids) for ids in report["splits"].values())
    assert report["test"]["n"] == 0  # Too few calibration groups; no point fallback.

    # Cut each edge in turn while preserving a complete partition and four nonempty folds.
    model = screen.train(rows, seed=7)
    monkeypatch.setattr(screen, "train", lambda rows, seed: model)
    for cut in range(1, 7):
        splits = deepcopy(report["splits"])
        large = next(ids for ids in splits.values() if len(ids) > 1)
        other = next(ids for ids in splits.values() if len(ids) == 1)
        other.extend(large[:cut])
        del large[:cut]
        model.report["splits"] = splits
        with pytest.raises(Problem) as exc:
            evaluate(rows, seed=7)
        assert exc.value.detail["code"] == "invalid_split"


def test_duplicate_test_rows_do_not_create_groups_or_exceed_predict_batch():
    rows = synthetic()
    rows.extend(rows[4] | {"record_id": f"z{i}"} for i in range(200))
    report = evaluate(pin(rows))
    assert report["group_counts"]["test"] == 5
    assert report["test"]["total"] == 205
    assert report["by_family"]["f4"]["n"] == 201
    assert report["test"]["covered90"] == 204  # Inclusive bounds at zero radius.


@pytest.mark.parametrize(
    "field, code",
    [
        ("record_id", "invalid_records"),
        ("family_id", "insufficient_groups"),
        ("conditions_id", "mixed_domain"),
        ("kind", "mixed_domain"),
        ("pin", "pin_mismatch"),
    ],
)
def test_refuse_invalid_inputs(field, code):
    rows = synthetic(4)
    if field == "kind":
        rows[0]["source"]["kind"] = "authorized"
    elif field == "pin":
        rows[0]["tg_K"] += 1
    else:
        rows[0][field] = "other" if field == "conditions_id" else rows[1][field]
        pin(rows)
    with pytest.raises(Problem) as exc:
        evaluate(rows)
    assert exc.value.detail["code"] == code


def test_bounds_and_no_path_payloads():
    rows = synthetic(4)
    for invalid in ([], "input.json", rows * 251, [rows[0] | {"related_families": ["f"] * 65}]):
        with pytest.raises(Problem) as exc:
            evaluate(invalid)
        assert exc.value.detail["code"] == "invalid_batch"
    for seed in (True, -1, 2**32):
        with pytest.raises(Problem) as exc:
            evaluate(rows, seed=seed)
        assert exc.value.detail["code"] == "invalid_seed"
