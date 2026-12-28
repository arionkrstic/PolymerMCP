"""Synthetic checks only. The reference balance does not call the drift solver."""

import json
from statistics import fmean

import pytest

from polymermcp import inference
from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS, parse_csv
from polymermcp.validation_batches import evaluate_batches


def aliquot(run, feed, z):
    # For (2, 1/2), d log M1 = 2 d log M2. When fraction z of M2 remains,
    # the remaining fraction of M1 is z**2. Compute X and F by inventory.
    consumed = feed * (1 - z**2)
    x = consumed + (1 - feed) * (1 - z)
    return {"run_id": run, "group": run, "f0": feed, "X": x, "F": consumed / x, "dF": 0.01}


@pytest.fixture
def table():
    lines = [COLUMNS["iupac_v1"]]
    for z in (0.8, 0.6):
        for run, feed in zip("abcde", (0.1, 0.3, 0.5, 0.7, 0.9), strict=True):
            row = aliquot(run, feed, z)
            lines.append(f"{run},{run},A,B,matched,{feed},{row['X']},{row['F']},0.01")
    return parse_csv("\n".join(lines).encode(), "iupac_v1", standard=True)


def test_all_feeds_against_analytic_balance_and_paired_baseline(table):
    rows = table["rows"]
    rows.pop()  # Unequal numbers of aliquots: pool errors, not fold averages.
    report = evaluate_batches(table, evidence="synthetic", bootstrap=0)
    json.dumps(report, allow_nan=False)
    assert report["evidence"] == "synthetic"
    assert report["experimental_pass"] is False
    assert report["pair"] == table["pair"]
    assert report["conditions"] == "matched"
    assert [fold["f0"] for fold in report["folds"]] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert report["counts"]["inconclusive_folds"] == 0
    metrics = report["metrics"]
    assert metrics["scored_rows"] == len(rows)
    assert metrics["mae"] < 1e-8
    assert metrics["baseline_mae"] == pytest.approx(fmean(abs(r["f0"] - r["F"]) for r in rows))
    assert metrics["mae"] < metrics["baseline_mae"]
    assert metrics["mean_interval_inclusion_95"]["fraction"] is None
    assert metrics["prediction_coverage_95"]["denominator"] == 0
    for fold in report["folds"]:
        assert fold["status"] == "ok"
        assert [fold["r1"], fold["r2"]] == pytest.approx([2, 0.5], abs=1e-7)
        for point in fold["points"]:
            assert point["predicted"] == pytest.approx(point["F"], abs=1e-8)
            assert point["baseline_error"] == point["f0"] - point["F"]


def test_entire_feed_and_roundoff_neighbors_excluded_before_fit(table, monkeypatch):
    rows = table["rows"]
    rows.extend([aliquot("rep", 0.3, 0.7), aliquot("other", 0.3 + 5e-13, 0.8)])
    rows.append(dict(aliquot("related", 0.3, 0.6), group="rep"))
    held = [r for r in rows if r["group"] in {"b", "rep", "other"}]
    for row in held:
        row["F"] += 0.01
    trained: list[set[str]] = []
    fit = inference.fit

    def spy(train, **options):
        trained.append({r["run_id"] for r in train})
        return fit(train, **options)

    monkeypatch.setattr(inference, "fit", spy)
    report = evaluate_batches(
        table, evidence="synthetic", bootstrap=0, weighting="inverse_variance"
    )
    assert len(trained) == len(report["folds"]) == 5
    fold = report["folds"][1]
    assert trained[1] == {"a", "c", "d", "e"}
    assert fold["test_groups"] == ["b", "other", "rep"]
    assert fold["metrics"]["scored_rows"] == len(held)
    assert fold["metrics"]["bias"] == pytest.approx(-0.01, abs=1e-8)
    assert all(p["error"] == pytest.approx(-0.01, abs=1e-8) for p in fold["points"])


def test_feed_boundary_is_inclusive_transitive_and_not_padded(table):
    table["rows"].extend(
        [
            aliquot("outside", 0.3000000000030001, 0.8),
            aliquot("chain", 0.300000000002, 0.8),
            aliquot("edge", 0.300000000001, 0.8),
        ]
    )
    folds = evaluate_batches(table, evidence="synthetic", bootstrap=0)["folds"]
    assert folds[1]["test_groups"] == ["b", "chain", "edge"]
    assert folds[2]["test_groups"] == ["outside"]


@pytest.mark.parametrize("early, late, component", [(0.60, 0.40, "M1"), (0.40, 0.60, "M2")])
def test_apparent_consumption_reversal_warns_without_removing_rows(table, early, late, component):
    # Reverse conversion order and leave other runs interleaved.
    table["rows"][2].update(X=0.21, F=late)
    table["rows"][7].update(X=0.20, F=early)
    report = evaluate_batches(table, evidence="synthetic", bootstrap=0)
    (warning,) = report["warnings"]
    assert warning["code"] == "non_monotone_cumulative_consumption"
    assert warning["component"] == component
    assert warning["run_id"] == "c" and warning["rows"] == [8, 3]
    assert "check" in warning["message"].lower()
    assert [p["F"] for p in report["folds"][2]["points"]] == [late, early]
    assert all(f["train_rows"] == 8 for f in report["folds"])


@pytest.mark.parametrize("change", ["group", "run", "aliquot", "pair", "conditions", "mixed"])
def test_reject_ambiguous_or_nonhomogeneous_table_before_fitting(table, change, monkeypatch):
    rows = table["rows"]
    if change == "group":
        rows.append(dict(aliquot("new", 0.6, 0.7), group="a"))
    elif change == "run":
        rows.append(dict(aliquot("a", 0.6, 0.7), group="new"))
    elif change == "aliquot":
        rows.append(dict(rows[0]))
    elif change == "pair":
        table["pair"]["m2_id"] = "A"
    elif change == "conditions":
        table["conditions"] = " "
    else:
        rows[-1].update(m1_id="B", m2_id="A")
    monkeypatch.setattr(inference, "fit", lambda *a, **kw: pytest.fail("fit before validation"))
    with pytest.raises(Problem):
        evaluate_batches(table, evidence="synthetic")


@pytest.mark.parametrize(
    "options",
    [
        {"evidence": ""},
        {"evidence": "experimental_pass"},
        {"bootstrap": True},
        {"bootstrap": 5001},
        {"seed": -1},
        {"measurement_error": "unknown"},
    ],
)
def test_explicit_evidence_and_valid_settings(table, options):
    with pytest.raises(Problem):
        evaluate_batches(table, **({"evidence": "synthetic"} | options))


def test_single_level_has_no_training_evidence(table):
    table["rows"] = [table["rows"][0], table["rows"][5]]
    report = evaluate_batches(table, evidence="synthetic", bootstrap=20)
    assert report["counts"]["failures_by_reason"] == {"no_training_feeds": 1}
    assert report["counts"]["unscored_rows"] == 2
    assert report["counts"]["bootstrap_not_accepted"] == 0
    assert report["counts"]["bootstrap_not_attempted"] == 20
    assert report["folds"][0]["bootstrap_attempted"] == 0


def test_one_mixed_training_group_skips_resampling(table):
    table["rows"] = [r for r in table["rows"] if r["run_id"] in {"a", "b"}]
    report = evaluate_batches(table, evidence="synthetic", bootstrap=4)
    assert report["counts"]["bootstrap_not_attempted"] == 8
    assert report["counts"]["bootstrap_not_accepted"] == 0


@pytest.mark.parametrize("accepted", [0, 1])
def test_inconclusive_fit_can_have_attempted_draws(table, monkeypatch, accepted):
    table["rows"] = table["rows"][:3]
    monkeypatch.setattr(inference, "_bootstrap", lambda *args: [[2.0, 0.5]] * accepted)
    report = evaluate_batches(table, evidence="synthetic", bootstrap=4)
    assert report["counts"]["inconclusive_folds"] == 3
    assert report["counts"]["bootstrap_attempted"] == 12
    assert report["counts"]["bootstrap_not_accepted"] == 12 - 3 * accepted
    assert report["counts"]["bootstrap_not_attempted"] == 0


def test_fit_error_does_not_invent_bootstrap_outcomes(table, monkeypatch):
    def fail(*args, **kwargs):
        raise Problem("numerical_failure", "no fit diagnostics")

    monkeypatch.setattr(inference, "fit", fail)
    report = evaluate_batches(table, evidence="synthetic", bootstrap=4)
    assert all(f["bootstrap_attempted"] is None for f in report["folds"])
    assert report["counts"]["bootstrap_attempts_unknown"] == 20
    assert report["counts"]["bootstrap_not_accepted"] == 0
    assert report["counts"]["bootstrap_not_attempted"] == 0


def test_inconclusive_training_never_supplies_scores_or_baseline(table):
    table["rows"] = table["rows"][:3]
    report = evaluate_batches(table, evidence="simulated", bootstrap=0)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "inconclusive"
    assert report["counts"]["inconclusive_folds"] == 3
    assert report["metrics"]["scored_rows"] == 0
    assert report["metrics"]["mae"] is report["metrics"]["baseline_mae"] is None
    for fold in report["folds"]:
        assert fold["status"] == "inconclusive"
        assert "weak_identification" in fold["warnings"]
        assert not fold["points"]


def test_one_failed_fit_retains_other_folds_and_paired_denominators(table, monkeypatch):
    solve = inference._solve

    def selective(data, check, warm=None):
        return None if 0.5 not in data[0] else solve(data, check, warm)

    monkeypatch.setattr(inference, "_solve", selective)
    monkeypatch.setattr(inference, "_bootstrap", scripted_draws)
    report = evaluate_batches(table, evidence="synthetic", bootstrap=4)
    assert report["folds"][2]["reason"] == "nonconverged"
    assert report["counts"]["bootstrap_not_attempted"] == 4
    assert report["counts"]["bootstrap_not_accepted"] == 0
    assert report["counts"]["inconclusive_folds"] == 1
    assert report["metrics"]["scored_rows"] == 8
    scored = [r for r in table["rows"] if r["f0"] != 0.5]
    expected = fmean(abs(r["F"] - r["f0"]) for r in scored)
    assert report["metrics"]["baseline_mae"] == pytest.approx(expected)


def test_grouped_mean_inclusion_is_not_predictive_coverage(table):
    # Exercise real grouped refits, not just scripted bootstrap draws.
    for row, shift in zip(table["rows"], (0.003, -0.002, 0, 0.002, -0.003) * 2, strict=True):
        row["F"] += shift
    report = evaluate_batches(table, evidence="synthetic", bootstrap=12, seed=29)
    metrics = report["metrics"]
    assert metrics["mean_interval_inclusion_95"]["denominator"] > 0
    assert metrics["prediction_coverage_95"]["fraction"] is None
    for fold in report["folds"]:
        assert fold["prediction_abstention"] is not None
        for point in fold["points"]:
            assert point["prediction_covered"] is None


def scripted_draws(data, groups, solution, count, seed, check):
    # Two analytic possibilities with equal weight: reciprocal and stationary.
    assert len(groups) == 4 and all(len(block) == 2 for block in groups.values())
    return [[2.0, 0.5], [1.0, 1.0]] * (count // 2)


def test_prediction_uses_gaussian_mixture_not_mean_percentiles(table, monkeypatch):
    monkeypatch.setattr(inference, "_bootstrap", scripted_draws)
    table["rows"][2]["F"] += 0.01
    table["rows"][7]["F"] += 0.03
    report = evaluate_batches(
        table, evidence="synthetic", bootstrap=100, measurement_error="independent_normal"
    )
    json.dumps(report, allow_nan=False)
    fold = report["folds"][2]
    # Both above the largest mean. At one and three sigma above that component,
    # the mixture CDF is ~0.921 and ~0.999 respectively (other component far below).
    assert fold["metrics"]["mean_interval_inclusion_95"] == {
        "hits": 0,
        "denominator": 2,
        "fraction": 0.0,
    }
    assert fold["metrics"]["prediction_coverage_95"] == {
        "hits": 1,
        "denominator": 2,
        "fraction": 0.5,
    }
    assert [p["prediction_covered"] for p in fold["points"]] == [True, False]
    assert report["experimental_pass"] is False


@pytest.mark.parametrize("missing", ["assumption", "standard", "dF", "draws"])
def test_abstain_without_measurement_model_or_adequate_draws(table, monkeypatch, missing):
    monkeypatch.setattr(inference, "_bootstrap", scripted_draws)
    table["standard"] = missing != "standard"
    if missing == "dF":
        table["rows"][2]["dF"] = None
    report = evaluate_batches(
        table,
        evidence="synthetic",
        bootstrap=98 if missing == "draws" else 100,
        measurement_error=None if missing == "assumption" else "independent_normal",
    )
    fold = report["folds"][2]
    assert fold["metrics"]["mean_interval_inclusion_95"]["denominator"] == 2
    assert fold["metrics"]["prediction_coverage_95"]["denominator"] == 0
    assert fold["prediction_abstention"]


def test_collapsed_bootstrap_abstains_even_with_many_draws(table, monkeypatch):
    monkeypatch.setattr(inference, "_bootstrap", lambda *args: [[2.0, 0.5]] * 100)
    report = evaluate_batches(
        table, evidence="synthetic", bootstrap=100, measurement_error="independent_normal"
    )
    for fold in report["folds"]:
        assert fold["mean_abstention"] == fold["prediction_abstention"] == "negligible_spread"
    assert report["metrics"]["prediction_coverage_95"]["denominator"] == 0


def test_failed_draw_does_not_condition_on_predictable_test_rows(table, monkeypatch):
    # At f0=0.1 the second aliquot has X>0.2: alternating propagation exhausts M1.
    draws = [[2.0, 0.5], [1.0, 1.0]] * 50 + [[0.0, 0.0]]
    monkeypatch.setattr(inference, "_bootstrap", lambda *args: draws)
    report = evaluate_batches(
        table, evidence="synthetic", bootstrap=101, measurement_error="independent_normal"
    )
    fold = report["folds"][0]
    assert fold["bootstrap_prediction_failures"] == 1
    assert report["counts"]["bootstrap_prediction_failures"] >= 1
    assert fold["metrics"]["scored_rows"] == 2
    assert fold["metrics"]["mean_interval_inclusion_95"]["fraction"] is None
    assert fold["metrics"]["prediction_coverage_95"]["fraction"] is None
