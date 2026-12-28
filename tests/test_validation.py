import json
from math import sqrt
from statistics import mean, quantiles

import numpy as np
import pytest

from polymermcp import inference
from polymermcp.domain import Problem
from polymermcp.kinetics import drift
from polymermcp.validation import validate_holdout


@pytest.fixture
def rows():
    # Independent analytic batch balance for (2, 0.5), as in examples/generate.py.
    data = []
    for x in (0.1, 0.4, 0.7):
        for i, f in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
            data.append(
                {
                    "run_id": f"r{i}",
                    "group": f"g{i}",
                    "f0": f,
                    "X": x,
                    "F": f * (1 - z * z) / x,
                    "dF": 0.01,
                }
            )
    return data


def test_cumulative_holdout_and_feed_baseline(rows):
    # Unequal numbers of aliquots, interleaved with training rows.
    rows.pop(13)
    held = [r for r in rows if r["group"] in ("g2", "g3")]
    expected = [r["F"] for r in held]
    for row, offset in zip(held, (0.01, -0.02, 0.03, -0.04, -0.03), strict=True):
        row["F"] += offset
        row["dF"] = abs(offset)
    report = validate_holdout(rows, groups=["g3", "g2"], weighting="inverse_variance", bootstrap=0)
    json.dumps(report, allow_nan=False)
    assert report["counts"] == {
        "train_rows": 9,
        "test_rows": 5,
        "train_groups": 3,
        "test_groups": 2,
        "bootstrap_requested": 0,
        "bootstrap_accepted": 0,
        "bootstrap_predicted": 0,
    }
    assert report["units"] == "mole fraction"
    for point, row, target in zip(report["points"], held, expected, strict=True):
        assert row.items() <= point.items()
        assert point["predicted"] == pytest.approx(target, abs=1e-8)
        assert point["baseline"] == row["f0"]
        assert point["error"] == point["predicted"] - row["F"]
        assert point["baseline_error"] == row["f0"] - row["F"]
        assert point["mean_interval_95"] is point["covered"] is None
    baseline = [r["f0"] - r["F"] for r in held]
    metrics = report["metrics"]
    assert metrics["mae"] == pytest.approx(0.026, abs=1e-8)
    assert metrics["bias"] == pytest.approx(0.01, abs=1e-8)
    assert metrics["baseline_mae"] == pytest.approx(mean(map(abs, baseline)))
    assert metrics["baseline_bias"] == pytest.approx(mean(baseline))
    assert metrics["mean_coverage_95"] is None


def test_paired_group_draws_predict_mean_only(rows):
    for i, row in enumerate(rows):
        row.update(F=row["F"] + (i % 4 - 1) * 0.002, dF=0.005 * (1 + i % 3))
    options = {"weighting": "inverse_variance", "bootstrap": 8, "seed": 29}
    train = [r for r in rows if r["group"] != "g2"]
    fitted = inference.fit(train, **options)
    report = validate_holdout(rows, groups=["g2"], **options)
    json.dumps(report, allow_nan=False)
    assert report["counts"]["bootstrap_predicted"] == len(fitted["draws"]) == 8
    assert "mean composition" in " ".join(report["limitations"])
    assert "few_bootstrap_draws" in report["fit"]["warnings"]
    hits = []
    for point in report["points"]:
        values = [
            drift(point["f0"], *pair, [point["X"]])[0]["F1_cumulative"] for pair in fitted["draws"]
        ]
        cuts = quantiles(values, n=40, method="inclusive")
        assert point["mean_interval_95"] == pytest.approx([cuts[0], cuts[-1]], abs=1e-12)
        hits.append(cuts[0] <= point["F"] <= cuts[-1])
        assert point["covered"] is hits[-1]
    assert report["metrics"]["mean_coverage_95"] == mean(hits)


def test_exhausted_draw_does_not_silently_condition_coverage(rows, monkeypatch):
    # Alternating propagation cannot reach X=0.7 at f0=0.3.
    draws = [[2.0, 0.5], [0.0, 0.0], [1.5, 0.6]]
    monkeypatch.setattr(inference, "_bootstrap", lambda *args: draws)
    report = validate_holdout(rows, groups=["g1"], bootstrap=3)
    assert report["counts"]["bootstrap_accepted"] == 3
    assert report["counts"]["bootstrap_predicted"] == 2
    assert report["metrics"]["mean_coverage_95"] is None
    assert "unavailable" in " ".join(report["limitations"])
    assert all(p["mean_interval_95"] is p["covered"] is None for p in report["points"])


def test_one_draw_is_not_an_interval(rows):
    for row in rows:
        del row["dF"]
    report = validate_holdout(rows, groups=["g2"], bootstrap=1)
    assert report["counts"]["bootstrap_accepted"] == 1
    assert report["metrics"]["mean_coverage_95"] is None
    assert all(p["mean_interval_95"] is p["covered"] is None for p in report["points"])


@pytest.mark.parametrize(
    "groups",
    [None, "g1", [], ["g1", "g1"], ["g1", "absent"], [[]], [f"g{i}" for i in range(5)]],
)
def test_require_unambiguous_split(rows, groups):
    with pytest.raises(Problem) as err:
        validate_holdout(rows, groups=groups, bootstrap=0)
    assert err.value.detail["code"] == "invalid_input"


@pytest.mark.parametrize("feed", [0.3, 0.1 + 0.2])
def test_other_run_at_training_feed_leaks_even_at_another_conversion(rows, feed):
    rows.append({"run_id": "other", "group": "g2", "f0": feed, "F": 0.4, "X": 0.2})
    with pytest.raises(Problem, match="feed"):
        validate_holdout(rows, groups=["g2"], bootstrap=0)


def test_run_id_cannot_cross_split_even_with_different_feed(rows):
    rows[2]["run_id"] = "r0"
    with pytest.raises(Problem, match="run"):
        validate_holdout(rows, groups=["g2"], bootstrap=0)


def test_duplicate_aliquot_is_ambiguous(rows):
    rows.append(dict(rows[2], F=0.6))
    with pytest.raises(Problem, match="aliquot"):
        validate_holdout(rows, groups=["g2"], bootstrap=0)


@pytest.mark.parametrize("field", ["run_id", "group", "f0", "X", "F", "dF"])
def test_validate_held_rows_too(rows, field):
    del rows[2][field]
    with pytest.raises(Problem) as err:
        validate_holdout(rows, groups=["g2"], weighting="inverse_variance", bootstrap=0)
    assert err.value.detail["code"] == "invalid_input"


@pytest.mark.parametrize(
    "options",
    [
        {"bootstrap": True},
        {"weights": "uniform"},
        {"seed": -1},
        {"weighting": np.array(["uniform"]), "bootstrap": 0},
        {"weighting": np.array(["uniform", "inverse_variance"])},
    ],
)
def test_invalid_options(rows, options):
    with pytest.raises(Problem) as err:
        validate_holdout(rows, groups=["g2"], **options)
    assert err.value.detail["code"] == "invalid_input"


def test_no_predictions_after_nonconvergence(rows, monkeypatch):
    monkeypatch.setattr(inference, "_solve", lambda *args: None)
    with pytest.raises(Problem, match="nonconverged"):
        validate_holdout(rows, groups=["g2"], bootstrap=0)


def test_reject_inconclusive_training_fit_and_propagate_cancellation(rows):
    with pytest.raises(Problem) as err:
        validate_holdout(rows, groups=["g0", "g1", "g2"], bootstrap=0)
    assert err.value.detail["code"] == "inconclusive"
    with pytest.raises(Problem) as err:
        validate_holdout(rows, groups=["g2"], cancelled=lambda: True)
    assert err.value.detail["code"] == "cancelled"


def test_exact_synthetic_draws_do_not_imply_zero_coverage(rows):
    report = validate_holdout(rows, groups=["g2"], weighting="inverse_variance", bootstrap=12)
    assert report["metrics"]["mean_coverage_95"] is None
    assert "negligible" in " ".join(report["limitations"])
