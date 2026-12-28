"""Synthetic oracles for pointwise paired-ratio propagation."""

import json

import pytest

from polymermcp import kinetics
from polymermcp.domain import Problem
from polymermcp.prediction_bands import bands

KEYS = ("F1", "F1_cumulative", "f1")
TOL = 1e-12


def test_documented_example() -> None:
    draws = [[2.0, 0.5], [0.5, 2.0]] * 100
    result = bands(0.5, [0.52, 0.2, 0.52], draws)
    median = result["points"][0]["F1_cumulative"]["median"]
    assert abs(median - 0.5) < 1e-12
    assert result["points"][0] == result["points"][2]
    assert [row["X"] for row in result["points"]] == [0.52, 0.2, 0.52]
    assert result["scope"] == "pointwise_parameter_only"
    assert result["n_draws"] == 200
    assert result["level"] == 0.95
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_paired_percentiles_from_ideal_batch_balance() -> None:
    # For reciprocal ratios (2, 1/2), dM1/dM2 = 2 M1/M2. From equal feeds,
    # M1 = z²/2, M2 = z/2. At z=3/5, X=0.52, yielding the three values below.
    # Swapping ratios complements them. Sorting the ratio columns independently
    # would give only symmetric pairs and thus a constant equimolar curve.
    draws = [[2, 0.5], [0.5, 2]] * 10 + [[1, 1]] * 80
    row = bands(0.5, [0.52], draws, level=0.8)["points"][0]
    for key, value in zip(KEYS, (6 / 11, 8 / 13, 3 / 8), strict=True):
        # Linear order statistics at ranks 9.9 and 89.1 (zero based).
        radius = abs(value - 0.5) / 10
        assert row[key]["lower"] == pytest.approx(0.5 - radius, abs=TOL)
        assert row[key]["median"] == pytest.approx(0.5, abs=TOL)
        assert row[key]["upper"] == pytest.approx(0.5 + radius, abs=TOL)
        assert row[key]["abstention"] is None


@pytest.mark.parametrize(
    ("feed", "draws", "expected"),
    [
        (0.5, [[2, 0.5]] * 200, (6 / 11, 8 / 13, 3 / 8)),
        (0.5, [[0, 0], [0.25, 0.25], [3, 3], [1, 1]] * 50, (0.5, 0.5, 0.5)),
        (0.25, [[1, 1]] * 200, (0.25, 0.25, 0.25)),
        (1, [[1, 0], [2, 1]] * 100, (1, 1, 1)),
    ],
)
def test_degenerate_or_invariant_prediction(feed, draws, expected) -> None:
    row = bands(feed, [0.52], draws)["points"][0]
    for key, value in zip(KEYS, expected, strict=True):
        assert row[key]["median"] == pytest.approx(value, abs=TOL)
        assert row[key]["lower"] is row[key]["upper"] is None
        assert row[key]["abstention"] == "negligible_spread"


def test_abstention_is_local_to_one_channel_and_conversion() -> None:
    # At z=1/2, the ideal batch's instantaneous fraction passes through 1/2,
    # matching an alternating batch but not its cumulative or residual fraction.
    draws = [[2, 0.5], [0, 0]] * 100
    crossing, other = bands(0.5, [0.625, 0.52], draws)["points"]
    assert crossing["F1"]["abstention"] == "negligible_spread"
    assert crossing["F1_cumulative"]["upper"] == pytest.approx(0.6, abs=TOL)
    assert crossing["f1"]["lower"] == pytest.approx(1 / 3, abs=TOL)
    assert other["F1"]["upper"] == pytest.approx(6 / 11, abs=TOL)


def test_exchange_reverses_quantiles_at_every_conversion() -> None:
    draws = [[0.2, 1.4], [1.5, 0.3], [1, 1], [3, 0.6]] * 50
    grid = [0.72, 0.13, 0.43]
    original = bands(0.375, grid, draws)["points"]
    swapped = bands(0.625, grid, [[b, a] for a, b in draws])["points"]
    for left, right in zip(original, swapped, strict=True):
        for key in KEYS:
            for a, b in (("lower", "upper"), ("median", "median"), ("upper", "lower")):
                assert left[key][a] + right[key][b] == pytest.approx(1, abs=TOL)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("f0", False),
        ("f0", -0.1),
        ("f0", 1.1),
        ("f0", float("nan")),
        ("level", True),
        ("level", 0),
        ("level", 1),
        ("level", "0.95"),
        ("level", float("inf")),
        ("conversions", []),
        ("conversions", [0]),
        ("conversions", [1]),
        ("conversions", [0.4, True]),
        ("conversions", [[0.1]]),
        ("conversions", [float("nan")]),
        ("conversions", "0.5"),
        ("draws", []),
        ("draws", None),
        ("draws", [[0.3]]),
        ("draws", [[1, 2, 3]]),
        ("draws", [[1, 1]] * 200 + [[1, -0.2]]),
        ("draws", [[True, 0]]),
        ("draws", [[1, "2"]]),
        ("draws", [[1, float("inf")]]),
        ("draws", [[float("nan"), 1]]),
        ("draws", [[10**400, 1]]),
    ],
)
def test_rejects_invalid_inputs_before_solving(monkeypatch, field, value) -> None:
    monkeypatch.setattr(kinetics, "drift", lambda *args: pytest.fail("premature solve"))
    args = {"f0": 0.3, "conversions": [0.2], "draws": [[1, 1]] * 200, field: value}
    with pytest.raises(Problem) as error:
        bands(**args)
    assert error.value.detail["code"] == "invalid_input"
    assert error.value.detail["fields"] == [field]


@pytest.mark.parametrize(("n", "level"), [(99, 0.5), (199, 0.95), (999, 0.99)])
def test_tail_resolution_depends_on_accepted_count_and_level(n, level) -> None:
    with pytest.raises(Problem) as error:
        bands(0.3, [0.2], [[1, 1]] * n, level=level)
    assert error.value.detail["code"] == "insufficient_draws"
    assert error.value.detail["fields"] == ["draws", "level"]


@pytest.mark.parametrize(("n", "m"), [(5001, 1), (200, 1001), (5000, 101)])
def test_work_limits_precede_solver(monkeypatch, n, m) -> None:
    monkeypatch.setattr(kinetics, "drift", lambda *args: pytest.fail("over budget"))
    with pytest.raises(Problem) as error:
        bands(0.3, [0.2] * m, [[1, 1]] * n)
    assert error.value.detail["code"] == "invalid_input"


@pytest.mark.parametrize(
    ("feed", "code", "fields"),
    [(0.25, "exhausted", ["X"]), (0, "singular", ["f0", "r1", "r2"])],
)
def test_one_failed_draw_stops_entire_grid(feed, code, fields) -> None:
    # Alternating propagation consumes X/2 of each monomer, reaching M1=0 at X=0.5.
    with pytest.raises(Problem) as error:
        bands(feed, [0.2, 0.5], [[1, 1]] * 200 + [[0, 0]])
    assert error.value.detail["code"] == code
    assert error.value.detail["fields"] == fields


def test_nonfinite_solver_output_is_not_published(monkeypatch) -> None:
    def broken(*args):
        return [{"X": 0.2, "F1": float("nan"), "f1": 0.5, "F1_cumulative": 0.5}]

    monkeypatch.setattr(kinetics, "drift", broken)
    with pytest.raises(Problem) as error:
        bands(0.5, [0.2], [[1, 1]] * 200)
    assert error.value.detail["code"] == "numerical_failure"
