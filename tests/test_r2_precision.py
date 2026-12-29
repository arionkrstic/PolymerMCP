"""Synthetic checks for first-order cumulative-composition residuals."""

import json
import math

import pytest

from polymermcp.domain import Problem
from polymermcp.propagation import propagate

ROW = {"f0": 0.4, "X": 0.3, "F": 0.41, "dF": 0.003, "df0": 0.004, "dX": 0.002}


def test_ideal_example_and_repeatability():
    result = propagate([ROW], 1, 1)
    point = result["rows"][0]
    assert point["predicted"] == pytest.approx(0.4)
    assert point["residual"] == pytest.approx(0.01)
    assert point["derivatives"] == pytest.approx({"f0": 1, "X": 0}, abs=1e-10)
    assert point["contributions"] == pytest.approx({"f0": 0.004, "X": 0, "F": 0.003})
    assert point["standard_uncertainty"] == pytest.approx(0.005)
    assert point["standardized_residual"] == pytest.approx(2)
    assert point["warnings"] == []
    assert result["units"]["standard_uncertainty"] == "mole fraction"
    assert result["units"]["standardized_residual"] == "dimensionless"
    assert json.loads(json.dumps(result, allow_nan=False)) == propagate([ROW], 1, 1)


def _oracle(f: float, x: float) -> float:
    # With r1=2, r2=1/2 the remaining fractions of M1 and M2 are y**2 and y.
    # Solve X = (1-y) * (1 + f*y) for z = 1-y without subtracting close roots.
    z = 2 * x / (1 + f + math.sqrt((1 + f) ** 2 - 4 * f * x))
    return f * (2 - z) / (1 + f - f * z)


@pytest.mark.parametrize("f,x", [(0.23, 0.18), (0.63, 0.72), (0.45, 0.45)])
def test_asymmetric_independent_finite_perturbations(f, x):
    h = 1e-5
    feed = (_oracle(f + h, x) - _oracle(f - h, x)) / (2 * h)
    conversion = (_oracle(f, x + h) - _oracle(f, x - h)) / (2 * h)
    row = dict(ROW, f0=f, X=x, F=_oracle(f, x) - 0.002)
    point = propagate([row], 2, 0.5)["rows"][0]
    assert point["predicted"] == pytest.approx(_oracle(f, x), abs=1e-12)
    assert point["derivatives"] == pytest.approx({"f0": feed, "X": conversion}, abs=2e-7)
    for check in point["derivative_stability"].values():
        assert check["stable"] and check["scheme"] == "central"
        assert check["step"] > 0 and check["change"] >= 0
    u = math.hypot(feed * row["df0"], conversion * row["dX"], row["dF"])
    assert point["standard_uncertainty"] == pytest.approx(u, rel=1e-7)
    assert point["standardized_residual"] == pytest.approx(-0.002 / u, rel=1e-7)


def test_tiny_conversion_uses_in_domain_stencil_and_initial_limit():
    f = 0.4
    point = propagate([dict(ROW, X=1e-14, dX=0)], 2, 0.5)["rows"][0]
    assert point["predicted"] == pytest.approx(2 * f / (1 + f), abs=1e-12)
    assert point["derivatives"] == pytest.approx(
        {"f0": 2 / (1 + f) ** 2, "X": -f * (1 - f) / (1 + f) ** 3}, abs=2e-7
    )
    assert point["derivative_stability"]["X"]["scheme"] == "forward"
    assert not point["warnings"]


def test_swapping_components_reverses_residual_not_uncertainty():
    row = dict(ROW, f0=0.32, X=0.51, F=0.44)
    reverse = dict(row, f0=1 - row["f0"], F=1 - row["F"])
    a = propagate([row], 1.7, 0.35)["rows"][0]
    b = propagate([reverse], 0.35, 1.7)["rows"][0]
    assert a["predicted"] == pytest.approx(1 - b["predicted"])
    assert a["derivatives"]["f0"] == pytest.approx(b["derivatives"]["f0"])
    assert a["derivatives"]["X"] == pytest.approx(-b["derivatives"]["X"])
    assert a["contributions"] == pytest.approx(b["contributions"])
    assert a["standardized_residual"] == pytest.approx(-b["standardized_residual"])


def test_zero_variance_and_boundary_do_not_create_weights():
    rows = [dict(ROW, dF=0, df0=0), dict(ROW, X=0.001), dict(ROW, f0=1, F=1)]
    result = propagate(rows, 1, 1)
    first, second, third = result["rows"]
    assert first["standard_uncertainty"] == 0
    assert "zero_variance" in first["warnings"]
    assert "boundary" in second["warnings"] and "boundary" in third["warnings"]
    assert third["derivative_stability"]["f0"]["scheme"] == "backward"
    for point in result["rows"]:
        assert point["standardized_residual"] is None and "weight" not in point
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("observed", [0.99, 1 - 0.99, 0.01])
def test_decimal_composition_endpoint_suppresses_standardization(observed):
    row = {"f0": 0.5, "X": 0.2, "F": observed, "dF": 0.01, "df0": 0, "dX": 0}
    point = propagate([row], 1, 1)["rows"][0]
    assert "boundary" in point["warnings"]
    assert point["standardized_residual"] is None
    interior = propagate([dict(row, dF=0.01 - 1e-14)], 1, 1)["rows"][0]
    assert interior["warnings"] == []
    assert abs(interior["standardized_residual"]) == pytest.approx(49)


@pytest.mark.parametrize("x", [1 - 0.99, 0.99 - math.ulp(1.0)])
def test_conversion_box_within_roundoff_of_either_endpoint(x):
    point = propagate([dict(ROW, F=0.4, X=x, dX=0.01)], 1, 1)["rows"][0]
    assert "boundary" in point["warnings"]
    assert point["standardized_residual"] is None


@pytest.mark.parametrize("feed,df", [(0.2, 0.05), (0.16, 0.01)])
def test_decimal_inventory_equality_and_interior_under_exchange(feed, df):
    # At the limiting corner, feed - df = (0.29 + 0.01) * (0.49 + 0.01) = 0.15.
    for f, observed, direction in [(feed, 0.49, 1), (1 - feed, 0.51, -1)]:
        row = {"f0": f, "X": 0.29, "F": observed, "dF": 0.01, "df0": df, "dX": 0.01}
        point = propagate([row], 1, 1)["rows"][0]
        assert "boundary" in point["warnings"]
        assert point["standardized_residual"] is None
        interior = propagate([dict(row, f0=f + direction * 1e-14)], 1, 1)["rows"][0]
        assert interior["warnings"] == []
        assert math.isfinite(interior["standardized_residual"])


def test_curvature_matters_even_when_local_derivatives_are_stable():
    point = propagate([dict(ROW, df0=0.2, X=0.1)], 2, 0.5)["rows"][0]
    assert all(d["stable"] for d in point["derivative_stability"].values())
    assert "unreliable_linearization" in point["warnings"]
    assert point["standardized_residual"] is None


def test_steep_feed_response_fails_the_two_step_check():
    row = dict(ROW, f0=0.001, X=1e-14, df0=0.0001, dX=0)
    point = propagate([row], 1, 0.001)["rows"][0]
    check = point["derivative_stability"]["f0"]
    assert not check["stable"] and check["change"] > 0
    assert "unstable_derivative_f0" in point["warnings"]
    assert point["contributions"]["f0"] is None
    assert point["standard_uncertainty"] is point["standardized_residual"] is None


def test_resolution_floor_and_joint_inventory_boundary():
    rows = [
        dict(ROW, dF=1e-300, df0=0, dX=0),
        # Each perturbation alone is feasible; simultaneous extremes are not.
        dict(ROW, f0=0.21, X=0.5, F=0.4, df0=0.006, dF=0.012, dX=0),
    ]
    result = propagate(rows, 1, 1)
    small, limit = result["rows"]
    assert "below_resolution" in small["warnings"]
    assert "boundary" in limit["warnings"]
    assert small["standardized_residual"] is limit["standardized_residual"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("r,end", [(0, 0.3), (2, math.nextafter(0.2775, 0))])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("offset", [-1e-7, 0, 1e-7])
def test_conversion_uncertainty_at_model_exhaustion(r, end, swap, offset):
    # The observed inventory is interior. The model ends at 2p or 1-(1-p)**2.
    f, observed, ratios = (0.85, 0.6, (0, r)) if swap else (0.15, 0.4, (r, 0))
    dx = 0.05 if r == 0 else end - 0.25
    row = dict(ROW, f0=f, X=0.25, F=observed, dF=0.01, df0=0, dX=dx + offset)
    point = propagate([row], *ratios)["rows"][0]
    assert all(check["stable"] for check in point["derivative_stability"].values())
    assert point["standard_uncertainty"] >= 0.01
    if offset < 0:
        assert point["warnings"] == []
        assert math.isfinite(point["standardized_residual"])
    else:
        assert point["warnings"] == ["unreliable_linearization"]
        assert point["standardized_residual"] is None


@pytest.mark.parametrize("r,end", [(0, 0.3), (2, math.nextafter(0.2775, 0))])
@pytest.mark.parametrize("corner", [False, True])
def test_exhaustion_on_feed_axis_or_joint_corner(r, end, corner):
    # At the limiting feed 0.16 - 0.01, only the upper conversion touches.
    x = 0.25 if corner else end
    for f, observed, ratios in [(0.16, 0.4, (r, 0)), (0.84, 0.6, (0, r))]:
        row = dict(ROW, f0=f, X=x, F=observed, dF=0.01, df0=0.01, dX=end - x)
        point, interior = propagate([row, dict(row, df0=0.01 - 1e-7)], *ratios)["rows"]
        assert point["warnings"] == ["unreliable_linearization"]
        assert point["standardized_residual"] is None
        assert interior["warnings"] == []
        assert math.isfinite(interior["standardized_residual"])


def test_exhaustion_is_not_extrapolated():
    with pytest.raises(Problem) as error:
        propagate([dict(ROW, f0=0.2, X=0.4, F=0.5)], 0, 0)
    assert error.value.detail["code"] == "exhausted"
    # The nominal state exists, but a local symmetric feed probe is exhausted.
    point = propagate([dict(ROW, f0=0.2, X=0.4 - 1e-12, F=0.49)], 0, 0)["rows"][0]
    assert not point["derivative_stability"]["f0"]["stable"]
    assert point["standard_uncertainty"] is point["standardized_residual"] is None
    json.dumps(point, allow_nan=False)


@pytest.mark.parametrize(
    "change",
    [
        {"f0": True},
        {"X": 0},
        {"X": 1},
        {"F": 1.1},
        {"df0": -0.01},
        {"dX": 2},
        {"dF": float("inf")},
        {"X": float("nan")},
        {"dF": "0.01"},
        {"df0": 10**400},
        {"f0": 0.1, "X": 0.9},
        {"correlation": 0.1},
        {"covariance": []},
        {"weight": 1},
    ],
)
def test_invalid_rows_have_stable_errors(change):
    with pytest.raises(Problem) as error:
        propagate([ROW | change], 1, 1)
    assert error.value.detail["code"] == "invalid_input"
    assert error.value.detail["fields"]
    json.dumps(error.value.detail, allow_nan=False)


@pytest.mark.parametrize("rows", [None, [], [None], [ROW] * 129, [{"f0": 0.3}]])
def test_bounded_complete_rows(rows):
    with pytest.raises(Problem) as error:
        propagate(rows, 1, 1)
    assert error.value.detail["fields"] == ["rows"]


@pytest.mark.parametrize("bad", [True, -1, 1e30, float("nan"), None])
def test_invalid_ratio(bad):
    with pytest.raises(Problem) as error:
        propagate([ROW], 1, bad)
    assert error.value.detail["fields"] == ["r2"]
