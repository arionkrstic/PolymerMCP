import csv
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from polymermcp import kinetics
from polymermcp.domain import Problem
from polymermcp.target import target_feed

EXPECTED_KEYS = ["f0", "X", "f1", "F1", "F1_cumulative", "target"]


def check_result(result: dict[str, float], target: float, x: float, r1: float, r2: float) -> None:
    assert list(result) == EXPECTED_KEYS
    assert all(type(v) is float and math.isfinite(v) for v in result.values())
    assert result["X"] == float(x)
    assert result["target"] == float(target)
    assert 0.0 < result["f0"] < 1.0
    assert 0.0 <= result["f1"] <= 1.0
    assert 0.0 <= result["F1"] <= 1.0
    assert 0.0 <= result["F1_cumulative"] <= 1.0
    assert abs((1.0 - x) * result["f1"] + x * result["F1_cumulative"] - result["f0"]) <= 1e-12
    (point,) = kinetics.drift(result["f0"], r1, r2, [x])
    for key in ("X", "f1", "F1", "F1_cumulative"):
        assert result[key] == point[key]


def ode_cumulative(f0: float, x: float, r1: float, r2: float) -> float:
    def rate(conv: float, state: list[float]) -> list[float]:
        a = state[0]
        b = 1.0 - conv - a
        return [-(r1 * a * a + a * b) / (r1 * a * a + 2.0 * a * b + r2 * b * b)]

    sol = solve_ivp(rate, (0.0, x), [f0], rtol=1e-12, atol=1e-14)
    assert sol.success
    return float((f0 - sol.y[0, -1]) / x)


@pytest.mark.parametrize("target", [0.1, 0.5, 0.73, 1e-100, 1.0 - 1e-12])
@pytest.mark.parametrize("x", [1e-12, 0.4, 0.9999])
def test_ideal_neutral_feed(target: float, x: float) -> None:
    result = target_feed(target, x, 1.0, 1.0)
    check_result(result, target, x, 1.0, 1.0)
    assert result["f0"] == pytest.approx(target, rel=1e-13, abs=0.0)
    assert result["F1_cumulative"] == pytest.approx(target, rel=1e-13, abs=0.0)
    assert result["F1"] == pytest.approx(target, rel=1e-13, abs=0.0)


@pytest.mark.parametrize("r", [0.01, 3.0, 100.0, 1e12, 1e308])
def test_equal_nonunit_azeotrope(r: float) -> None:
    result = target_feed(0.5, 0.5, r, r)
    check_result(result, 0.5, 0.5, r, r)
    assert result["f0"] == pytest.approx(0.5, abs=1e-14)
    assert result["f1"] == pytest.approx(0.5, abs=1e-14)
    assert result["F1"] == pytest.approx(0.5, abs=1e-14)


@pytest.mark.parametrize(
    "target,x,r1,r2,expected_f0",
    [
        # For r1=2, r2=0.5: m1/m10 = (m2/m20)^2.
        (5 / 12, 0.4, 2.0, 0.5, 0.3),  # s = 2/3
        (0.5, 0.6, 2.0, 0.5, 0.4),  # s = 1/2
        (0.6, 0.625, 2.0, 0.5, 0.5),  # s = 1/2
        (7 / 12, 0.4, 0.5, 2.0, 0.7),
        (0.5, 0.6, 0.5, 2.0, 0.6),
        (0.4, 0.625, 0.5, 2.0, 0.5),
    ],
)
def test_reciprocal_exact_points(
    target: float, x: float, r1: float, r2: float, expected_f0: float
) -> None:
    result = target_feed(target, x, r1, r2)
    check_result(result, target, x, r1, r2)
    assert result["f0"] == pytest.approx(expected_f0, rel=1e-13, abs=1e-14)
    assert result["F1_cumulative"] == pytest.approx(target, rel=1e-13, abs=1e-14)


def test_reciprocal_synthetic_csv() -> None:
    with (Path(__file__).parents[1] / "examples" / "synthetic.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 15
    for row in rows:
        expected_f0 = float(row["f0"])
        x = float(row["X"])
        target = float(row["F"])
        result = target_feed(target, x, 2.0, 0.5)
        check_result(result, target, x, 2.0, 0.5)
        assert result["f0"] == pytest.approx(expected_f0, abs=1e-10)
        assert result["F1_cumulative"] == pytest.approx(target, abs=1e-13)


def test_analytic_trace_and_initial_limits() -> None:
    # Trace M1 with r2=0.5: remaining M1 ~ f0*(1-X)**2, so F1_cum ~ f0*(1-(1-X)**2)/X = 1.5*f0.
    trace = 1e-100
    res_trace = target_feed(trace, 0.5, 2.0, 0.5)
    check_result(res_trace, trace, 0.5, 2.0, 0.5)
    assert res_trace["f0"] == pytest.approx((2.0 / 3.0) * trace, rel=1e-13, abs=0.0)

    # Near-zero conversion: instant(0.5, 1.0, 0.5) = 4/7.
    res_init = target_feed(4.0 / 7.0, 1e-12, 1.0, 0.5)
    check_result(res_init, 4.0 / 7.0, 1e-12, 1.0, 0.5)
    assert res_init["f0"] == pytest.approx(0.5, abs=1e-11)


@pytest.mark.parametrize(
    "target,x,r1,r2",
    [
        (0.3, 0.8, 0.05, 20.0),
        (0.42, 0.55, 2.7, 0.35),
        (0.25, 0.85, 0.2, 3.5),
        (0.75, 0.3, 0.05, 15.0),
        (0.5, 0.99, 0.2, 5.0),
        (1e-12, 0.5, 2.0, 0.5),
    ],
)
def test_component_symmetry(target: float, x: float, r1: float, r2: float) -> None:
    left = target_feed(target, x, r1, r2)
    right = target_feed(1.0 - target, x, r2, r1)
    check_result(left, target, x, r1, r2)
    check_result(right, 1.0 - target, x, r2, r1)
    for key in ("f0", "f1", "F1", "F1_cumulative", "target"):
        assert left[key] + right[key] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "target,x,r1,r2",
    [
        (0.4, 0.65, 5.0, 0.7),
        (0.25, 0.85, 0.2, 3.5),
        (0.75, 0.3, 0.05, 15.0),
        (0.2, 0.9, 0.1, 10.0),
        (0.2, 0.99, 0.01, 0.5),
    ],
)
def test_harder_mixed_ratios_against_mole_ode(
    target: float, x: float, r1: float, r2: float
) -> None:
    result = target_feed(target, x, r1, r2)
    check_result(result, target, x, r1, r2)
    assert result["F1_cumulative"] == pytest.approx(target, rel=1e-12, abs=1e-12)
    assert ode_cumulative(result["f0"], x, r1, r2) == pytest.approx(target, abs=1e-9)


@pytest.mark.parametrize(
    "target,x,r1,r2",
    [
        (0.5, 0.5, 0.05, 20.0),
        (0.5, 0.5, 0.02, 50.0),
        (0.5, 0.5, 10.0, 0.01),
        (0.5, 0.5, 1e-6, 1e-6),
        (0.5000001, 0.5, 1e-6, 1e-6),
        (0.5, 0.5, 1e12, 1.0),
        (0.5, 0.5, 1e16, 1.0),
        (0.5, 0.7, 0.01, 0.5),
        (0.5, 1e-12, 0.1, 10.0),
        (0.3, 1e-12, 1e6, 1e-6),
        (1e-6, 1e-12, 1e-12, 1e12),
    ],
)
def test_harder_extreme_resolvable_cases(target: float, x: float, r1: float, r2: float) -> None:
    result = target_feed(target, x, r1, r2)
    check_result(result, target, x, r1, r2)
    scale = min(target, 1.0 - target)
    assert abs(result["F1_cumulative"] - target) <= 1e-9 * scale


def test_accepts_non_float_real_numbers() -> None:
    result = target_feed(Fraction(5, 12), Fraction(2, 5), 2, np.float64(0.5))  # type: ignore[arg-type]
    check_result(result, 5 / 12, 0.4, 2.0, 0.5)
    assert result["f0"] == pytest.approx(0.3, abs=1e-13)


@pytest.mark.parametrize(
    "target,x,r1,r2",
    [
        # Flat near-alternating plateaus / severe ill conditioning.
        (0.5, 0.5, 1e-10, 1e-10),
        (0.5, 0.5, 1e-12, 1e-12),
        (0.5, 0.5, 1e-14, 1e-14),
        (0.5, 0.5, 1e-20, 1e-20),
        # Boundary-collapsed feeds indistinguishable from exhaustion endpoints in float64.
        (0.5, 0.5, 1e20, 1.0),
        (0.5, 0.5, 1.0, 1e20),
        (0.5, 0.5, 1e20, 1e-20),
        (0.5, 0.5, 0.001, 1.0),
        (0.5, 0.5, 1000.0, 0.001),
        (0.5, 0.7, 0.001, 0.2),
        (0.5, 0.999999999999, 2.0, 0.5),
        (0.5, 0.9999999999999999, 2.0, 0.5),
        # Unrepresentable sub-ulp trace feed.
        (math.ulp(0.0), 0.5, 1e300, 1e-300),
    ],
)
def test_numerical_failure_cases_raise(target: float, x: float, r1: float, r2: float) -> None:
    with pytest.raises(Problem) as exc_info:
        target_feed(target, x, r1, r2)
    assert exc_info.value.detail["code"] == "numerical_failure"


def test_false_endpoint_and_corrupt_drift_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    def false_low(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        return [{"X": xs[0], "f1": 0.0, "F1": 0.5, "F1_cumulative": 0.5 if f0 <= 0.25 else 0.9}]

    monkeypatch.setattr(kinetics, "drift", false_low)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"

    def false_high(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        return [{"X": xs[0], "f1": 1.0, "F1": 0.5, "F1_cumulative": 0.5 if f0 >= 0.75 else 0.1}]

    monkeypatch.setattr(kinetics, "drift", false_high)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"

    def constant_target(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        return [{"X": xs[0], "f1": f0, "F1": 0.5, "F1_cumulative": 0.5}]

    monkeypatch.setattr(kinetics, "drift", constant_target)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"

    def nan_drift(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        return [{"X": xs[0], "f1": f0, "F1": math.nan, "F1_cumulative": math.nan}]

    monkeypatch.setattr(kinetics, "drift", nan_drift)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"

    def bad_balance(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        return [{"X": xs[0], "f1": 0.0, "F1": f0, "F1_cumulative": f0}]

    monkeypatch.setattr(kinetics, "drift", bad_balance)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"


def test_verification_drift_failure_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_drift = kinetics.drift
    calls = 0

    def shifted_last(f0: float, r1: float, r2: float, xs: list[float]) -> list[dict[str, float]]:
        nonlocal calls
        calls += 1
        row = real_drift(f0, r1, r2, xs)[0]
        if calls >= 5:
            row["F1_cumulative"] = min(1.0, row["F1_cumulative"] + 0.01)
        return [row]

    monkeypatch.setattr(kinetics, "drift", shifted_last)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"


def test_brentq_nonconvergence_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy import optimize

    class FakeInfo:
        converged = False

    def fake_brentq(*args: object, **kwargs: object) -> tuple[float, FakeInfo]:
        return 0.5, FakeInfo()

    monkeypatch.setattr(optimize, "brentq", fake_brentq)
    with pytest.raises(Problem) as exc_info:
        target_feed(0.5, 0.5, 1.0, 1.0)
    assert exc_info.value.detail["code"] == "numerical_failure"


@pytest.mark.parametrize(
    "args",
    [
        # Booleans and numpy booleans in every argument slot.
        (True, 0.5, 1.0, 1.0),
        (False, 0.5, 1.0, 1.0),
        (0.5, True, 1.0, 1.0),
        (0.5, 0.5, True, 1.0),
        (0.5, 0.5, 1.0, False),
        (np.bool_(True), 0.5, 1.0, 1.0),
        (0.5, 0.5, np.bool_(True), 1.0),
        # Strings, None, complex, Decimal, containers, overflow ints.
        ("0.5", 0.5, 1.0, 1.0),
        (0.5, "0.5", 1.0, 1.0),
        (0.5, 0.5, "1.0", 1.0),
        (0.5, 0.5, 1.0, "1.0"),
        (None, 0.5, 1.0, 1.0),
        (0.5 + 0j, 0.5, 1.0, 1.0),
        (Decimal("0.5"), 0.5, 1.0, 1.0),
        ([0.5], 0.5, 1.0, 1.0),
        (0.5, 0.5, 10**400, 1.0),
        # target out of (0, 1) or non-finite.
        (0, 0.5, 1.0, 1.0),
        (-0.0, 0.5, 1.0, 1.0),
        (1, 0.5, 1.0, 1.0),
        (-0.1, 0.5, 1.0, 1.0),
        (1.1, 0.5, 1.0, 1.0),
        (math.nan, 0.5, 1.0, 1.0),
        (math.inf, 0.5, 1.0, 1.0),
        (-math.inf, 0.5, 1.0, 1.0),
        # X out of (0, 1) or non-finite.
        (0.5, 0, 1.0, 1.0),
        (0.5, -0.0, 1.0, 1.0),
        (0.5, 1, 1.0, 1.0),
        (0.5, -0.1, 1.0, 1.0),
        (0.5, 1.1, 1.0, 1.0),
        (0.5, math.nan, 1.0, 1.0),
        (0.5, math.inf, 1.0, 1.0),
        # Ratios not strictly positive or non-finite.
        (0.5, 0.5, 0, 1.0),
        (0.5, 0.5, -0.0, 1.0),
        (0.5, 0.5, 1.0, 0),
        (0.5, 0.5, -1.0, 1.0),
        (0.5, 0.5, 1.0, -1e-12),
        (0.5, 0.5, math.nan, 1.0),
        (0.5, 0.5, 1.0, math.inf),
        (0.5, 0.5, -math.inf, 1.0),
    ],
)
def test_invalid_inputs_raise(args: tuple[object, object, object, object]) -> None:
    with pytest.raises(Problem) as exc_info:
        target_feed(*args)  # type: ignore[arg-type]
    assert exc_info.value.detail["code"] == "invalid_input"
