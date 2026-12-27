import csv
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from polymermcp.domain import Problem
from polymermcp.kinetics import cumulative_many, drift, instant


def test_instant():
    assert instant(0.5, 1, 0.5) == pytest.approx(4 / 7)
    assert instant(0.25, 0, 0) == 0.5
    assert instant(0.4, 1, 1) == pytest.approx(0.4)
    assert instant(0.3, 0.7, 3) + instant(0.7, 3, 0.7) == pytest.approx(1)


def check_balance(f0, row):
    x = row["X"]
    assert list(row) == ["X", "f1", "F1", "F1_cumulative"]
    assert all(type(v) is float and 0 <= v <= 1 for v in row.values())
    assert abs((1 - x) * row["f1"] + x * row["F1_cumulative"] - f0) <= 1e-7
    assert -1e-12 <= f0 - x * row["F1_cumulative"] <= 1 - x + 1e-12


def test_analytic_csv():
    with (Path(__file__).parents[1] / "examples" / "synthetic.csv").open(newline="") as data:
        rows = list(csv.DictReader(data))
    f, x, expected = (np.array([float(r[k]) for r in rows]) for k in ("f0", "X", "F"))
    assert len(rows) == 15
    np.testing.assert_allclose(cumulative_many(f, x, 2, 0.5), expected, atol=1e-10, rtol=0)
    for feed, conversion, target in zip(f, x, expected, strict=True):
        (point,) = drift(feed, 2, 0.5, [conversion])
        check_balance(feed, point)
        assert point["F1_cumulative"] == pytest.approx(target, abs=1e-10)


@pytest.mark.parametrize("f,r,s", [(0, 0, 1), (1, 2, 0), (0.37, 1, 1), (0.5, 3, 3), (0.5, 0, 0)])
def test_stationary(f, r, s):
    assert instant(f, r, s) == pytest.approx(f)
    for point in drift(f, r, s, [1e-18, 0.4, 0.999999]):
        check_balance(f, point)
        assert [point[k] for k in ("f1", "F1", "F1_cumulative")] == pytest.approx([f] * 3)


@pytest.mark.parametrize(
    "f,r,s",
    [(0.24, 2, 2), (0.31, 0.4, 0.4), (0.73, 1, 1.4), (0.2, 5, 0.7), (0.72, 2, 0)],
)
def test_independent_mole_ode_and_swap(f, r, s):
    # Integrate remaining moles directly in conversion, not mole fractions.
    def rate(x, y):
        a = y[0]
        b = 1 - x - a
        return [-(r * a**2 + a * b) / (r * a**2 + 2 * a * b + s * b**2)]

    ref = solve_ivp(rate, (0, 0.7), [f], dense_output=True, rtol=1e-12, atol=1e-14)
    assert ref.success
    xs = [0.7, 0.1, 0.1, 0.42]
    points = drift(f, r, s, xs)
    swapped = drift(1 - f, s, r, xs)
    assert [p["X"] for p in points] == xs
    for x, p, other in zip(xs, points, swapped, strict=True):
        check_balance(f, p)
        a = ref.sol(x)[0]
        assert p["f1"] == pytest.approx(a / (1 - x), abs=1e-9)
        assert p["F1"] == pytest.approx(-rate(x, [a])[0], abs=1e-9)
        assert p["F1_cumulative"] == pytest.approx((f - a) / x, abs=1e-9)
        for key in ("f1", "F1", "F1_cumulative"):
            assert p[key] + other[key] == pytest.approx(1, abs=1e-11)


def test_tiny_and_nearly_complete_in_one_batch():
    xs = [1e-20, 1e-12, math.nextafter(1, 0)]
    points = drift(0.5, 1, 0.5, xs)
    for p in points:
        check_balance(0.5, p)
    for p in points[:2]:
        assert p["F1_cumulative"] == pytest.approx(4 / 7, abs=1e-12)
    assert points[-1]["F1_cumulative"] == pytest.approx(0.5, abs=1e-12)
    assert points[-1]["f1"] < 1e-12


def test_subnormal_conversion_uses_initial_limit():
    point = drift(0.5, 1, 0.5, [math.nextafter(0, 1)])[0]
    assert point["f1"] == 0.5
    assert point["F1_cumulative"] == pytest.approx(4 / 7, abs=1e-15)


def test_trace_monomer_retained_after_swap():
    # With r1=0 and r2=1, drift of this trace is second order in f0.
    point = drift(1e-19, 0, 1, [0.2])[0]
    for key in ("f1", "F1", "F1_cumulative"):
        assert point[key] == pytest.approx(1e-19, rel=1e-12, abs=0)


def test_alternating_and_exhaustion():
    for p in drift(0.2, 0, 0, [0.1, 0.399999999]):
        assert p["f1"] == pytest.approx((0.2 - p["X"] / 2) / (1 - p["X"]), abs=1e-12)
        assert p["F1"] == p["F1_cumulative"] == 0.5
    end = 1 - 0.5 * math.exp(-1)  # r1=1, r2=0: m1/m2=1+log(m2/m20)
    check_balance(0.5, drift(0.5, 1, 0, [end - 1e-8])[0])
    for f, r, s, x in [(0.2, 0, 0, 0.4), (0.75, 0, 0, 0.51), (0.5, 1, 0, end + 1e-8)]:
        with pytest.raises(Problem):
            drift(f, r, s, [0.1, x])
        with pytest.raises(Problem):
            cumulative_many([f], [x], r, s)


@pytest.mark.parametrize(
    "args",
    [
        (1, 0, 1),
        (0, 1, 0),
        (-0.1, 1, 1),
        (True, 1, 1),
        (0.5, -1, 1),
        (0.5, math.nan, 1),
        (0.5, 1, math.inf),
    ],
)
def test_invalid_or_singular(args):
    with pytest.raises(Problem):
        instant(*args)
    with pytest.raises(Problem):
        drift(*args, [0.2])


@pytest.mark.parametrize("xs", [[], [0], [1], [0.2, -1], [math.nan], ["0.4"], [False]])
def test_bad_conversion(xs):
    with pytest.raises(Problem):
        drift(0.5, 1, 1, xs)


def test_batch_shape_and_extremes():
    with pytest.raises(Problem):
        cumulative_many([0.1, 0.2], [0.2], 1, 1)
    with pytest.raises(Problem):
        cumulative_many([True, 0.2], [0.1, 0.2], 1, 1)
    feeds = [0, 0.01, 0.5, 0.99, 1]
    xs = [0.05, 0.5, 0.99, 1e-15, 0.9]
    values = cumulative_many(feeds, xs, 100, 1e-5)
    for f, x, value in zip(feeds, xs, values, strict=True):
        (point,) = drift(f, 100, 1e-5, [x])
        check_balance(f, point)
        assert value == pytest.approx(point["F1_cumulative"], abs=1e-11)
