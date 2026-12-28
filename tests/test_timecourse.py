import math
import sys
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from polymermcp.domain import Problem
from polymermcp.timecourse import time_at_conversion


def check_result(result: dict[str, float | bool], *, exact: bool) -> None:
    assert list(result) == ["minutes", "lower_minutes", "upper_minutes", "exact"]
    for key in ("minutes", "lower_minutes", "upper_minutes"):
        value = result[key]
        assert type(value) is float
        assert math.isfinite(value) and value >= 0.0
        assert math.copysign(1.0, value) == 1.0
    assert type(result["exact"]) is bool
    assert result["exact"] is exact
    lower = float(result["lower_minutes"])
    upper = float(result["upper_minutes"])
    estimate = float(result["minutes"])
    assert lower <= estimate <= upper
    if exact:
        assert lower == estimate == upper
    else:
        assert lower < upper


def test_endpoints_and_exact_observations():
    times = [0.0, 2.5, 9.0, 25.0]
    convs = [0.0, 0.2, 0.75, 1.0]
    for t, x in zip(times, convs, strict=True):
        result = time_at_conversion(times, convs, x)
        check_result(result, exact=True)
        assert result == {
            "minutes": t,
            "lower_minutes": t,
            "upper_minutes": t,
            "exact": True,
        }


def test_negative_zero_normalized():
    result = time_at_conversion([-0.0, 10.0], [-0.0, 0.5], -0.0)
    check_result(result, exact=True)
    assert result["minutes"] == 0.0


def test_irregular_intervals_and_bracketing():
    times = [0.0, 1.5, 4.0, 15.0, 120.0]
    convs = [0.0, 0.12, 0.32, 0.65, 0.95]
    result = time_at_conversion(times, convs, 0.485)
    check_result(result, exact=False)
    assert result["lower_minutes"] == 4.0
    assert result["upper_minutes"] == 15.0
    assert result["minutes"] == pytest.approx(9.5, rel=0, abs=1e-12)

    late = time_at_conversion(times, convs, 0.75)
    check_result(late, exact=False)
    assert late["lower_minutes"] == 15.0
    assert late["upper_minutes"] == 120.0
    assert late["minutes"] == pytest.approx(50.0, rel=0, abs=1e-12)


def test_nonzero_initial_conversion_and_time():
    times = [5.0, 12.0, 30.0]
    convs = [0.15, 0.45, 0.85]
    start = time_at_conversion(times, convs, 0.15)
    check_result(start, exact=True)
    assert start["minutes"] == 5.0

    mid = time_at_conversion(times, convs, 0.30)
    check_result(mid, exact=False)
    assert mid["lower_minutes"] == 5.0
    assert mid["upper_minutes"] == 12.0
    assert mid["minutes"] == pytest.approx(8.5, rel=0, abs=1e-12)

    end = time_at_conversion(times, convs, 0.85)
    check_result(end, exact=True)
    assert end["minutes"] == 30.0

    for outside in (0.0, 0.149999999999999, 0.850000000000001, 1.0):
        with pytest.raises(Problem) as exc:
            time_at_conversion(times, convs, outside)
        assert exc.value.detail["fields"] == ["target"]


def test_analytical_linear_oracle_and_non_mutation():
    # Analytical oracle: X(t) = x0 + k * (t - t0) => t(X) = t0 + (X - x0) / k.
    t0, x0, k = 3.0, 0.1, 0.02
    times = [3.0, 4.5, 11.0, 23.25, 43.0]
    convs = [x0 + k * (t - t0) for t in times]
    times_before, convs_before = list(times), list(convs)

    for target in (0.12, 0.25, 0.4, 0.71, 0.89):
        result = time_at_conversion(times, convs, target)
        check_result(result, exact=False)
        oracle = t0 + (target - x0) / k
        assert result["minutes"] == pytest.approx(oracle, rel=1e-14, abs=1e-14)

    assert times == times_before
    assert convs == convs_before


def test_ints_tuples_and_length_bounds():
    pair = time_at_conversion([0, 10], [0, 1], 0.25)
    check_result(pair, exact=False)
    assert pair == {
        "minutes": 2.5,
        "lower_minutes": 0.0,
        "upper_minutes": 10.0,
        "exact": False,
    }
    as_tuples = time_at_conversion((0, 10), (0, 1), 0.25)  # type: ignore[arg-type]
    assert as_tuples == pair

    n = 10_000
    times = [float(i) for i in range(n)]
    convs = [i / (n - 1) for i in range(n)]
    result = time_at_conversion(times, convs, (5000.5) / (n - 1))
    check_result(result, exact=False)
    assert result["lower_minutes"] == 5000.0
    assert result["upper_minutes"] == 5001.0
    assert result["minutes"] == pytest.approx(5000.5, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "times,convs,target",
    [
        # Plateaus and declining conversion
        ([0.0, 1.0], [0.2, 0.2], 0.2),
        ([0.0, 1.0, 2.0], [0.1, 0.5, 0.5], 0.3),
        ([0.0, 1.0], [0.6, 0.4], 0.5),
        ([0.0, 1.0, 2.0], [0.1, 0.6, 0.5], 0.1),
        # Duplicate and decreasing / unsorted time
        ([1.0, 1.0], [0.1, 0.2], 0.15),
        ([0.0, 5.0, 5.0, 10.0], [0.1, 0.3, 0.6, 0.9], 0.2),
        ([-0.0, 0.0], [0.1, 0.2], 0.15),
        ([10.0, 5.0], [0.2, 0.8], 0.5),
        ([0.0, 10.0, 5.0], [0.1, 0.5, 0.9], 0.5),
        # Booleans, strings, bytes, complex, Decimal, None
        ([False, True], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [False, 1.0], 0.5),
        ([0.0, 1.0], [0.0, 1.0], True),
        ([0.0, 1.0], [0.0, 1.0], False),
        ([np.bool_(False), 1.0], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [0.0, np.bool_(True)], 0.5),
        ([0.0, 1.0], [0.0, 1.0], np.bool_(True)),
        (["0.0", 1.0], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [0.0, "1.0"], 0.5),
        ([0.0, 1.0], [0.0, 1.0], "0.5"),
        ("01", [0.0, 1.0], 0.5),
        ([0.0, 1.0], b"01", 0.5),
        ([0.0, 1.0], [0.0, 1.0], None),
        ([0.0, 1 + 0j], [0.0, 1.0], 0.5),
        ([0.0, Decimal("1.0")], [0.0, 1.0], 0.5),
        ({0.0, 1.0}, [0.0, 1.0], 0.5),
        ({0.0: 0.0, 1.0: 1.0}, [0.0, 1.0], 0.5),
        (None, [0.0, 1.0], 0.5),
        # Nonfinite
        ([0.0, math.nan], [0.0, 1.0], 0.5),
        ([0.0, math.inf], [0.0, 1.0], 0.5),
        ([-math.inf, 1.0], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [0.0, math.nan], 0.5),
        ([0.0, 1.0], [0.0, math.inf], 0.5),
        ([0.0, 1.0], [0.0, 1.0], math.nan),
        ([0.0, 1.0], [0.0, 1.0], math.inf),
        ([0.0, 1.0], [0.0, 1.0], -math.inf),
        ([0.0, np.nan], [0.0, 1.0], 0.5),
        # Negatives and conversions outside [0, 1]
        ([-1.0, 1.0], [0.0, 1.0], 0.5),
        ([-1e-300, 1.0], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [-0.01, 1.0], 0.5),
        ([0.0, 1.0], [0.0, 1.000000000000001], 0.5),
        ([0.0, 1.0], [0.0, 1.0], -1e-12),
        ([0.0, 1.0], [0.0, 1.0], 1.0 + 1e-12),
        # Lengths unequal or outside 2..10000
        ([], [], 0.5),
        ([0.0], [0.5], 0.5),
        ([0.0, 1.0], [0.1, 0.5, 0.9], 0.5),
        ([0.0, 1.0, 2.0], [0.1, 0.9], 0.5),
        ([float(i) for i in range(10_001)], [i / 10_000 for i in range(10_001)], 0.5),
        # Overflowing / float-collapsing ints
        ([0, 10**400], [0.0, 1.0], 0.5),
        ([0.0, 1.0], [0, 10**400], 0.5),
        ([0.0, 1.0], [0.0, 1.0], 10**400),
        ([10**20, 10**20 + 1], [0.0, 1.0], 0.5),
    ],
)
def test_invalid_inputs(times, convs, target):
    with pytest.raises(Problem) as exc:
        time_at_conversion(times, convs, target)
    assert exc.value.detail["code"]
    assert exc.value.detail["fields"]


def test_numerical_extremes():
    # Large endpoints: no intermediate overflow
    huge = time_at_conversion([0.0, 1e308], [0.0, 1.0], 0.5)
    check_result(huge, exact=False)
    assert huge["minutes"] == 5e307

    top = sys.float_info.max
    upper_mid = time_at_conversion([1e308, top], [0.0, 1.0], 0.5)
    check_result(upper_mid, exact=False)
    expected_mid = float((Fraction(1e308) + Fraction(top)) / 2)
    assert upper_mid["minutes"] == expected_mid

    # Tiny conversion span with huge time range
    tiny_to_huge = time_at_conversion([0.0, 1e308], [0.0, 1e-308], 5e-309)
    check_result(tiny_to_huge, exact=False)
    assert tiny_to_huge["minutes"] == float(Fraction(1e308) * Fraction(5e-309) / Fraction(1e-308))

    # Subnormal target with huge time range
    sub = math.nextafter(0.0, 1.0)
    mixed = time_at_conversion([0.0, 1e308], [0.0, 1.0], sub)
    check_result(mixed, exact=False)
    assert mixed["minutes"] == float(Fraction(1e308) * Fraction(sub))

    # Tiny conversion span at zero and near one
    tiny_span = time_at_conversion([0.0, 10.0], [0.0, 2 * sub], sub)
    check_result(tiny_span, exact=False)
    assert tiny_span["minutes"] == 5.0

    prev1 = math.nextafter(1.0, 0.0)
    prev2 = math.nextafter(prev1, 0.0)
    near_one = time_at_conversion([10.0, 20.0], [prev2, 1.0], prev1)
    check_result(near_one, exact=False)
    assert near_one["minutes"] == 15.0

    # Extremely tiny time span and rounding to endpoint does not set exact=True
    rounded = time_at_conversion([1.0, 2.0], [0.0, 1.0], 1e-100)
    check_result(rounded, exact=False)
    assert rounded["minutes"] == 1.0
    assert rounded["lower_minutes"] == 1.0
    assert rounded["upper_minutes"] == 2.0

    tiny_time = time_at_conversion([0.0, 1e-320], [0.0, 1.0], 0.5)
    check_result(tiny_time, exact=False)
    assert tiny_time["lower_minutes"] == 0.0
    assert tiny_time["upper_minutes"] == 1e-320

    # Tiny time step relative to large base time
    base = 1e15
    relative = time_at_conversion([base, base + 1.0], [0.0, 1.0], 0.25)
    check_result(relative, exact=False)
    expected_rel = float(Fraction(base) + Fraction(1, 4))
    assert relative["minutes"] == expected_rel
