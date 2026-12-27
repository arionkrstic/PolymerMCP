import math

import numpy as np
import pytest

from polymermcp.domain import Problem
from polymermcp.kinetics import cumulative_many, drift


def test_reciprocal_ratios_at_trace_conversion_and_exchange():
    # r1*r2=1: residual amounts are p*t**r1 and q*t. Choose t**r1=1/2.
    p = 2.0**-53
    q = 1 - p
    log_t = -p * math.log(2)
    x = p / 2 - q * math.expm1(log_t)
    xs = [x, math.ulp(0.0), x]
    expected = 1 / (1 + 2 * q * math.exp(log_t))
    for f, r, s, fraction, mean in [
        (p, 1 / p, p, expected, p / (2 * x)),
        (q, p, 1 / p, 1 - expected, 1 - p / (2 * x)),
    ]:
        rows = drift(f, r, s, xs)
        assert rows[0] == rows[2]
        assert rows[0]["F1"] == pytest.approx(fraction, abs=2e-14)
        means = [mean, 0.5, mean]
        np.testing.assert_allclose([row["F1_cumulative"] for row in rows], means, rtol=2e-14)
        np.testing.assert_allclose(cumulative_many([f] * 3, xs, r, s), means, rtol=2e-14)


@pytest.mark.parametrize("r,s", [(2, 0.5), (1, 2), (0, 2)])
@pytest.mark.parametrize("f,x", [(1e-200, 1e-200), (1e-310, 1e-10)])
def test_trace_cumulative_survives_underflow_of_consumed_amount(r, s, f, x):
    # To first order in f, the remaining M1 amount is f*(1-X)**(1/s).
    mean = f * (-math.expm1(math.log1p(-x) / s) / x)
    expected = pytest.approx(mean, rel=1e-14, abs=2 * math.ulp(0.0))
    assert drift(f, r, s, [x])[0]["F1_cumulative"] == expected
    assert cumulative_many([0, f], [0.5, x], r, s)[1] == expected


def test_subnormal_conversion_consumes_a_finite_part_of_a_trace():
    # For p=s=X -> 0, r=1, let c be the fraction of M1 consumed.
    # The limiting balance is 2*c - log(1-c) = 1, not the initial rate 1/3.
    p = math.ulp(0.0)
    (point,) = drift(p, 1, p, [p])
    c = point["F1_cumulative"]
    assert 2 * c - math.log1p(-c) == pytest.approx(1, abs=2e-14)
    assert point["F1"] == pytest.approx((1 - c) / (3 - 2 * c), abs=2e-14)
    assert cumulative_many([p, 0.5], [p, 0.1], 1, p)[0] == pytest.approx(c, abs=2e-14)


@pytest.mark.parametrize("f,r,s", [(1 / 16, 2, 0), (15 / 16, 0, 2)])
def test_exact_one_sided_exhaustion_boundary(f, r, s):
    # r=2, s=0: the residual at exhaustion is exactly q**2.
    end = 1 - (15 / 16) ** 2
    below = math.nextafter(end, 0)
    assert drift(f, r, s, [below])[0]["F1"] == pytest.approx(0.5, abs=2e-14)
    for x in [end, math.nextafter(end, 1)]:
        with pytest.raises(Problem) as error:
            drift(f, r, s, [below, x])
        assert error.value.detail["code"] == "exhausted"
        with pytest.raises(Problem) as error:
            cumulative_many([f, f], [below, x], r, s)
        assert error.value.detail["code"] == "exhausted"


@pytest.mark.parametrize("f", [2.0**-53, 1 - 2.0**-53, 2 * math.ulp(0.0)])
def test_alternating_trace_before_exhaustion_is_not_pure(f):
    p = min(f, 1 - f)
    x = 1.5 * p
    (point,) = drift(f, 0, 0, [x])
    assert point["F1"] == point["F1_cumulative"] == 0.5
    with pytest.raises(Problem, match="exhausted"):
        cumulative_many([f], [2 * p], 0, 0)


def test_sharp_transition_when_conversion_matches_preferred_inventory():
    # For s=1 and p=X=1/2, y=m1/m2 satisfies
    # (r-1)*log1p(y) = 1/y - 1 - log(y), hence y ~ 1/sqrt(r).
    r = 1e30
    (point,) = drift(0.5, r, 1, [0.5])
    y = point["f1"] / (1 - point["f1"])
    assert (r - 1) * math.log1p(y) == pytest.approx(1 / y - 1 - math.log(y), rel=1e-13)
    assert point["F1"] == pytest.approx(0.5, abs=1e-13)
    assert drift(0.5, 1, r, [0.5])[0]["F1"] == pytest.approx(0.5, abs=1e-13)


def test_near_alternating_drift_is_amplified_at_high_conversion():
    # With s=0, (1-r)*m1 = m2 - r/2*(2*m2)**r. Here (2*m2)**r
    # differs from one by less than 2e-15, but r is significant vs 1-X.
    r = 2.0**-55
    x = math.nextafter(1.0, 0)
    expected = 0.5 - r / (4 * (1 - x))
    assert drift(0.5, r, 0, [x])[0]["f1"] == pytest.approx(expected, abs=1e-13)
    assert drift(0.5, 0, r, [x])[0]["f1"] == pytest.approx(1 - expected, abs=1e-13)
