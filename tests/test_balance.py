"""Independent closed-batch material balances; only synthetic values used here."""

import pytest

from polymermcp.balance import check_balance
from polymermcp.domain import Problem


def test_feed_rounding_can_explain_small_residual_but_not_large_one():
    # At 50% conversion the initial feed is the arithmetic mean of both fractions.
    exact = check_balance(0.5, 0.5, 0.3, 0.7, 0)
    assert exact["compatible"] and abs(exact["residual"]) < 1e-15
    small = check_balance(0.51, 0.5, 0.3, 0.7, 0.005)
    assert small["compatible"] and small["residual"] == pytest.approx(0.01)
    large = check_balance(0.52, 0.5, 0.3, 0.7, 0.005)
    assert not large["compatible"]
    assert large["minimum_gap"] == pytest.approx(0.008)
    assert check_balance(0.48, 0.5, 0.7, 0.3, 0.005)["minimum_gap"] == pytest.approx(0.008)


def test_intervals_cannot_extend_beyond_physical_bounds():
    assert not check_balance(0.99, 0.5, 1, 0.94, 0.005)["compatible"]
    assert check_balance(0.5, 0.5, 0, 1, 0.005)["compatible"]


@pytest.mark.parametrize(
    "i,bad", [(0, -1), (1, 0), (1, 1), (2, True), (3, 2), (4, -0.01), (4, float("nan"))]
)
def test_bad_balance_inputs(i, bad):
    args = [0.5, 0.5, 0.3, 0.7, 0.005]
    args[i] = bad
    with pytest.raises(Problem):
        check_balance(*args)
