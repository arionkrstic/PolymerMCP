"""Independent synthetic controls through the public design APIs."""

import math

import numpy as np
import pytest

from polymermcp.design import Campaign, information
from polymermcp.domain import Problem


def point(f, x=0.2, sd=0.01):
    return {"f0": f, "X": x, "dF": sd}


def row(f, name, x=0.2):
    return dict(point(f, x), run_id=name, group=name, F=f)


@pytest.mark.parametrize(
    "f, x, z, ratios",
    [
        (0.9999, 0.2, 0.5, [1, 1]),
        (0.75, 0.9999, 0.99999, [2, 4]),
        (0.8, 0.9999, 0.99999, [2, 5]),  # equality only up to decimal input roundoff
    ],
)
def test_constant_feed_is_one_direction_even_across_conversions(f, x, z, ratios):
    # At fixed f, every ratio pair on (r1-1)*f = (r2-1)*(1-f) gives F=f
    # for all X. All gradients annihilate the tangent to this line.
    rows = [row(f, "a", x), row(f, "b", z)]
    grid = [point(f, z), point(0.5)]
    result = information(rows, *ratios, grid, draws=[ratios, [2, 0.5]])
    assert [(p["f0"], p["rank_after"]) for p in result] == [(0.5, 2), (f, 1)]
    for p in result:
        assert p["rank_before"] == 1
        assert p["uncertainty"] is p["logdet_gain"] is None
        robust = p["robustness"]
        assert robust["singular_draws"] == 1
        assert robust["min_rank_after"] == p["rank_after"]
        assert robust["min_logdet_gain"] is robust["mean_logdet_gain"] is None


def test_correlated_full_rank_by_interpolation_in_feed():
    # At equal X and ideal ratios g(f)/(f*(1-f)) is affine in f. Express
    # the candidate in the two measured rows without forming J.T @ J.
    a, b = 0.9999, 0.9999001
    result = information([row(a, "a"), row(b, "b")], 1, 1, [point(0.75), point(0.25)])
    assert [p["f0"] for p in result] == [0.25, 0.75]
    for p in result:
        f = p["f0"]
        scale = f * (1 - f) / (b - a)
        leverage = scale * math.hypot((b - f) / (a * (1 - a)), (f - a) / (b * (1 - b)))
        assert p["uncertainty"] == pytest.approx(0.01 * leverage, rel=1e-8)
        assert p["logdet_gain"] == pytest.approx(math.log1p(leverage**2), abs=1e-7)


@pytest.mark.parametrize("sd", [1e-200, 1e200])
def test_candidate_noise_does_not_change_mean_uncertainty_or_cold_rank(sd):
    # Repeating one of two independent rows gives exactly its original SD.
    grid = [point(0.25, sd=sd)]
    (repeat,) = information([row(0.25, "a"), row(0.75, "b")], 1, 1, grid)
    assert repeat["uncertainty"] == pytest.approx(0.01)
    gain = 2 * math.log(math.hypot(1, 0.01 / sd))
    assert repeat["logdet_gain"] == pytest.approx(gain, abs=1e-10)
    assert information([], 1, 1, grid)[0]["rank_after"] == 1


def campaign(xs, seed=0, feasible=None, lower=0):
    return Campaign(
        "synthetic",
        [{"id": str(i), "values": {"x": x}, "cost": 1} for i, x in enumerate(xs)],
        parameters={"x": {"lower": lower, "upper": 1, "decimals": 3, "unit": "fraction"}},
        objective="response",
        direction="maximize",
        unit="score",
        cost_unit="credits",
        seed=seed,
        feasible=feasible,
    )


def test_feasibility_requires_boolean_decision_after_rounding():
    with pytest.raises(Problem):
        campaign([0.2004], feasible=lambda v: math.nan)
    c = campaign([0.2004], feasible=lambda v: np.equal(v["x"], 0.2))
    assert c.ask()["values"] == {"x": 0.2}


def test_maximin_does_not_collapse_distinct_points_far_from_lower_bound():
    c = campaign([0, 0.002, 0.003], seed=1, lower=-1e15)
    first = c.ask()
    assert first["candidate_id"] == "0"
    c.reserve(first)
    assert c.ask()["candidate_id"] == "2"


@pytest.mark.parametrize("xs", [[0.1, 0.2, 0.3], [0.561, 0.562, 0.563]])
def test_decimal_maximin_tie_uses_seed_order(xs):
    c = campaign(xs, seed=5)
    middle = c.ask()
    assert middle["candidate_id"] == "1"
    c.reserve(middle)
    assert c.ask()["candidate_id"] == c.ask("random")["candidate_id"] == "2"


def measure(c, value):
    p = c.ask("optimizer")
    key = p["candidate_id"]
    c.tell(key, value(int(key)), unit="score", reviewer="r", version=c.reserve(p))
    return key


def test_symmetric_acquisition_tie_uses_seed_order():
    c = campaign([0, 0.25, 0.5, 0.75, 1])
    assert {measure(c, lambda i: int(i == 2)) for _ in range(3)} == {"0", "2", "4"}
    assert c.ask("optimizer")["candidate_id"] == c.ask("random")["candidate_id"] == "3"


@pytest.mark.parametrize("offset", [0, 10**15])
def test_standardized_gp_matches_direct_solve_regardless_of_offset(offset):
    c = campaign([i / 10 for i in range(11)])
    ids = [int(measure(c, lambda i: offset + i)) for _ in range(3)]
    observed = np.array(ids, dtype=float)
    remaining = np.array(sorted(set(range(11)) - set(ids)))
    # Work in integer grid steps (length scale 2.5), remove the offset exactly.
    y = (observed - observed.mean()) / observed.std()
    kernel = np.exp(-0.5 * ((observed[:, None] - observed) / 2.5) ** 2)
    cross = np.exp(-0.5 * ((observed[:, None] - remaining) / 2.5) ** 2)
    weights = np.linalg.solve(kernel + 1e-6 * np.eye(3), cross)
    ucb = y @ weights + 2 * np.sqrt(1 - (weights * cross).sum(axis=0))
    assert c.ask("optimizer")["candidate_id"] == str(remaining[ucb.argmax()])
