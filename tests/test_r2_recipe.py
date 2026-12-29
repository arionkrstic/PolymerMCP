"""Synthetic checks for the finite, approved feed review."""

import json
import math

import pytest

from polymermcp import kinetics
from polymermcp.domain import Problem
from polymermcp.target import target_feed
from polymermcp.target_window import rank_feeds


def test_ideal_analytic_grid_and_inclusive_window() -> None:
    # Equal unit ratios give F_cumulative = f0 at every conversion.
    feeds = [0.75, 0.375, 0.5]
    draws = [[1, 1]] * 100
    result = rank_feeds(feeds, 0.83, 0.5, 0.125, draws)
    assert result == rank_feeds([0.5, 0.375, 0.75, 0.5], 0.83, 0.5, 0.125, draws)
    assert feeds == [0.75, 0.375, 0.5]
    rows = result["ranked"]
    assert [r["f0"] for r in rows] == [0.5, 0.375, 0.75]
    assert [r["fraction_in_tolerance"] for r in rows] == [1, 1, 0]
    for row in rows:
        expected = abs(row["f0"] - 0.5)
        assert row["mean_abs_deviation"] == row["max_abs_deviation"] == expected
    assert result["draw_count"] == 100 and result["distinct_draw_count"] == 1
    assert "collapsed_draws" in result["abstentions"]
    assert result["review_feed"] is None
    json.dumps(result, allow_nan=False)


def test_documented_example_retains_paired_draws_and_multiplicity() -> None:
    # At f0=0.5, X=5/8 and (2, 1/2), half of M2 and a quarter of M1
    # remain (relative to initial amounts). Thus F_cum=0.6, not F_inst=0.5.
    draws = [[2, 0.5], [0.5, 2], [2, 0.5]]
    feeds = [0.25, 0.5, 0.75]
    result = rank_feeds(feeds, 0.625, 0.6, 0.01, draws)
    assert result == rank_feeds(feeds, 0.625, 0.6, 0.01, draws[1:] + draws[:1])
    row = result["ranked"][0]
    assert row["f0"] == 0.5
    assert row["valid_draws"] == 3 and row["in_tolerance"] == 2
    assert row["fraction_in_tolerance"] == 2 / 3
    assert row["mean_abs_deviation"] == pytest.approx(0.2 / 3, abs=1e-12)
    assert row["max_abs_deviation"] == pytest.approx(0.2, abs=1e-12)
    assert result["abstentions"] == ["few_bootstrap_draws"]
    assert result["review_feed"] is None


def test_relabel_components_preserves_review_and_alternatives() -> None:
    feeds = [0.15, 0.3, 0.5, 0.72]
    draws = [[2 - i / 1000, 0.5 + i / 2000] for i in range(100)]
    left = rank_feeds(feeds, 0.4, 5 / 12, 0.04, draws)
    right = rank_feeds([1 - f for f in feeds], 0.4, 7 / 12, 0.04, [[b, a] for a, b in draws])
    assert left["status"] == right["status"] == "review"
    assert left["review_feed"] == 0.3 and right["review_feed"] == 0.7
    for a, b in zip(left["ranked"], right["ranked"], strict=True):
        assert 1 - a["f0"] == b["f0"]
        assert a["fraction_in_tolerance"] == b["fraction_in_tolerance"]
        assert a["mean_abs_deviation"] == pytest.approx(b["mean_abs_deviation"], abs=1e-12)


@pytest.mark.parametrize("feeds,target", [([0.2, 0.4], 0.3), ([0.8, 0.6], 0.7)])
def test_window_edge_preserves_literal_scores_but_not_a_recommendation(feeds, target) -> None:
    # Ideal draws predict the feed; alternating draws predict 0.5. Exchanging
    # labels changes which ideal prediction passes the literal float comparison.
    draws = [[1, 1]] * 60 + [[0, 0]] * 40
    result = rank_feeds(feeds, 0.2, target, 0.1, draws)
    rows = result["ranked"]
    assert [r["f0"] for r in rows] == sorted(feeds)
    assert [r["in_tolerance"] for r in rows] == [60, 0]
    assert [r["fraction_in_tolerance"] for r in rows] == [0.6, 0]
    assert [r["fraction_bounds"] for r in rows] == [[0.6, 0.6], [0, 0]]
    assert all(r["failures"] == {} for r in rows)
    assert result["status"] == "abstain" and result["review_feed"] is None
    assert "ambiguous_support" in result["abstentions"]
    assert "ambiguous_winner" in result["abstentions"]


def test_window_edge_can_change_support_without_a_competitor() -> None:
    draws = [[1, 1]] * 60 + [[0, 0]] * 40
    result = rank_feeds([0.2 + 5e-13], 0.2, 0.3, 0.1, draws)
    assert result["abstentions"] == ["ambiguous_support"]
    assert result["review_feed"] is None


def test_third_complete_feed_can_overtake_a_clear_runner_up() -> None:
    # Only the third feed hits on (2, 1/2). Its 60 ideal misses near the
    # window edge could bring it to 70 hits, ahead of both 60-hit feeds.
    draws = [[1, 1]] * 60 + [[0, 0]] * 30 + [[2, 0.5]] * 10
    result = rank_feeds([0.3, 0.31, 0.2 - 5e-13], 0.2, 0.3, 0.1, draws)
    assert [r["in_tolerance"] for r in result["ranked"]] == [60, 60, 10]
    assert result["abstentions"] == ["ambiguous_winner"]
    assert result["review_feed"] is None
    clear = rank_feeds([0.3, 0.31, 0.2 - 2e-12], 0.2, 0.3, 0.1, draws)
    assert clear["status"] == "review" and clear["review_feed"] == 0.3


@pytest.mark.parametrize("feeds,target", [([0.3, 0.65], 0.3), ([0.7, 0.35], 0.7)])
def test_uncertain_hits_do_not_block_a_guaranteed_lead(feeds, target) -> None:
    # Alternating draws lie on the edge, but the ideal draws alone suffice.
    result = rank_feeds(feeds, 0.2, target, 0.2, [[1, 1]] * 60 + [[0, 0]] * 40)
    assert result["status"] == "review" and result["review_feed"] == target


def test_dense_grid_agrees_with_continuous_inverse_without_inventing_feeds() -> None:
    feeds = [i / 1000 for i in range(1, 1000)]
    exact = target_feed(0.43, 0.55, 1.8, 0.4)["f0"]
    result = rank_feeds(feeds, 0.55, 0.43, 0.01, [[1.8, 0.4]])
    assert sorted(r["f0"] for r in result["ranked"]) == feeds
    assert abs(result["ranked"][0]["f0"] - exact) <= 0.001
    outside = rank_feeds([0.7, 0.8], 0.55, 0.43, 0.01, [[1.8, 0.4]])
    assert outside["review_feed"] is None
    assert "no_complete_match" in outside["abstentions"]


@pytest.mark.parametrize("r,x", [(0, 0.3), (2, math.nextafter(0.2775, 0))])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("offset", [-1e-7, 0, 1e-7])
def test_exhaustion_exchange_preserves_literal_rank_but_guards_review(r, x, swap, offset):
    # For limiting inventory p=0.15, alternation ends at 2p, and (2, 0)
    # leaves (1-p)**2. At the test float only the exchanged feed survives.
    first, second = (0.85, 0.75) if swap else (0.15, 0.25)
    draws = [[1, 1]] * 60 + [[0, r] if swap else [r, 0]] * 40
    result = rank_feeds([first, second], x + offset, first, 0.12, draws)
    failed = offset > 0 or (offset == 0 and not swap)
    rows = result["ranked"]
    assert [a["f0"] for a in rows] == ([second, first] if failed else [first, second])
    a, b = rows[::-1] if failed else rows
    assert a["failed_draws"] == (40 if failed else 0)
    assert a["failures"] == ({"exhausted": 40} if failed else {})
    assert a["fraction_in_tolerance"] == (None if failed else 0.6)
    assert a["fraction_bounds"] == [0.6, 1.0 if failed else 0.6]
    # For (2, 0), the fraction of M2 remaining is sqrt(1-X).
    limit_draw = 0.5 if r == 0 else 1 - 0.85 / (1 + math.sqrt(1 - (x + offset)))
    expected = 0.0 if failed else 0.4 * (limit_draw - 0.15)
    assert a["mean_abs_deviation"] == pytest.approx(expected, abs=1e-12)
    assert a["in_tolerance"] == b["in_tolerance"] == 60
    assert b["failed_draws"] == 0 and b["fraction_in_tolerance"] == 0.6
    if offset == 0:
        assert result["status"] == "abstain" and result["review_feed"] is None
        assert "ambiguous_exhaustion" in result["abstentions"]
    else:
        assert result["status"] == "review"
        assert result["review_feed"] == (first if offset < 0 else second)


@pytest.mark.parametrize("r,x", [(0, 0.3), (2, math.nextafter(0.2775, 0))])
@pytest.mark.parametrize("swap", [False, True])
def test_exhaustion_cannot_promote_a_clear_loser(r, x, swap):
    # Even if complete, the first feed would tie on hits and lose on mean error.
    feeds = [0.85, 0.75] if swap else [0.15, 0.25]
    draws = [[1, 1]] * 60 + [[0, r] if swap else [r, 0]] * 40
    result = rank_feeds(feeds, x, feeds[1], 0.12, draws)
    assert result["review_feed"] == feeds[1]


def test_near_exhaustion_does_not_erase_other_failures():
    draws = [[1, 1]] * 60 + [[0, 0]] * 20 + [[2, 0]] * 20
    result = rank_feeds([0.15, 0.25], 0.3, 0.15, 0.12, draws)
    assert result["ranked"][1]["failures"] == {"exhausted": 40}
    assert result["review_feed"] == 0.25


def test_partial_exhaustion_never_promotes_survivors() -> None:
    # Strict alternation exhausts the smaller inventory at X=2*min(f0,1-f0).
    draws = [[0, 0], [1, 1]] * 50
    result = rank_feeds([0.125, 0.5], 0.5, 0.125, 0.01, draws)
    complete, partial = result["ranked"]
    assert complete["f0"] == 0.5 and complete["failed_draws"] == 0
    assert partial["valid_draws"] == partial["failed_draws"] == 50
    assert partial["failures"] == {"exhausted": 50}
    assert partial["in_tolerance"] == 50
    assert partial["fraction_in_tolerance"] is None
    assert partial["fraction_bounds"] == [0.5, 1.0]
    assert result["review_feed"] is None
    assert result["status"] == "abstain"
    assert "no_complete_match" in result["abstentions"]


@pytest.mark.parametrize("draws", [[], [[0, 0]]])
def test_absent_or_unusable_draws_are_not_zero_error(draws: list) -> None:
    result = rank_feeds([0.125], 0.5, 0.5, 0.02, draws)
    (row,) = result["ranked"]
    assert row["valid_draws"] == 0
    assert row["failed_draws"] == len(draws)
    assert row["mean_abs_deviation"] is row["max_abs_deviation"] is None
    assert row["fraction_in_tolerance"] is None
    assert row["fraction_bounds"] == ([0.0, 1.0] if draws else None)
    assert result["review_feed"] is None and result["abstentions"]
    json.dumps(result, allow_nan=False)


def test_ties_and_negligible_spread_do_not_select_a_feed() -> None:
    draws = [[1, 1], [0, 0]] * 50
    tied = rank_feeds([0.625, 0.375], 0.4, 0.5, 0.15, draws)
    assert "tied_feeds" in tied["abstentions"] and tied["review_feed"] is None
    flat = rank_feeds([0.5], 0.4, 0.5, 0.15, draws)
    assert "negligible_spread" in flat["abstentions"] and flat["review_feed"] is None


def test_hits_precede_mean_error_but_weak_support_prevents_selection() -> None:
    result = rank_feeds([0.615, 0.5], 0.625, 0.6, 0.01, [[1, 1]] * 90 + [[2, 0.5]] * 10)
    first, second = result["ranked"]
    assert first["in_tolerance"] == 10 and second["in_tolerance"] == 0
    assert first["mean_abs_deviation"] > second["mean_abs_deviation"]
    assert result["abstentions"] == ["weak_support"] and result["review_feed"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("feeds", []),
        ("feeds", [0]),
        ("feeds", [1.1]),
        ("feeds", [False]),
        ("feeds", [math.nan]),
        ("feeds", "0.4"),
        ("feeds", [0.4] * 1001),
        ("target", True),
        ("target", 1),
        ("target", 0),
        ("conversion", 0),
        ("conversion", 1),
        ("conversion", math.inf),
        ("tolerance", 0),
        ("tolerance", -0.1),
        ("tolerance", 1),
        ("tolerance", "0.1"),
        ("draws", None),
        ("draws", [[1]]),
        ("draws", [[1, 2, 3]]),
        ("draws", [[True, 1]]),
        ("draws", [[1, -1]]),
        ("draws", [[1, math.nan]]),
        ("draws", [[10**500, 1]]),
        ("draws", [[1, 1]] * 5001),
    ],
)
def test_invalid_input_has_stable_fields(field: str, value: object) -> None:
    args = {"feeds": [0.4], "conversion": 0.5, "target": 0.4, "tolerance": 0.1, "draws": [[1, 1]]}
    with pytest.raises(Problem) as exc:
        rank_feeds(**(args | {field: value}))
    assert exc.value.detail["code"] == "invalid_input"
    assert exc.value.detail["fields"] == [field]


def test_bound_raw_cross_product_before_deduplication() -> None:
    with pytest.raises(Problem) as exc:
        rank_feeds([0.5] * 101, 0.5, 0.5, 0.1, [[1, 1]] * 1000)
    assert exc.value.detail["fields"] == ["feeds", "draws"]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1e-15, 1.01])
def test_invalid_prediction_is_a_failed_draw(monkeypatch: pytest.MonkeyPatch, bad: float) -> None:
    monkeypatch.setattr(kinetics, "cumulative_many", lambda *args: [bad])
    result = rank_feeds([0.25], 0.5, 0.5, 0.1, [[1, 1]])
    assert result["ranked"][0]["failures"] == {"numerical_failure": 1}
    assert result["review_feed"] is None
    json.dumps(result, allow_nan=False)


def test_unrelated_solver_problems_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    def cancelled(*args: object) -> None:
        raise Problem("cancelled", "Cancelled")

    monkeypatch.setattr(kinetics, "cumulative_many", cancelled)
    with pytest.raises(Problem) as exc:
        rank_feeds([0.5], 0.5, 0.5, 0.1, [[1, 1]])
    assert exc.value.detail["code"] == "cancelled"
