import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
from threading import Barrier

import numpy as np
import pytest

from polymermcp.design import Campaign, information, presets
from polymermcp.domain import Problem
from polymermcp.kinetics import cumulative_many


def point(f, x=0.2, sigma=0.01):
    return {"f0": f, "X": x, "dF": sigma}


def row(f, name="a", sigma=0.01):
    return dict(point(f, sigma=sigma), run_id=name, group=name, F=f)


ROWS = [row(0.2), row(0.75, "b", 0.02)]
GRID = [point(0.45, 0.4), point(0.45, 0.4, 0.02), point(0)]


def test_information_against_direct_fisher_and_cumulative():
    result = information(ROWS, 2, 0.5, GRID)
    json.dumps(result, allow_nan=False)
    assert [{k: r[k] for k in GRID[0]} for r in result] == GRID
    assert result[-1]["logdet_gain"] == 0
    assert result[-1]["uncertainty"] == 0
    data = ROWS + GRID
    f, x, sd = (np.array([d[k] for d in data]) for k in ("f0", "X", "dF"))

    def predict(r, s):
        return cumulative_many(f, x, r, s)

    h = 1e-4
    j = np.column_stack(
        [
            predict(2 + h, 0.5) - predict(2 - h, 0.5),
            predict(2, 0.5 + h) - predict(2, 0.5 - h),
        ]
    ) / (2 * h)
    weighted = j / sd[:, None]
    base = weighted[:2].T @ weighted[:2]
    for i, r in enumerate(result, 2):
        updated = base + np.outer(weighted[i], weighted[i])
        assert r["prediction"] == pytest.approx(predict(2, 0.5)[i], abs=1e-12)
        assert r["uncertainty"] == pytest.approx(math.sqrt(j[i] @ np.linalg.inv(base) @ j[i]))
        assert r["logdet_gain"] == pytest.approx(
            np.linalg.slogdet(updated)[1] - np.linalg.slogdet(base)[1], abs=1e-7
        )
        assert r["rank_before"] == r["rank_after"] == 2
        assert not r["singular"]
        assert r["robustness"] is None


def test_ideal_pair_against_analytic_sensitivity():
    # Linearize the residual M1 balance at r1=r2=1, where feed is constant.
    def gradient(p):
        f, x = p["f0"], p["X"]
        scale = -(1 - x) * math.log1p(-x) / x
        return scale * f * (1 - f) * np.array([f, f - 1])

    j = np.array([gradient(r) / r["dF"] for r in ROWS])
    point0 = point(0.35, x=0.75)
    (r,) = information(ROWS, 1, 1, [point0])
    variance = gradient(point0) @ np.linalg.solve(j.T @ j, gradient(point0))
    assert r["prediction"] == pytest.approx(0.35)
    assert r["uncertainty"] ** 2 == pytest.approx(variance, rel=1e-7)
    assert r["logdet_gain"] == pytest.approx(math.log1p(variance / point0["dF"] ** 2))


def test_singular_rank_recovery_and_one_sided_at_zero():
    result = information([row(0.2)], 0, 1, [point(0.2), point(0.7)])
    assert [r["rank_after"] for r in result] == [2, 1]
    for r in result:
        assert r["singular"] and r["rank_before"] == 1
        assert r["logdet_gain"] is r["uncertainty"] is None
    cold = information([], 1, 1, [point(0), point(0.3)], [[1, 1]])
    assert [r["rank_after"] for r in cold] == [1, 0]
    assert cold[0]["robustness"]["min_logdet_gain"] is None
    json.dumps([result, cold], allow_nan=False)


def test_draws_recompute_both_sides_and_rank_by_worst_gain():
    grid = [point(f) for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
    draws = [[0.3, 3], [2, 0.5], [1, 1]]
    result = information(ROWS, 2, 0.5, grid, draws)
    by_draw = [{r["f0"]: r for r in information(ROWS, *pair, grid)} for pair in draws]
    worst = []
    for r in result:
        samples = [d[r["f0"]] for d in by_draw]
        gains = [d["logdet_gain"] for d in samples]
        robust = r["robustness"]
        assert robust["draw_count"] == 3
        assert robust["min_logdet_gain"] == pytest.approx(min(gains))
        assert robust["mean_logdet_gain"] == pytest.approx(np.mean(gains))
        assert robust["prediction_sd"] == pytest.approx(np.std([d["prediction"] for d in samples]))
        worst.append(min(gains))
    assert worst == sorted(worst, reverse=True)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "rows, grid, draws",
    [
        ([row(0.4, sigma=None)], GRID, None),
        ([dict(row(0.01), F=1)], GRID, None),
        (ROWS, [point(True)], None),
        (ROWS, [point(0.1, x=1)], None),
        (ROWS, [point(0.1, sigma=0)], None),
        (ROWS, [point(0.1, sigma=math.nan)], None),
        (ROWS, [], None),
        (ROWS, GRID, []),
        (ROWS, GRID, [[1]]),
        (ROWS, GRID, [[False, 1]]),
        (ROWS, GRID, [[1, -1]]),
    ],
)
def test_invalid_information(rows, grid, draws):
    with pytest.raises(Problem):
        information(rows, 1, 1, grid, draws)


def test_unphysical_draw_not_silently_dropped():
    with pytest.raises(Problem) as exc:
        information(ROWS, 1, 1, [point(0.1, x=0.5)], [[1, 1], [0, 0]])
    assert exc.value.detail["code"] == "exhausted"


def candidate(i, x):
    return {"id": str(i), "values": {"x": x}, "cost": 2.5}


def campaign(**changes):
    options = {
        "campaign_id": "synthetic",
        "candidates": [candidate(i, i / 10) for i in range(11)],
        "parameters": {"x": {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"}},
        "objective": "response",
        "direction": "maximize",
        "unit": "score",
        "cost_unit": "credits",
        "seed": 17,
    }
    return Campaign(**(options | changes))


def tell(c, p, value=1.0, **changes):
    args = {"unit": "score", "reviewer": "reviewer_1", "version": c.snapshot()["version"]}
    return c.tell(p["candidate_id"], value, **(args | changes))


def test_round_before_checking_constraints_and_duplicates():
    with pytest.raises(Problem):
        campaign(candidates=[candidate(1, 0.46)], feasible=lambda v: v["x"] < 0.49)
    with pytest.raises(Problem):
        campaign(candidates=[candidate(1, 0.48), candidate(2, 0.5)])
    with pytest.raises(Problem):
        campaign(candidates=[candidate(1, 0.1), candidate(1, 0.2)])
    with pytest.raises(Problem):
        campaign(
            candidates=[candidate(1, 0.49)],
            parameters={"x": {"lower": 0, "upper": 0.49, "decimals": 1, "unit": "fraction"}},
        )
    assert campaign(candidates=[candidate(1, 0.45)]).ask()["values"] == {"x": 0.4}


@pytest.mark.parametrize(
    "changes",
    [
        {"direction": "automatic"},
        {"unit": ""},
        {"cost_unit": " "},
        {"seed": True},
        {"candidates": [dict(candidate(1, 0.1), cost=-1)]},
        {"candidates": [dict(candidate(1, 0.1), cost=math.inf)]},
        {"candidates": [dict(candidate(1, 0.1), values={"x": 0.1, "y": 1})]},
    ],
)
def test_invalid_campaign(changes):
    with pytest.raises(Problem):
        campaign(**changes)


def test_review_reserve_human_tell_snapshot_and_exhaustion():
    c = campaign(candidates=[candidate(1, 0.1)])
    p = c.ask()
    assert p["review_only"] is True and p["version"] == 0
    assert p["values"] == {"x": 0.1} and p["units"] == {"x": "fraction"}
    assert p["cost"] == 2.5 and p["cost_unit"] == "credits"
    assert p["direction"] == "maximize" and p["unit"] == "score"
    assert c.snapshot()["pending"] == []
    with pytest.raises(Problem):
        tell(c, p)
    for bad in [dict(p, campaign_id="other"), dict(p, cost=0), dict(p, values={"x": 0.3})]:
        with pytest.raises(Problem):
            c.reserve(bad)
    assert c.reserve(p) == 1
    p["values"]["x"] = 1
    assert c.snapshot()["pending"][0]["values"]["x"] == 0.1
    for bad in [{"version": 0}, {"unit": "other"}, {"reviewer": ""}, {"value": math.nan}]:
        with pytest.raises(Problem):
            tell(c, p, **bad)
    assert tell(c, p, 7) == 2
    with pytest.raises(Problem):
        tell(c, p, 3)
    s = c.snapshot()
    assert s["pending"] == [] and s["completed"][0]["value"] == 7
    assert s["completed"][0]["reviewer"] == "reviewer_1"
    s["completed"].clear()
    assert len(c.snapshot()["completed"]) == 1
    with pytest.raises(Problem, match="exhausted"):
        c.ask()
    json.dumps(c.snapshot(), allow_nan=False)


def test_seeded_maximin_accounts_for_pending_and_completed_and_stale():
    c = campaign()
    first = c.ask()
    assert first == campaign().ask() == c.ask()
    c.reserve(first)
    second = c.ask()
    x = first["values"]["x"]
    assert abs(second["values"]["x"] - x) == pytest.approx(max(x, 1 - x))
    tell(c, first)
    with pytest.raises(Problem) as exc:
        c.reserve(second)
    assert exc.value.detail["code"] == "stale"
    assert c.ask()["candidate_id"] == second["candidate_id"]
    with pytest.raises(Problem):
        c.reserve(dict(first, version=2))


def test_duplicate_reservation_with_refreshed_version_rejected():
    c = campaign()
    p = c.ask()
    version = c.reserve(p)
    with pytest.raises(Problem) as exc:
        c.reserve(dict(p, version=version))
    assert exc.value.detail["code"] == "duplicate"
    assert c.snapshot()["version"] == version


def test_boolean_not_a_reviewed_number():
    c = campaign(candidates=[candidate(1, 1)])
    with pytest.raises(Problem):
        c.reserve(dict(c.ask(), values={"x": True}))
    assert c.snapshot()["pending"] == []


def test_atomic_concurrent_reservation():
    c = campaign()
    barrier = Barrier(8)

    def attempt(_):
        p = c.ask()
        barrier.wait(timeout=10)
        try:
            return c.reserve(p)
        except Problem as exc:
            return exc.detail["code"]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(attempt, range(8)))
    assert results.count(1) == 1
    assert results.count("stale") == 7
    assert len(c.snapshot()["pending"]) == 1


def test_concurrent_tells_require_new_review_after_first_update():
    c = campaign()
    proposals = []
    for _ in range(2):
        p = c.ask()
        version = c.reserve(p)
        proposals.append(p)
    barrier = Barrier(2)

    def attempt(p):
        barrier.wait(timeout=10)
        try:
            return tell(c, p, version=version)
        except Problem as exc:
            return exc.detail["code"]

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(attempt, proposals))
    assert set(results) == {3, "stale"}
    (pending,) = c.snapshot()["pending"]
    assert tell(c, pending) == 4
    assert len(c.snapshot()["completed"]) == 2


def test_optimizer_direction_and_unavailable_presets():
    def next_id(direction):
        c = campaign(direction=direction)
        for _ in range(4):
            p = c.ask()
            c.reserve(p)
            tell(c, p, p["values"]["x"])
        return float(c.ask("optimizer")["values"]["x"])

    assert next_id("maximize") > next_id("minimize")
    assert presets()["optimizer"]["available"]
    with pytest.raises(Problem):
        campaign().ask("unknown")
    if not presets()["baybe"]["available"]:
        assert presets()["baybe"]["reason"]
        with pytest.raises(Problem) as exc:
            campaign().ask("baybe")
        assert exc.value.detail["code"] == "unavailable"


def test_complete_synthetic_replay():
    run = run_path(str(Path(__file__).parents[1] / "benchmarks" / "design.py"))["run"]
    results = run()
    assert set(results) == {"random", "maximin", "optimizer"}
    for trials in results.values():
        assert [t["ids"][0] for t in trials] == [t["ids"][0] for t in results["random"]]
        assert [t["seed"] for t in trials] == list(range(30))
        for t in trials:
            assert len(set(t["ids"])) == len(t["ids"]) == len(t["regret"]) == 20
            assert t["regret"] == sorted(t["regret"], reverse=True)
            assert min(t["regret"]) >= 0
    json.dumps(results, allow_nan=False)
