import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from polymermcp import inference
from polymermcp.domain import Problem
from polymermcp.kinetics import cumulative_many


@pytest.fixture
def rows():
    with (Path(__file__).parents[1] / "examples" / "synthetic.csv").open(newline="") as data:
        return [
            dict(
                run_id=r["run_id"],
                group=r["group"],
                **{k: float(r[k]) for k in ("f0", "X", "F", "dF")},
            )
            for r in csv.DictReader(data)
        ]


def ratios(result):
    return [result["r1"], result["r2"]]


def test_analytic_and_sensitivity(rows):
    result = inference.fit(rows, bootstrap=0)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "ok" and not result["warnings"]
    assert ratios(result) == pytest.approx([2, 0.5], rel=0.001)
    assert result["draws"] == [] and result["joint_uncertainty"]["covariance"] is None
    diag = result["diagnostics"]
    assert diag["rank"] == 2 and diag["objective"] < 1e-16
    for row, point in zip(rows, result["points"], strict=True):
        assert point["group"] == row["group"]
        assert point["residual"] == row["F"] - point["predicted"]
        assert abs(point["residual"]) < 1e-8
    for key in ("f0", "X"):
        step = 1e-6
        shifted = [dict(row, **{key: row[key] + step}) for row in rows]
        new = inference.fit(shifted, bootstrap=0)
        delta = (np.array(ratios(new)) - ratios(result)) / step
        np.testing.assert_allclose(diag["sensitivity"][key], delta, rtol=0.001)


def test_noisy_group_holdout(rows):
    rng = np.random.default_rng(43)
    train = [dict(r, F=r["F"] + rng.normal(0, 0.003)) for r in rows if r["group"] != "g3"]
    result = inference.fit(train, bootstrap=0)
    assert result["status"] == "ok"
    assert ratios(result) == pytest.approx([2, 0.5], rel=0.07)
    holdout = [r for r in rows if r["group"] == "g3"]
    pred = cumulative_many([0.5] * 3, [r["X"] for r in holdout], *ratios(result))
    np.testing.assert_allclose(pred, [r["F"] for r in holdout], atol=0.01, rtol=0)


@pytest.fixture
def noisy(rows):
    for i, row in enumerate(rows):
        row.update(F=row["F"] + (i % 5 - 2) * 0.003, dF=0.005 * (1 + i % 3))
    return rows


def test_weighted_independent_drift_fit(noisy):
    # Integrate the residual feed fraction in conversion independently of kinetics.
    rows = noisy
    feed = np.array([r["f0"] for r in rows[::3]])
    x = np.array([0.1, 0.4, 0.7])
    observed, sigma = (np.array([r[k] for r in rows]) for k in ("F", "dF"))

    def residual(pair):
        a, b = pair

        def drift(t, f):
            q = 1 - f
            inst = (a * f**2 + f * q) / (a * f**2 + 2 * f * q + b * q**2)
            return (f - inst) / (1 - t)

        ref = solve_ivp(drift, (0, x[-1]), feed, t_eval=x, method="DOP853", rtol=1e-12, atol=1e-14)
        assert ref.success
        predicted = (feed[:, None] - (1 - x) * ref.y) / x
        return (observed - predicted.ravel()) / sigma

    independent = least_squares(residual, [1, 1], bounds=(0, np.inf))
    assert independent.success
    weighted = inference.fit(rows, "inverse_variance", bootstrap=0)
    uniform = inference.fit(rows, bootstrap=0)
    assert ratios(weighted) == pytest.approx(independent.x, rel=0, abs=1e-4)
    objective = weighted["diagnostics"]["objective"]
    print("DOP853 vs fit:", independent.x, ratios(weighted), 2 * independent.cost, objective)
    assert objective == pytest.approx(2 * independent.cost, rel=0.001, abs=1e-8)
    reference = observed - independent.fun * sigma
    np.testing.assert_allclose(
        [p["predicted"] for p in weighted["points"]], reference, rtol=0, atol=1e-4
    )
    assert objective < np.sum(residual(ratios(uniform)) ** 2)
    assert uniform["diagnostics"]["objective"] == pytest.approx(
        sum(p["residual"] ** 2 for p in uniform["points"])
    )


def test_iupac_weighted_forward_check(noisy):
    # Independent mole-balance recurrence for the V15 convention: the feed at k*h
    # uses the amount incorporated through (k-1)*h, except for the first step.
    result = inference.fit(noisy, "inverse_variance", bootstrap=0)
    a, b = ratios(result)

    def curve(feed, steps):
        h = 0.1 / steps
        amount = previous = 0.0
        f = feed
        for k in range(1, 7 * steps + 1):
            odds = f / (1 - f)
            rate = (1 + a * odds) / (2 + a * odds + b / odds)
            previous, amount = amount, amount + h * rate
            if k in (steps, 4 * steps, 7 * steps):
                yield amount / (k * h)
            f = (feed - (amount if k == 1 else previous)) / (1 - k * h)

    for steps in (100, 10000):
        predicted = [v for row in noisy[::3] for v in curve(row["f0"], steps)]
        objective = sum(
            ((r["F"] - v) / r["dF"]) ** 2 for r, v in zip(noisy, predicted, strict=True)
        )
        error = max(
            abs(p["predicted"] - v) for p, v in zip(result["points"], predicted, strict=True)
        )
        print("V15 convention, step/max error/weighted SSE:", 0.1 / steps, error, objective)
    assert error < 1e-4
    assert objective == pytest.approx(result["diagnostics"]["objective"], rel=0.001, abs=1e-8)


def test_polykin_drift_check():
    # Independent factored drift equation at the public binary example's ratios.
    def rhs(t, y):
        q = 1 - y
        drift = y * q * (0.84 * y - 0.30 * q)
        return drift / ((1 - t) * (0.16 * y**2 + 2 * y * q + 0.70 * q**2))

    x = np.array([0.1, 0.5, 0.9])
    for feed in (np.array([0.5]), np.array([0.2, 0.8])):
        predicted = np.array([cumulative_many([f] * 3, x, 0.16, 0.70) for f in feed])
        for tol in (1e-4, 1e-11):
            sol = solve_ivp(rhs, (0, 0.9), feed, method="LSODA", t_eval=x, atol=tol, rtol=tol)
            assert sol.success
            expected = (feed[:, None] - (1 - x) * sol.y) / x
            print("LSODA tolerance/max error:", tol, abs(expected - predicted).max())
        np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-4)


def test_cluster_bootstrap(rows):
    for i, row in enumerate(rows):
        row.update(run_id=f"a{i}", F=row["F"] + (i % 4 - 1) * 0.002)
    result = inference.fit(rows, bootstrap=8, seed=29)
    assert result == inference.fit(rows, bootstrap=8, seed=29)
    draws = result["draws"]
    assert len(draws) == 8
    sampled = np.random.default_rng(29).choice(["g1", "g2", "g3", "g4", "g5"], size=5)
    first = [row for group in sampled for row in rows if row["group"] == group]
    assert draws[0] == pytest.approx(ratios(inference.fit(first, bootstrap=0)), abs=1e-6)
    np.testing.assert_allclose(
        result["joint_uncertainty"]["covariance"], np.cov(draws, rowvar=False)
    )
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("pair", [(0, 0), (0, 0.6), (1.3, 0)])
def test_exact_boundaries(rows, pair):
    data = rows[::3]
    pred = cumulative_many([r["f0"] for r in data], [0.1] * len(data), *pair)
    for row, value in zip(data, pred, strict=True):
        row["F"] = float(value)
    result = inference.fit(data, bootstrap=0)
    assert ratios(result) == pytest.approx(pair, abs=1e-7)
    assert min(ratios(result)) == 0
    assert "boundary" in result["warnings"]


def test_inconclusive_and_mismatch(rows):
    one = inference.fit([rows[0]] * 5, bootstrap=3)
    assert one["status"] == "inconclusive"
    assert "weak_identification" in one["warnings"]
    assert one["draws"] == []
    json.dumps(one, allow_nan=False)
    rows[6]["F"] -= 0.16
    bad = inference.fit(rows, bootstrap=0)
    assert "model_mismatch" in bad["warnings"]
    assert bad["status"] == "inconclusive"


def test_degenerate_resamples_and_single_group(rows):
    data = rows[::6]
    result = inference.fit(data, bootstrap=12, seed=1)
    assert "bootstrap_incomplete" in result["warnings"]
    assert 0 < len(result["draws"]) == result["diagnostics"]["bootstrap_accepted"] < 12
    same_group = inference.fit([dict(r, group="one") for r in rows])
    assert same_group["status"] == "inconclusive" and not same_group["draws"]
    assert same_group["diagnostics"]["rank"] == 2
    assert same_group["joint_uncertainty"]["covariance"] is None


def test_missing_uncertainty(rows):
    del rows[0]["dF"]
    assert inference.fit(rows, bootstrap=0)["status"] == "ok"
    with pytest.raises(Problem) as err:
        inference.fit(rows, "inverse_variance")
    assert "dF" in err.value.detail["fields"]


@pytest.mark.parametrize(
    "kwargs", [{"weighting": "bad"}, {"bootstrap": -1}, {"bootstrap": True}, {"seed": -1}]
)
def test_invalid_options(rows, kwargs):
    with pytest.raises(Problem):
        inference.fit(rows, **kwargs)


def test_bad_rows_and_cancellation(rows):
    for bad in ([], [dict(rows[0], X=1)], [dict(rows[0], F=float("nan"))]):
        with pytest.raises(Problem):
            inference.fit(bad)
    calls = iter([False] * 4 + [True])
    with pytest.raises(Problem) as err:
        inference.fit(rows, cancelled=lambda: next(calls))
    assert err.value.detail["code"] == "cancelled"


def test_no_successful_bootstrap(rows, monkeypatch):
    solve = inference._solve

    def fail_resamples(data, check, warm=None):
        return solve(data, check) if warm is None else None

    monkeypatch.setattr(inference, "_solve", fail_resamples)
    result = inference.fit(rows, bootstrap=4)
    assert result["status"] == "inconclusive"
    assert ratios(result) == pytest.approx([2, 0.5], rel=0.001)
    assert result["warnings"] == ["bootstrap_incomplete"]
    assert result["draws"] == []
    assert result["joint_uncertainty"]["covariance"] is None


@pytest.mark.parametrize("error", [FloatingPointError, RuntimeError])
def test_failed_optimization(rows, monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(inference, "least_squares", fail)
    result = inference.fit(rows)
    assert result["status"] == "nonconverged" and result["warnings"]
    assert ratios(result) == [None, None]
    assert not result["draws"] and not result["points"]
    json.dumps(result, allow_nan=False)
