import json
import math

import numpy as np
import pytest

from benchmarks import ratio_oracle as bench
from polymermcp import inference, kinetics
from polymermcp.domain import Problem


def test_component_moles_and_refit_are_independent(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("production routine used to compute the reference")

    for name in ("instant", "drift", "cumulative_many", "_solve"):
        monkeypatch.setattr(kinetics, name, forbidden)
    monkeypatch.setattr(inference, "fit", forbidden)
    monkeypatch.setattr(inference, "_solve", forbidden)

    # At (1, 0) and equimolar charge, m1/m2 = 1 + log(2*m2).
    b = 0.5 * math.exp(-0.5)
    x = np.array([1 - 1.5 * b])
    mean = bench.component_moles(np.array([0.5]), x, 1, 0)
    assert mean[0] == pytest.approx((0.5 - b / 2) / x[0], abs=1e-10)
    pair = (0.23, 1.6)
    exact = bench.component_moles(bench.FEED, bench.X, *pair)
    swapped = bench.component_moles(1 - bench.FEED, bench.X, *pair[::-1])
    np.testing.assert_allclose(exact + swapped, 1, atol=1e-10, rtol=0)
    ratios, predicted, objective = bench.reference_fit(exact, bench.SIGMA)
    np.testing.assert_allclose(ratios, pair, atol=1e-6, rtol=0)
    np.testing.assert_allclose(predicted, exact, atol=1e-8, rtol=0)
    assert objective < 1e-8


def test_component_moles_preserves_tiny_conversion():
    x = np.array([1e-18, 1e-18, 0.25])
    feed = np.array([0.5, 0.25, 0.75])
    neutral = bench.component_moles(feed, x, 1, 1)
    np.testing.assert_allclose(neutral, feed, atol=1e-12, rtol=0)
    # At equimolar charge the initial fluxes are proportional to 1+r1 and 1+r2.
    cross = bench.component_moles(feed[:1], x[:1], 2, 0.5)
    assert cross[0] == pytest.approx(2 / 3, abs=1e-12)


def test_component_moles_rejects_zero_conversion_and_unpaired_batches():
    for x in ([0.0], [0.1, 0.2]):
        with pytest.raises(ValueError, match="paired"):
            bench.component_moles(np.array([0.3]), np.array(x), 0.2, 0.4)


def test_objective_weights_and_floor():
    errors = np.array([0.01, -0.04])
    assert bench.sse(errors, 0, np.array([0.01, 0.02])) == pytest.approx(5)
    assert bench.sse(errors, 0, 1) == pytest.approx(0.0017)
    report: dict = {"failures": [], "max_abs_error": {}}
    for reference, limit in [(0.0, 1e-8), (5.0, 0.005)]:
        for factor in (0.99, 1.01):
            bench.compare(report, {}, "objective", reference + factor * limit, reference)
    assert [f["tolerance"] for f in report["failures"]] == [1e-8, 0.005]


def test_nonreciprocal_sweep():
    report = bench.run()
    json.dumps(report, allow_nan=False)
    assert not report["failures"], report["failures"]
    assert len(bench.CONDITIONS) >= 3
    assert all(not math.isclose(a * b, 1) for a, b in bench.CONDITIONS.values())
    assert any(a < 1e-3 and b > 1 for a, b in bench.CONDITIONS.values())
    assert report["points"] == 2 * len(bench.CONDITIONS) * len(bench.FORWARD_FEED)
    fits = {(f["condition"], f["order"], f["weighting"]): f for f in report["fits"]}
    for name in bench.CONDITIONS:
        for order in ("AB", "BA"):
            for weighting in ("uniform", "inverse_variance"):
                fit = fits[name, order, weighting]
                assert fit["status"] == "ok"
                np.testing.assert_allclose(fit["ratios"], fit["reference"], atol=1e-4, rtol=0)
                for sse in (fit["reference_sse"], fit["same_pair_sse"]):
                    assert abs(fit["objective"] - sse) <= max(1e-8, 0.001 * abs(sse))
    # The noisy design must actually distinguish the two weighting conventions.
    uniform = fits["cross", "AB", "uniform"]
    weighted = fits["cross", "AB", "inverse_variance"]
    assert weighted["reference_sse"] > 0.01
    assert not np.allclose(uniform["reference"], weighted["reference"], atol=1e-4)
    assert fits["self", "AB", "inverse_variance"]["reference_sse"] < 1e-8
    for field in ("drift", "cumulative_many", "exchange", "predicted", "ratios", "ratio_exchange"):
        assert report["max_abs_error"][field] <= 1e-4


def test_failures_survive_cli_and_later_comparisons(monkeypatch, capsys):
    monkeypatch.setattr(bench, "CONDITIONS", {"cross": (0.32, 0.68)})
    drift, fit = kinetics.drift, inference.fit

    def broken_drift(f, r, s, xs):
        if r < s:
            raise Problem("numerical_failure", "forced failure")
        points = drift(f, r, s, xs)
        points[0]["F1_cumulative"] += 1.1e-4
        return points

    def broken_fit(rows, **kwargs):
        result = fit(rows, **kwargs)
        result["r1"] += 1.1e-4
        result["points"][0]["predicted"] = math.nan
        result["diagnostics"]["objective"] *= 1.0011
        return result

    monkeypatch.setattr(kinetics, "drift", broken_drift)
    monkeypatch.setattr(inference, "fit", broken_fit)
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    failures = report["failures"]
    assert any("forced failure" in str(item) for item in failures)
    assert {"drift", "ratios", "predicted", "objective"} <= {item["field"] for item in failures}
    assert len(report["fits"]) == 4
