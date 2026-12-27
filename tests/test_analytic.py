import json
import math
from decimal import Decimal, localcontext

import pytest

from benchmarks import analytic
from polymermcp import inference, kinetics
from polymermcp.domain import Problem


@pytest.mark.parametrize(
    "a,b,f,expected",
    [(3, 2, 0.25, (1, 1, 7)), (2, 3, 0.75, (6, 4, 18))],
)
def test_exact_residual_control(a, b, f, expected):
    # At t=1/2 the remaining inventories are 1/32 and 6/32 (or exchanged).
    with localcontext() as ctx:
        ctx.prec = 50
        point = analytic.reference(f, 25 / 32, a, b)
        for key, num, den in zip(("f1", "F1", "F1_cumulative"), expected, (7, 5, 25), strict=True):
            assert abs(point[key] - Decimal(num) / den) < Decimal("1e-48")


def test_trace_quadratic_control():
    # For r1=2, solve for 1-t by rationalizing the small root, without bisection.
    with localcontext() as ctx:
        ctx.prec = 65
        for feed, conversion in [(1e-200, 1e-200), (0.25, math.ulp(0.0)), (0.5, 1 - 2**-53)]:
            p, x = Decimal(feed), Decimal(conversion)
            loss = 2 * x / (1 + p + ((1 + p) ** 2 - 4 * p * x).sqrt())
            mean = p * (2 - loss) * loss / x
            point = analytic.reference(feed, conversion, 2, 1)
            assert abs(point["F1_cumulative"] / mean - 1) < Decimal("1e-48")
        assert ctx.prec == 65


def test_public_sweep():
    report = analytic.run()
    json.dumps(report, allow_nan=False)
    assert not report["failures"]
    assert report["drift_points"] == 11 * 11 * 10 + 8
    assert {"f1", "F1", "F1_cumulative", "r1", "r2", "predicted"} <= report["max_abs_error"].keys()
    pairs = {(fit["r1"], fit["r2"]) for fit in report["fits"]}
    assert {(1, 1), (2, 0.5), (0.5, 2), (4, 0.25), (0.25, 4)} <= pairs
    assert all(fit["status"] == "ok" for fit in report["fits"])
    assert {case["stage"] for case in report["unsupported"]} == {"exchange", "fit"}
    weak = [case for case in report["unsupported"] if case["stage"] == "fit"]
    assert len(weak) == 2
    for case in weak:
        assert case["status"] == "inconclusive"
        assert "weak_identification" in case["warnings"]


def test_failures_are_not_skips(monkeypatch, capsys):
    drift, fit = kinetics.drift, inference.fit
    monkeypatch.setattr(analytic, "POWERS", [(2, 1)])

    def bad_drift(f, r, s, xs):
        if f == 0:
            raise Problem("numerical_failure", "broken control")
        points = drift(f, r, s, xs)
        if f == 2**-53:
            points[0]["F1_cumulative"] = 0.0  # invisible to a conventional absolute tolerance
        return points

    def bad_fit(rows, **kwargs):
        result = fit(rows, **kwargs)
        if len(rows) == 3:
            result.update(status="ok", warnings=[])
        result["r1"] += 0.01
        result["points"][0]["predicted"] = math.nan
        return result

    monkeypatch.setattr(kinetics, "drift", bad_drift)
    monkeypatch.setattr(inference, "fit", bad_fit)
    with pytest.raises(SystemExit) as error:
        analytic.main()
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    json.dumps(report, allow_nan=False)
    failures = report["failures"]
    assert any(case.get("code") == "numerical_failure" for case in failures)
    assert any(case.get("code") == "missed_weak_design" for case in failures)
    assert {"F1_cumulative", "r1", "predicted"} <= {case.get("field") for case in failures}
    assert report["max_abs_error"]["r1"] == pytest.approx(0.01)
