"""Synthetic reciprocal-ratio validation. Run with src on PYTHONPATH, one BLAS thread.

For r1=a/b, r2=b/a, the incorporation ratio simplifies to a*M1/(b*M2).
Integrating dM1/M1 = (a/b) dM2/M2 gives remaining moles p*t**a, (1-p)*t**b.
Their sum increases strictly from 0 to 1; invert it without a kinetic solver.
Both orientations use integer powers, even for fractional reactivity ratios.
Only the public calls round the rational ratios to binary64.
"""

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

from polymermcp import inference, kinetics
from polymermcp.domain import Problem

POWERS = [(1, 1), (3, 2), (2, 1), (4, 1), (8, 1), (16, 1)]
TRACE = 2.0**-53
FEEDS = (0.0, TRACE, 2**-20, 1 / 16, 0.25, 0.5, 0.75, 15 / 16, 1 - 2**-20, 1 - TRACE, 1.0)
CONVERSIONS = (math.ulp(0.0), 1e-200, TRACE, 1e-12, 0.01, 0.25, 0.5, 0.9, 1 - 2**-20, 1 - TRACE)
# Relative checks protect trace compositions. Fitting also incurs optimizer error;
# test absolute ratio recovery and composition predictions on a well-spread design.
DRIFT_RTOL = 2e-11
RATIO_ATOL = 1e-7
PREDICTION_ATOL = 2e-9


def reference(f0: float, X: float, a: int, b: int) -> dict[str, Decimal]:
    """Solve for the exact binary inputs, retaining guard digits for tiny losses."""
    if not (0 <= f0 <= 1 and 0 < X < 1 and a >= 1 and b >= 1):
        raise ValueError("Expected a valid batch and positive integer powers")
    p, x = Decimal.from_float(f0), Decimal.from_float(X)
    with localcontext() as ctx:
        ctx.prec = 80 + max(-x.adjusted(), -p.adjusted()) + len(str(max(a, b)))
        q, target = 1 - p, 1 - x
        # t**k <= t, so [1-X,1] brackets the root with width X. Extra
        # halvings offset amplification by the larger exponent near t=1.
        lo, hi = target, Decimal(1)
        for _ in range(220 + max(a, b).bit_length()):
            t = (lo + hi) / 2
            u, v = t**a, t**b
            m, n = p * u, q * v
            if m + n == target:
                break
            if m + n < target:
                lo = t
            else:
                hi = t
        return {"f1": m / target, "F1": a * m / (a * m + b * n), "F1_cumulative": p * (1 - u) / x}


def _compare(report, case, field, expected, actual, *, rtol=0.0, atol=0.0):
    if actual is None or not math.isfinite(actual):
        report["failures"].append(dict(case, field=field, expected=expected, actual=str(actual)))
        return
    error = abs(actual - expected)
    maxima = report["max_abs_error"]
    maxima[field] = max(maxima.get(field, 0.0), error)
    if case["stage"] == "drift" and expected:
        relative = report["max_rel_error"]
        relative[field] = max(relative.get(field, 0.0), error / expected)
    if error > atol + rtol * abs(expected):
        report["failures"].append(
            dict(case, field=field, expected=expected, actual=actual, abs_error=error)
        )


def _curve(report, f, a, b, xs):
    # Round once, at the public float64 boundary. Do not generate fit data with drift.
    expected = [{k: float(v) for k, v in reference(f, x, a, b).items()} for x in xs]
    case = {"stage": "drift", "f0": f, "r1": a / b, "r2": b / a}
    try:
        points = kinetics.drift(f, a / b, b / a, list(xs))
    except Problem as exc:
        report["failures"].append(dict(case, X=xs, **exc.detail))
    else:
        if [point["X"] for point in points] != list(xs):
            report["failures"].append(dict(case, X=xs, code="conversion_order_or_count"))
        else:
            for x, ref, point in zip(xs, expected, points, strict=True):
                report["drift_points"] += 1
                for key, value in ref.items():
                    _compare(report, dict(case, X=x), key, value, point[key], rtol=DRIFT_RTOL)
    return [point["F1_cumulative"] for point in expected]


def _observations(report, a, b, feeds, xs):
    rows = []
    for i, f in enumerate(feeds):
        means = _curve(report, f, a, b, xs)
        if 0 < f < 1:
            for x, mean in zip(xs, means, strict=True):
                rows.append({"run_id": f"r{i}", "group": f"g{i}", "f0": f, "X": x, "F": mean})
    return rows


def _fit(report, a, b, rows, *, weak=False):
    case = {"stage": "fit", "r1": a / b, "r2": b / a}
    try:
        result = inference.fit(rows, bootstrap=0)
    except Problem as exc:
        report["failures"].append(dict(case, **exc.detail))
        return
    status = result["status"]
    if weak:
        # One mixed feed cannot establish independent replication. Check the
        # warning, not the exploratory estimates, against the public contract.
        control = dict(
            case,
            f0=rows[0]["f0"],
            status=status,
            warnings=result["warnings"],
            reason="single trace feed, no replication",
        )
        if status != "inconclusive" or "weak_identification" not in result["warnings"]:
            report["failures"].append(dict(control, code="missed_weak_design"))
        else:
            report["unsupported"].append(control)
        return
    report["fits"].append(dict(case, status=status, observations=len(rows)))
    if status != "ok":
        report["failures"].append(dict(case, status=status, warnings=result["warnings"]))
    for key in ("r1", "r2"):
        _compare(report, case, key, case[key], result[key], atol=RATIO_ATOL)
    if len(rows) != len(result["points"]):
        report["failures"].append(dict(case, code="prediction_count"))
        return
    for row, point in zip(rows, result["points"], strict=True):
        where = dict(case, f0=row["f0"], X=row["X"])
        _compare(report, where, "predicted", row["F"], point["predicted"], atol=PREDICTION_ATOL)


def run() -> dict:
    """Validate drift and two-ratio recovery without imposing reciprocity on the fit."""
    report = {
        "feeds": FEEDS,
        "conversions": CONVERSIONS,
        "tolerances": {
            "drift_rtol": DRIFT_RTOL,
            "ratio_atol": RATIO_ATOL,
            "predicted_atol": PREDICTION_ATOL,
        },
        "drift_points": 0,
        "fits": [],
        "max_abs_error": {},
        "max_rel_error": {},
        "failures": [],
        "unsupported": [],
    }
    for a, b in POWERS + [(b, a) for a, b in POWERS if a != b]:
        rows = _observations(report, a, b, FEEDS, CONVERSIONS)
        _fit(report, a, b, rows)

    # Additional probes with known limitations of the inputs or design.
    _curve(report, 1e-200, 2, 1, (1e-200, 0.5))
    report["unsupported"].append(
        {
            "stage": "exchange",
            "f0": 1e-200,
            "r1": 2,
            "r2": 0.5,
            "reason": "1-f0 rounds to pure feed",
        }
    )
    for f, a, b in [(TRACE, 2**53, 1), (1 - TRACE, 1, 2**53)]:
        rows = _observations(report, a, b, [f], (TRACE / 2, TRACE, 2 * TRACE))
        _fit(report, a, b, rows, weak=True)
    return report


def main():
    src = Path(__file__).resolve().parents[1] / "src"
    for module in (kinetics, inference):
        if not Path(module.__file__).resolve().is_relative_to(src):
            raise RuntimeError("Set PYTHONPATH to this checkout's src directory")
    report = run()
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
