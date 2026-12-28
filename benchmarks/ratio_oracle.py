"""Synthetic numerical comparison, not experimental validation or an IUPAC implementation.

Run `python benchmarks/ratio_oracle.py` with this checkout's src on PYTHONPATH
and one BLAS thread. See docs/kinetics.md (Mayo–Lewis) and docs/inference.md
(objectives and acceptance limits). Only the comparison side calls PolymerMCP.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from polymermcp import inference, kinetics

CONDITIONS = {"cross": (0.32, 0.68), "self": (1.7, 2.4), "edge": (0.00025, 2.4)}
FEED = np.repeat([0.18, 0.34, 0.50, 0.66, 0.82], 3)
X = np.tile([0.025, 0.12, 0.25], 5)
X[8] = 0.52
SIGMA = np.tile([0.002, 0.008, 0.004], 5)
# Heterogeneous, deterministic offsets in units of dF. No random draws or clipping.
OFFSETS = np.array([1, -1, 0, 0, 1, -1, 1, -1, 1, -1, 1, 0, 0, -1, 1])
NOISE = {"cross": 1.0, "self": 0.0, "edge": 0.003}
# Probe trace charges and late conversion separately from the regression design.
FORWARD_FEED = np.r_[FEED, 0.0001, 0.9999, 0.08, 0.41]
FORWARD_X = np.r_[X, 0.00005, 0.00005, 0.94, 0.000001]
ATOL = 1e-4
SSE_FLOOR = 1e-8
SSE_RTOL = 0.001


def component_moles(feed, conversion, r1, r2):
    """Integrate both consumed inventories in units of each batch's final X.

    With X_i(t) = t * X_i, the derivatives are the two normalized propagation
    fluxes. This avoids subtracting nearly equal inventories to recover tiny X.
    """
    if (
        feed.ndim != 1
        or feed.shape != conversion.shape
        or not feed.size
        or not np.all((feed > 0) & (feed < 1))
        or not np.all((conversion > 0) & (conversion < 1))
    ):
        raise ValueError("expected paired mixed feeds and interior conversions")
    initial = np.stack((feed, 1 - feed))

    def rates(t, state):
        a, b = initial - conversion * state.reshape(initial.shape)
        cross = a * b
        first = r1 * a**2 + cross
        second = r2 * b**2 + cross
        return (np.stack((first, second)) / (first + second)).ravel()

    solution = solve_ivp(
        rates, (0, 1), np.zeros(initial.size), method="DOP853", rtol=2e-12, atol=2e-14
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    fractions = solution.y[:, -1].reshape(initial.shape)
    remaining = initial - conversion * fractions
    if (
        not np.isfinite(remaining).all()
        or remaining.min() < -1e-11
        or fractions.min() < -1e-11
        or not np.allclose(fractions.sum(axis=0), 1, atol=1e-11, rtol=0)
    ):
        raise ArithmeticError("component inventory or conversion imbalance")
    return fractions[0]


def sse(observed, predicted, scale):
    return float(np.sum(np.square((observed - predicted) / scale)))


def reference_fit(observed, scale):
    """Derivative-free search; this design stays propagating for ratios in (0, 5)."""

    def objective(pair):
        # Reject rather than clip: clipping can collapse the simplex onto an axis.
        if not np.all((pair > 0) & (pair < 5)):
            return np.inf
        return sse(observed, component_moles(FEED, X, *pair), scale)

    result = minimize(
        objective,
        [0.6, 0.8],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 500},
    )
    pair = result.x
    if not result.success or not np.all((pair > 1e-8) & (pair < 5 - 1e-8)):
        raise RuntimeError(f"reference search failed or hit box: {result.message}, {pair}")
    predicted = component_moles(FEED, X, *pair)
    return pair, predicted, sse(observed, predicted, scale)


def compare(report, case, field, actual, expected):
    values, target = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if values.shape != target.shape:
        report["failures"].append(dict(case, field=field, error="wrong output shape"))
        return
    tolerance = ATOL
    if field in ("objective", "same_pair_sse"):
        tolerance = max(SSE_FLOOR, SSE_RTOL * abs(float(target)))
    errors = np.abs(values - target)
    maxima = report["max_abs_error"]
    largest = float(np.max(errors, where=np.isfinite(errors), initial=0))
    maxima[field] = max(maxima.get(field, 0.0), largest)
    for i in np.flatnonzero(~np.isfinite(errors) | (errors > tolerance)):
        value = float(values.flat[i])
        report["failures"].append(
            dict(
                case,
                field=field,
                index=int(i),
                expected=float(target.flat[i]),
                actual=value if np.isfinite(value) else str(value),
                tolerance=tolerance,
            )
        )


def check_curves(report, name, pair):
    curves = []
    for order in ("AB", "BA"):
        case = {"condition": name, "order": order}
        feed = FORWARD_FEED if order == "AB" else 1 - FORWARD_FEED
        ratios = pair if order == "AB" else pair[::-1]
        expected = component_moles(feed, FORWARD_X, *ratios)
        try:
            batch = kinetics.cumulative_many(feed, FORWARD_X, *ratios)
            compare(report, case, "cumulative_many", batch, expected)
            curves.append(batch)
            report["points"] += len(batch)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            report["failures"].append(dict(case, field="cumulative_many", error=str(exc)))
        for f in np.unique(feed):
            mask = feed == f
            where = dict(case, f0=float(f))
            try:
                points = kinetics.drift(float(f), ratios[0], ratios[1], FORWARD_X[mask].tolist())
                actual = [point["F1_cumulative"] for point in points]
                compare(report, where, "drift", actual, expected[mask])
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                report["failures"].append(dict(where, field="drift", error=str(exc)))
    if len(curves) == 2 and curves[0].shape == curves[1].shape:
        compare(report, {"condition": name}, "exchange", curves[0] + curves[1], np.ones_like(feed))


def check_fits(report, name, observed, weighting):
    case = {"condition": name, "weighting": weighting}
    scale = SIGMA if weighting == "inverse_variance" else np.ones_like(SIGMA)
    reference, predicted, optimum = reference_fit(observed, scale)
    estimates = []
    for order in ("AB", "BA"):
        where = dict(case, order=order)
        feed, values = (FEED, observed) if order == "AB" else (1 - FEED, 1 - observed)
        target = reference if order == "AB" else reference[::-1]
        rows = [
            {"run_id": f"r{i // 3}", "group": f"g{i // 3}", "f0": f, "X": x, "F": y, "dF": d}
            for i, (f, x, y, d) in enumerate(zip(feed, X, values, SIGMA, strict=True))
        ]
        try:
            result = inference.fit(rows, weighting=weighting, bootstrap=0)
            if result["status"] != "ok":
                report["failures"].append(
                    dict(where, field="status", error=result["status"], warnings=result["warnings"])
                )
            if result["status"] == "nonconverged":
                continue
            pair = np.array([result["r1"], result["r2"]])
            objective = result["diagnostics"]["objective"]
            compare(report, where, "ratios", pair, target)
            compare(report, where, "objective", objective, optimum)
            actual = [point["predicted"] for point in result["points"]]
            expected = predicted if order == "AB" else 1 - predicted
            compare(report, where, "predicted", actual, expected)
            if not np.isfinite(pair).all() or not np.isfinite(objective):
                continue
            estimates.append(pair)
            # Isolate weighting/prediction errors from optimizer differences.
            at_fit = component_moles(feed, X, *pair)
            same_pair_sse = sse(values, at_fit, scale)
            compare(report, where, "same_pair_sse", objective, same_pair_sse)
            report["fits"].append(
                dict(
                    where,
                    status=result["status"],
                    ratios=pair.tolist(),
                    reference=target.tolist(),
                    objective=objective,
                    reference_sse=optimum,
                    same_pair_sse=same_pair_sse,
                )
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            report["failures"].append(dict(where, field="fit", error=str(exc)))
    if len(estimates) == 2:
        compare(report, case, "ratio_exchange", estimates[0], estimates[1][::-1])


def run() -> dict:
    report: dict = {
        "conditions": CONDITIONS,
        "f0": FORWARD_FEED.tolist(),
        "X": FORWARD_X.tolist(),
        "tolerances": {"absolute": ATOL, "sse_floor": SSE_FLOOR, "sse_relative": SSE_RTOL},
        "max_abs_error": {},
        "points": 0,
        "fits": [],
        "failures": [],
    }
    for name, pair in CONDITIONS.items():
        try:
            check_curves(report, name, pair)
            observed = component_moles(FEED, X, *pair) + NOISE[name] * OFFSETS * SIGMA
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            report["failures"].append({"condition": name, "field": "reference", "error": str(exc)})
            continue
        for weighting in ("uniform", "inverse_variance"):
            try:
                check_fits(report, name, observed, weighting)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                report["failures"].append(
                    {
                        "condition": name,
                        "weighting": weighting,
                        "field": "reference_fit",
                        "error": str(exc),
                    }
                )
    return report


def main():
    src = Path(__file__).resolve().parents[1] / "src"
    for module in (kinetics, inference):
        if not module.__file__ or not Path(module.__file__).resolve().is_relative_to(src):
            raise RuntimeError("Set PYTHONPATH to this checkout's src directory")
    report = run()
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
