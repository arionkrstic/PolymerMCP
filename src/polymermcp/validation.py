"""Group and initial-feed holdout for cumulative binary composition."""

from itertools import pairwise
from statistics import fmean

import numpy as np

from . import inference, kinetics
from .domain import Observation, Problem
from .uncertainty import fit_warnings


def _split(rows, groups, options) -> tuple[list[dict], list[Observation]]:
    if not isinstance(groups, list) or not groups or not all(isinstance(g, str) for g in groups):
        raise Problem("invalid_input", "Expected a nonempty list of test group IDs", ["groups"])
    selected = set(groups)
    if len(selected) != len(groups):
        raise Problem("invalid_input", "Duplicate test group", ["groups"])

    # Validate before splitting: a run must have one group and feed across BOTH partitions.
    defaults = {"weighting": "uniform", "bootstrap": 20, "seed": 1, "cancelled": None}
    unknown = options.keys() - defaults.keys()
    if unknown:
        raise Problem("invalid_input", "Unknown fit option", sorted(unknown))
    if "weighting" in options and not isinstance(options["weighting"], str):
        raise Problem("invalid_input", "Expected a weighting scheme name", ["weighting"])
    settings = defaults | options
    observations = inference._validate(rows, **settings)
    # Match the fit service's work budget, including predictions on held rows.
    draws = settings["bootstrap"]
    if draws > 5000 or draws * len(observations) > 500_000:
        raise Problem(
            "invalid_input",
            "At most 5000 bootstrap draws; (training rows + test rows) * draws must be <= 500000",
            ["bootstrap"],
        )
    if not selected < {row.group for row in observations}:
        raise Problem("invalid_input", "Select known groups and leave training groups", ["groups"])
    if len({(r.run_id, r.X) for r in observations}) != len(observations):
        raise Problem("invalid_input", "Ambiguous duplicate aliquot", ["run_id", "X"])

    # Adjacent distinct partitions suffice, including feeds equal up to roundoff.
    feeds = sorted({(r.f0, r.group in selected) for r in observations})
    for (left, a), (right, b) in pairwise(feeds):
        if a != b and right - left <= 1e-12:
            raise Problem("invalid_input", "Training and test feeds overlap", ["f0"])
    train = [r.model_dump() for r in observations if r.group not in selected]
    test = [r for r in observations if r.group in selected]
    return train, test


def _intervals(f, x, draws, cancelled, limitations):
    samples = []
    for pair in draws:
        if cancelled is not None and cancelled():
            raise Problem("cancelled", "Validation cancelled")
        try:
            samples.append(kinetics.cumulative_many(f, x, *pair))
        except Problem as exc:
            if exc.detail["code"] not in {"singular", "exhausted", "numerical_failure"}:
                raise
    # Conditioning on successful extrapolation could silently narrow the intervals.
    if len(samples) != len(draws):
        limitations.append("Coverage unavailable: some draws cannot predict the full test set.")
    elif len(samples) < 2:
        limitations.append("Coverage unavailable: fewer than two accepted bootstrap draws.")
    else:
        bounds = np.percentile(samples, [2.5, 97.5], axis=0).T
        # Do not let floating point noise decide whether an exact synthetic point is covered.
        if not np.any(bounds[:, 1] - bounds[:, 0] <= 1e-12):
            return bounds.tolist(), len(samples)
        limitations.append(
            "Coverage unavailable: negligible bootstrap spread for at least one test point."
        )
    return [None] * len(f), len(samples)


def validate_holdout(rows: list[dict], *, groups: list[str], **fit_options) -> dict:
    """Fit all but the named independent groups and score their cumulative F.

    Use inference.fit rows and options, one ordered pair and matched conditions.
    Require bootstrap <= 5000 and len(rows) * bootstrap <= 500000 (zero disables it).
    Supply unique (run_id, X) aliquots and a nonempty list of distinct test groups.
    Initial feeds within 1e-12 mole fraction cannot straddle the split. Errors
    and bias are prediction minus observation. Metrics weight each test row equally.

    Synthetic example (stationary feed):

    >>> rows = [dict(run_id=g, group=g, f0=f, X=0.2, F=f)
    ...         for g, f in zip("abcd", (0.1, 0.4, 0.8, 0.6))]
    >>> validate_holdout(rows, groups=["d"], bootstrap=0)["counts"]["test_rows"]
    1
    """
    train, test = _split(rows, groups, fit_options)
    fitted = inference.fit(train, **fit_options)
    if fitted["status"] != "ok":
        raise Problem("inconclusive", f"Training fit is {fitted['status']}: {fitted['warnings']}")

    f, x = [r.f0 for r in test], [r.X for r in test]
    predicted = kinetics.cumulative_many(f, x, fitted["r1"], fitted["r2"])
    limitations = [
        "One selected split, not experimental validation. Independence relies on supplied groups.",
        "Assumes one ordered pair, matched conditions and known f0 and X. The baseline is F = f0.",
        "Errors are prediction minus observation; each aliquot counts equally, even within a run.",
        (
            "Coverage compares observed F with pointwise 95% group-bootstrap percentile intervals "
            "for mean composition only, not prediction intervals for individual measurements."
        ),
        (
            "No measurement noise or model error is added. Few groups, few draws or omitted "
            "replicates can distort coverage."
        ),
    ]
    if any(feed in (0, 1) for feed in f):
        limitations.append(
            "Pure feed controls count in the scores but their composition cannot test the ratios."
        )
    intervals, n_predicted = _intervals(
        f, x, fitted["draws"], fit_options.get("cancelled"), limitations
    )
    points: list[dict] = []
    for row, y, bounds in zip(test, predicted.tolist(), intervals, strict=True):
        points.append(
            dict(
                row.model_dump(),
                predicted=y,
                baseline=row.f0,
                error=y - row.F,
                baseline_error=row.f0 - row.F,
                mean_interval_95=bounds,
                covered=None if bounds is None else bounds[0] <= row.F <= bounds[1],
            )
        )
    coverage = None if intervals[0] is None else fmean(p["covered"] for p in points)
    diag = fitted["diagnostics"]
    return {
        "units": "mole fraction",
        "fit": {
            "status": fitted["status"],
            "r1": fitted["r1"],
            "r2": fitted["r2"],
            "warnings": fit_warnings(fitted),
            "weighting": diag["weighting"],
            "seed": diag["seed"],
        },
        "counts": {
            "train_rows": len(train),
            "test_rows": len(test),
            "train_groups": diag["n_groups"],
            "test_groups": len(groups),
            "bootstrap_requested": diag["bootstrap_requested"],
            "bootstrap_accepted": diag["bootstrap_accepted"],
            "bootstrap_predicted": n_predicted,
        },
        "points": points,
        "metrics": {
            "mae": fmean(abs(p["error"]) for p in points),
            "bias": fmean(p["error"] for p in points),
            "baseline_mae": fmean(abs(p["baseline_error"]) for p in points),
            "baseline_bias": fmean(p["baseline_error"] for p in points),
            "mean_coverage_95": coverage,
        },
        "limitations": limitations,
    }
