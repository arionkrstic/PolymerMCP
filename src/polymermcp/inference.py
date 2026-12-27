"""Nonnegative terminal-ratio regression with independent-group resampling."""

from collections.abc import Callable

import numpy as np
from pydantic import ValidationError
from scipy.optimize import least_squares

from . import kinetics
from .domain import Observation, Problem

# TRF stays strictly inside the propagating region. Dogbox can attain exact zeros;
# an exhausted or singular boundary is not a feasible candidate for those data.
_STARTS = (
    ((1, 1), "trf"),
    ((0.25, 3), "trf"),
    ((3, 0.25), "trf"),
    ((0, 1), "dogbox"),
    ((1, 0), "dogbox"),
    ((0, 0), "dogbox"),
)


def _solve(data, check, warm=None):
    f, x, observed, scale = data
    # Common normalization leaves the minimum unchanged and keeps solver
    # tolerances independent of the units of the reported uncertainties.
    weight = scale.min() / scale

    def residual(pair):
        check()
        return weight * (kinetics.cumulative_many(f, x, *pair) - observed)

    starts = _STARTS if warm is None else ((warm, "dogbox"), *_STARTS)
    best = None
    for start, method in starts:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                candidate = least_squares(
                    residual,
                    start,
                    bounds=(0, np.inf),
                    method=method,
                    max_nfev=150,
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-12,
                )
        except Problem as exc:
            if exc.detail["code"] not in {"exhausted", "singular", "numerical_failure"}:
                raise
            continue
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            continue
        if not candidate.success or not np.isfinite(candidate.cost):
            continue
        if not np.isfinite(candidate.x).all() or not np.isfinite(candidate.jac).all():
            continue
        if best is None or candidate.cost < best.cost:
            best = candidate
        if warm is not None and start is warm:
            break
    return best


def _design(solution):
    # Scale each column to a change of order max(1, r), not a percentage
    # (undefined for a zero ratio). Use a practical, not machine, rank cutoff.
    jac = solution.jac * np.maximum(1, solution.x)
    try:
        s = np.linalg.svd(jac, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0, None, 0.0
    rank = int(np.count_nonzero(s > max(1e-8, s[0] * 1e-7)))
    condition = float(s[0] / s[1]) if rank == 2 else None
    return rank, condition, float(s[-1]) if len(s) == 2 else 0.0


def _bootstrap(data, groups, solution, count, seed, check):
    rng = np.random.default_rng(seed)
    blocks = [np.array(indices) for indices in groups.values()]
    draws = []
    for _ in range(count):
        check()
        selection = rng.integers(len(blocks), size=len(blocks))
        indices = np.concatenate([blocks[i] for i in selection])
        replicate = _solve(data[:, indices], check, solution.x)
        if replicate is not None and _design(replicate)[0] == 2:
            draws.append(replicate.x.tolist())
    return draws


def _sensitivity(data, solution, predicted, rank):
    """Linearized ratio response to a common additive offset in either input."""
    f, x, _, scale = data
    response = {"f0": None, "X": None}
    if rank < 2:
        return response
    for name, values in (("f0", f), ("X", x)):
        samples = []
        for step in (-1e-5, 1e-5):
            shifted = np.clip(values + step, 0, 1)
            if name == "X":
                shifted = np.where((shifted == 0) | (shifted == 1), values, shifted)
            args = (shifted, x) if name == "f0" else (f, shifted)
            try:
                samples.append((shifted, kinetics.cumulative_many(*args, *solution.x)))
            except Problem:
                samples.append((values, predicted))
        (lo, left), (hi, right) = samples
        if np.any(hi <= lo):
            continue
        slope = (right - left) / (hi - lo)
        try:
            delta = np.linalg.lstsq(solution.jac, -slope * (scale.min() / scale), rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(delta).all():
            response[name] = delta.tolist()
    return response


def _validate(rows, weighting, bootstrap, seed, cancelled):
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise Problem("invalid_input", "Expected a nonempty list of observations", ["rows"])
    if weighting not in ("uniform", "inverse_variance"):
        raise Problem("invalid_input", "Unknown weighting scheme", ["weighting"])
    for name, value in (("bootstrap", bootstrap), ("seed", seed)):
        if type(value) is not int or value < 0:
            raise Problem("invalid_input", "Expected a nonnegative integer", [name])
    if cancelled is not None and not callable(cancelled):
        raise Problem("invalid_input", "Expected a cancellation callback", ["cancelled"])
    try:
        observations = [Observation.model_validate(row) for row in rows]
    except (ValidationError, OverflowError) as exc:
        raise Problem("invalid_input", "Invalid cumulative observation", ["rows"]) from exc
    if weighting == "inverse_variance" and any(row.dF is None for row in observations):
        raise Problem("invalid_input", "Inverse variance requires dF on every observation", ["dF"])
    return observations


def fit(
    rows: list[dict],
    weighting: str = "uniform",
    bootstrap: int = 20,
    seed: int = 1,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Fit ordered cumulative observations. See docs/inference.md for result semantics."""
    observations = _validate(rows, weighting, bootstrap, seed, cancelled)

    def check():
        if cancelled is not None and cancelled():
            raise Problem("cancelled", "Fit cancelled")

    check()
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(observations):
        groups.setdefault(row.group, []).append(i)
    f, x, observed, sigma = np.array([[r.f0, r.X, r.F, r.dF] for r in observations], dtype=float).T
    scale = sigma if weighting == "inverse_variance" else np.ones_like(f)
    data = np.array([f, x, observed, scale])
    diagnostics = {
        "n": len(rows),
        "n_groups": len(groups),
        "weighting": weighting,
        "bootstrap_requested": bootstrap,
        "bootstrap_accepted": 0,
        "seed": seed,
        "objective": None,
        "rmse": None,
        "rank": None,
        "condition": None,
        "sensitivity": {"f0": None, "X": None},
    }
    joint = {"method": "group_bootstrap", "covariance": None, "percentiles_95": None}
    result: dict = {
        "r1": None,
        "r2": None,
        "warnings": ["nonconvergence"],
        "status": "nonconverged",
        "draws": [],
        "diagnostics": diagnostics,
        "points": [],
        "joint_uncertainty": joint,
    }
    solution = _solve(data, check)
    if solution is None:
        return result
    predicted = kinetics.cumulative_many(f, x, *solution.x)
    errors = observed - predicted
    with np.errstate(over="ignore"):
        objective = float(np.sum((errors / scale) ** 2))
        standardized = errors / sigma
    if not np.isfinite(objective):
        raise Problem("invalid_input", "Weighted objective out of range", ["dF"])
    rmse = float(np.sqrt(np.mean(errors**2)))
    rank, condition, smallest = _design(solution)
    diagnostics.update(
        objective=objective,
        rmse=rmse,
        rank=rank,
        condition=condition,
        sensitivity=_sensitivity(data, solution, predicted, rank),
    )
    warnings = []
    if (
        rank < 2
        or len(groups) < 3
        or np.ptp(f) < 0.05
        or condition > 100
        or smallest < 1e-3 * np.sqrt(len(rows))
    ):
        warnings.append("weak_identification")
    known = standardized[~np.isnan(sigma)]
    if (known.size and np.linalg.norm(known) > 2 * np.sqrt(known.size)) or (
        known.size < len(rows) and rmse > 0.03
    ):
        warnings.append("model_mismatch")
    status = "inconclusive" if warnings else "ok"
    if np.min(solution.x) <= 1e-8:
        warnings.append("boundary")
    draws = []
    if bootstrap and rank == 2 and len(groups) >= 2:
        draws = _bootstrap(data, groups, solution, bootstrap, seed, check)
    diagnostics["bootstrap_accepted"] = len(draws)
    if len(draws) < bootstrap:
        warnings.append("bootstrap_incomplete")
        if 2 * len(draws) < bootstrap:
            status = "inconclusive"
    if len(draws) >= 2:
        joint["covariance"] = np.cov(draws, rowvar=False).tolist()
        joint["percentiles_95"] = np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()
    points = [
        dict(row.model_dump(), predicted=float(y), residual=float(e))
        for row, y, e in zip(observations, predicted, errors, strict=True)
    ]
    result.update(
        r1=float(solution.x[0]),
        r2=float(solution.x[1]),
        warnings=warnings,
        status=status,
        draws=draws,
        points=points,
    )
    return result
