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


def _weights(f, scale):
    # Pure feeds constrain propagation but their residuals are constant. Don't
    # let a precise control set the gradient scale for the entire regression.
    mixed = (f > 0) & (f < 1)
    weight = np.zeros_like(scale)
    if mixed.any():
        weight[mixed] = scale[mixed].min() / scale[mixed]
    return weight


def _solve(data, check, warm=None):
    f, x, observed, scale = data
    weight = _weights(f, scale)
    # Gradient contributions scale quadratically in the relative weights.
    gtol = 1e-12 * weight.min(initial=1, where=weight > 0) ** 2

    def residual(pair, weights):
        check()
        return weights * (kinetics.cumulative_many(f, x, *pair) - observed)

    def trial(start, method, weights=weight, *, refining=None):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                candidate = least_squares(
                    residual,
                    start,
                    args=(weights,),
                    bounds=(0, np.inf),
                    method=method,
                    max_nfev=150,
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=max(1e-15, gtol),
                )
        except Problem as exc:
            code = exc.detail["code"]
            if code not in {"exhausted", "singular", "numerical_failure"}:
                raise
            if refining is not None and code in {"singular", "exhausted"}:
                # A tiny positive TRF estimate may only approximate an
                # unattainable infimum. Do not certify it as an interior fit.
                refining.unresolved_boundary = True
            return None
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return None
        if not candidate.success or not np.isfinite(candidate.cost):
            return None
        if not np.isfinite(candidate.x).all() or not np.isfinite(candidate.jac).all():
            return None
        # Backends may return a sub-ulp positive ratio for an exact zero
        # (observed at 8.55e-18 and 3.01e-17 on native CI). Re-evaluate the
        # actual boundary, including pure controls, rather than clipping.
        eps = np.finfo(float).eps
        near = (candidate.x > 0) & (candidate.x <= eps)
        if near.any():
            face = np.where(near, 0.0, candidate.x)
            try:
                at_face = residual(face, weights)
            except Problem as exc:
                if exc.detail["code"] not in {"singular", "exhausted", "numerical_failure"}:
                    raise
                candidate.unresolved_boundary = True
            else:
                if np.all(np.abs(at_face - candidate.fun) <= 8 * eps * weights):
                    candidate.x = face
                    candidate.fun = at_face
                    candidate.cost = float(at_face @ at_face) / 2
        return candidate

    if warm is not None:
        candidate = trial(warm, "dogbox")
        if candidate is not None:
            return candidate
    starts = list(_STARTS)
    if gtol < 1e-15:
        # If the requested tolerance is below the solver floor, recover a
        # starting direction from all rows. Compare only weighted objectives.
        initial = trial((1, 1), "trf", np.ones_like(weight))
        if initial is not None:
            starts.append((initial.x, "dogbox"))
    best = None
    for start, method in starts:
        candidate = trial(start, method)
        if candidate is not None and (best is None or candidate.cost < best.cost):
            best = candidate
    # All fixed axis starts can exhaust a feed even when the optimum on
    # that axis is feasible. Refine a near-bound solution locally.
    if best is not None and 0 < min(best.x) < 1e-3:
        candidate = trial(best.x, "dogbox", refining=best)
        if candidate is not None and candidate.cost < best.cost:
            best = candidate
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
        if replicate is None or replicate.get("unresolved_boundary"):
            continue
        if _design(replicate)[0] == 2:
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
            delta = np.linalg.lstsq(solution.jac, -slope * _weights(f, scale), rcond=None)[0]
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
    runs: dict[str, tuple[str, float]] = {}
    for row in observations:
        key = (row.group, row.f0)
        if runs.setdefault(row.run_id, key) != key:
            raise Problem("invalid_input", "Group or initial feed changed within a run", ["rows"])
    if weighting == "inverse_variance" and any(row.dF is None for row in observations):
        raise Problem("invalid_input", "Inverse variance requires dF on every observation", ["dF"])
    return observations


def _mismatch(standardized, rmse):
    known = standardized[~np.isnan(standardized)]
    return np.linalg.norm(known) > 2 * np.sqrt(known.size) or (
        known.size < standardized.size and rmse > 0.03
    )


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
    mixed = (f > 0) & (f < 1)
    mixed_groups = {row.group for row in observations if 0 < row.f0 < 1}
    # Even an exact fit can have less than one sigma of signal for an
    # order-one scaled ratio change. For uniform weights the smallest dF
    # gives a conservative test; missing dF disables this additional check.
    if (
        rank < 2
        or len(mixed_groups) < 3
        or np.ptp(f[mixed]) < 0.05
        or condition > 100
        or smallest < 1e-3 * np.sqrt(mixed.sum())
        or smallest < sigma[mixed].min()
        or solution.get("unresolved_boundary")
    ):
        warnings.append("weak_identification")
    if _mismatch(standardized, rmse) or (
        mixed.any()
        and not mixed.all()
        and _mismatch(standardized[mixed], np.sqrt(np.mean(errors[mixed] ** 2)))
    ):
        warnings.append("model_mismatch")
    status = "inconclusive" if warnings else "ok"
    if np.min(solution.x) <= 1e-8:
        warnings.append("boundary")
    draws = []
    if bootstrap and rank == 2 and len(mixed_groups) >= 2:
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
