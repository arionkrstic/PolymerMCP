"""Inverse terminal binary batch design for a target cumulative M1 mole fraction."""

import math
from numbers import Real

import numpy as np
from scipy import optimize

from . import kinetics
from .domain import Problem

_EPS = math.ulp(1.0)
_MAX_ITER = 200
_LOG_RATIO_THRESHOLD = 1e4
_CONDITION_STEP = 1e-6
_REFINE_RADIUS = 1e-10
_MAX_REL_UNCERTAINTY = 1e-6
_RESIDUAL_REL_TOL = 1e-12
_DESIGN_FIELDS = ["target", "X", "r1", "r2"]


def _validate(value: object, field: str, *, unit_interior: bool = False) -> float:
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            v = float(value)
            if math.isfinite(v) and v > 0.0 and (not unit_interior or v < 1.0):
                return v
        except OverflowError:
            pass
    kind = "open unit interval (0, 1)" if unit_interior else "strictly positive finite number"
    raise Problem("invalid_input", f"Expected {kind} for {field}", [field])


def _drift_point(f0: float, x: float, r1: float, r2: float) -> dict[str, float]:
    rows = kinetics.drift(f0, r1, r2, [x])
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise Problem("numerical_failure", "Unexpected kinetics.drift output", _DESIGN_FIELDS)
    row = rows[0]
    values: dict[str, float] = {}
    for key in ("f1", "F1", "F1_cumulative"):
        raw = row.get(key)
        if not isinstance(raw, Real) or isinstance(raw, (bool, np.bool_)):
            raise Problem("numerical_failure", f"Invalid {key} from kinetics.drift", _DESIGN_FIELDS)
        v = float(raw)
        if not (math.isfinite(v) and 0.0 <= v <= 1.0):
            raise Problem(
                "numerical_failure", f"Out-of-range {key} from kinetics.drift", _DESIGN_FIELDS
            )
        values[key] = v
    if abs((1.0 - x) * values["f1"] + x * values["F1_cumulative"] - f0) > kinetics.BALANCE_TOL:
        raise Problem("numerical_failure", "Batch mass balance check failed", _DESIGN_FIELDS)
    return values


def _brentq(func, a: float, b: float, *, xtol: float) -> float:
    try:
        root, info = optimize.brentq(
            func, a, b, xtol=xtol, rtol=4.0 * _EPS, maxiter=_MAX_ITER, full_output=True, disp=False
        )
    except (ValueError, RuntimeError) as exc:
        raise Problem(
            "numerical_failure", "Bracketed inverse failed to converge", _DESIGN_FIELDS
        ) from exc
    if not getattr(info, "converged", False):
        raise Problem("numerical_failure", "Bracketed inverse did not converge", _DESIGN_FIELDS)
    value = float(root)
    if not math.isfinite(value):
        raise Problem("numerical_failure", "Bracketed inverse returned non-finite", _DESIGN_FIELDS)
    return value


def _solve_interior(res, lo: float, hi: float) -> float:
    if hi / lo > _LOG_RATIO_THRESHOLD:
        log_root = _brentq(lambda u: res(math.exp(u)), math.log(lo), math.log(hi), xtol=4.0 * _EPS)
        p = math.exp(log_root)
        if not (math.isfinite(p) and lo < p < hi):
            raise Problem(
                "numerical_failure", "Inverse root collapsed to bracket boundary", _DESIGN_FIELDS
            )
        lo_ref = max(lo, p * (1.0 - _REFINE_RADIUS))
        hi_ref = min(hi, p * (1.0 + _REFINE_RADIUS))
        if lo_ref < hi_ref and res(lo_ref) < 0.0 < res(hi_ref):
            p = _brentq(res, lo_ref, hi_ref, xtol=math.ulp(0.0))
    else:
        p = _brentq(res, lo, hi, xtol=math.ulp(0.0))
    if not (math.isfinite(p) and lo < p < hi):
        raise Problem(
            "numerical_failure", "Inverse root collapsed to bracket boundary", _DESIGN_FIELDS
        )
    return p


def target_feed(target: float, X: float, r1: float, r2: float) -> dict[str, float]:
    """Find interior initial feed f0 achieving cumulative M1 fraction target at conversion X."""
    target_val = _validate(target, "target", unit_interior=True)
    x_val = _validate(X, "X", unit_interior=True)
    r1_val = _validate(r1, "r1")
    r2_val = _validate(r2, "r2")

    # Solve in the lower-target component orientation for symmetry and trace precision.
    swapped = target_val > 0.5
    t = 1.0 - target_val if swapped else target_val
    ra, rb = (r2_val, r1_val) if swapped else (r1_val, r2_val)

    # Exact mass balance constrains f0 to (X*t, 1 - X*(1-t)).
    lo_raw = x_val * t
    lo = lo_raw if lo_raw > 0.0 else math.ulp(0.0)
    hi = (1.0 - x_val) + x_val * t if x_val >= 0.5 else 1.0 - x_val * (1.0 - t)
    if not (0.0 < lo < hi <= 1.0):
        raise Problem("numerical_failure", "Feasible feed bracket collapsed", _DESIGN_FIELDS)

    def residual(feed: float) -> float:
        return _drift_point(feed, x_val, ra, rb)["F1_cumulative"] - t

    flo = residual(lo)
    fhi = residual(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi) and flo < 0.0 < fhi):
        raise Problem(
            "numerical_failure",
            "Target is not strictly bracketed on the interior feed domain",
            _DESIGN_FIELDS,
        )

    p = _solve_interior(residual, lo, hi)
    if not (0.0 < p < 1.0):
        raise Problem("numerical_failure", "Solved feed is not strictly interior", _DESIGN_FIELDS)

    span = min(p, 1.0 - p)
    step = _CONDITION_STEP * span
    pm = max(lo, min(p - step, math.nextafter(p, 0.0)))
    pp = min(hi, max(p + step, math.nextafter(p, 1.0)))
    fm = residual(pm)
    fp = residual(pp)
    if not (math.isfinite(fm) and math.isfinite(fp) and fm < 0.0 < fp):
        raise Problem(
            "numerical_failure", "Local inverse bracket is flat or non-monotone", _DESIGN_FIELDS
        )

    s_left = -fm / (p - pm)
    s_right = fp / (pp - p)
    s_min = min(s_left, s_right)
    s_max = max(s_left, s_right)
    if not (math.isfinite(s_min) and s_min > 0.0 and math.isfinite(s_max)):
        raise Problem("numerical_failure", "Inverse problem is singular", _DESIGN_FIELDS)
    if (kinetics.RTOL * t / s_min) / span > _MAX_REL_UNCERTAINTY:
        raise Problem(
            "numerical_failure",
            "Inverse feed is too ill-conditioned to resolve reliably",
            _DESIGN_FIELDS,
        )

    f0 = 1.0 - p if swapped else p
    if not (0.0 < f0 < 1.0):
        raise Problem("numerical_failure", "Solved feed is not strictly interior", _DESIGN_FIELDS)

    point = _drift_point(f0, x_val, r1_val, r2_val)
    res_tol = max(
        _RESIDUAL_REL_TOL * t,
        4.0 * kinetics.RTOL * t,
        4.0 * min(s_max, 1.0 / x_val) * math.ulp(f0),
    )
    if abs(point["F1_cumulative"] - target_val) > res_tol:
        raise Problem(
            "numerical_failure", "Verified cumulative composition missed target", _DESIGN_FIELDS
        )

    return {
        "f0": float(f0),
        "X": float(x_val),
        "f1": point["f1"],
        "F1": point["F1"],
        "F1_cumulative": point["F1_cumulative"],
        "target": float(target_val),
    }
