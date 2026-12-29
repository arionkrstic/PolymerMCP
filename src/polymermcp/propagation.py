"""Local uncertainty of observed minus predicted cumulative M1 mole fraction."""

import math
from itertools import product
from typing import TypedDict

from .domain import Problem
from .kinetics import BALANCE_TOL, _near_exhaustion, cumulative_many, drift

_MAX_ROWS = 128
_MAX_RATIO = 1000.0
_FIELDS = ("f0", "X", "F", "dF", "df0", "dX")
_STEP = 1e-4
_ABS_TOL = 1e-7
_REL_TOL = 1e-5
_CURVATURE_LIMIT = 0.1
_RESOLUTION = 1e-12
_BOUNDARY_GUARD = 4 * math.ulp(1.0)


class _Check(TypedDict):
    scheme: str
    step: float
    change: float | None
    stable: bool


def _number(value: object, field: str, upper: float) -> float:
    # Check before conversion: even arbitrarily large JSON integers fail cleanly.
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= upper:
        raise Problem("invalid_input", "Expected a finite number in range", [field])
    return float(value)


def _validate(row: object) -> dict[str, float]:
    if not isinstance(row, dict) or len(row) != len(_FIELDS) or any(k not in row for k in _FIELDS):
        raise Problem(
            "invalid_input",
            "Expected only f0, X, F, dF, df0 and dX; correlations are unsupported",
            ["rows"],
        )
    values = {key: _number(row[key], key, 1.0) for key in _FIELDS}
    f, x, observed = values["f0"], values["X"], values["F"]
    if not 0 < x < 1:
        raise Problem("invalid_input", "Conversion must be strictly between zero and one", ["X"])
    if not -BALANCE_TOL <= f - x * observed <= 1 - x + BALANCE_TOL:
        raise Problem("invalid_input", "Composition exceeds available feed", ["f0", "X", "F"])
    return values


def _probe(
    row: dict[str, float], offsets: list[tuple[float, float]], r1: float, r2: float
) -> list[float] | None:
    f = [row["f0"] + df for df, _ in offsets]
    x = [row["X"] + dx for _, dx in offsets]
    try:
        return [float(v) for v in cumulative_many(f, x, r1, r2)]
    except Problem as exc:
        # A valid nominal point need not have a propagating neighbourhood.
        if exc.detail["code"] not in ("singular", "exhausted", "numerical_failure"):
            raise
        return None


def _derivative(
    row: dict[str, float], axis: str, predicted: float, r1: float, r2: float
) -> tuple[float | None, _Check]:
    # Compare second-order slopes at h and h/2. Near either endpoint, turn
    # both stencils inward rather than shrinking h below numerical resolution.
    h = _STEP
    t = row[axis]
    scheme = "forward" if t <= h else "backward" if t >= 1 - h else "central"
    check: _Check = {"scheme": scheme, "step": h, "change": None, "stable": False}
    step = -h if scheme == "backward" else h
    shifts = [-h, -h / 2, h / 2, h] if scheme == "central" else [step / 2, step, 2 * step]
    offsets = [(d, 0.0) if axis == "f0" else (0.0, d) for d in shifts]
    values = _probe(row, offsets, r1, r2)
    if values is None:
        return None, check
    if scheme == "central":
        a, b, c, d = values
        coarse, fine = (d - a) / (2 * h), (c - b) / h
    else:
        half, full, double = (v - predicted for v in values)
        coarse, fine = (4 * full - double) / (2 * step), (4 * half - full) / step
    check["change"] = abs(fine - coarse)
    check["stable"] = math.isclose(fine, coarse, rel_tol=_REL_TOL, abs_tol=_ABS_TOL)
    return fine, check


def _boundary(row: dict[str, float]) -> bool:
    # Check both inventories at the extremes of the one-standard-uncertainty box.
    f, x, observed = row["f0"], row["X"], row["F"]
    df, dx, sigma = row["df0"], row["dX"], row["dF"]
    # Complements and corner arithmetic can leave a tiny positive margin at equality.
    if min(x - dx, (1 - x) - dx) <= _BOUNDARY_GUARD:
        return True
    for feed, polymer in ((f, observed), (1 - f, 1 - observed)):
        if min(feed - df, polymer - sigma) <= _BOUNDARY_GUARD:
            return True
        if (feed - df) - (x + dx) * (polymer + sigma) <= _BOUNDARY_GUARD:
            return True
    return False


def _linearization_warning(
    row: dict[str, float], predicted: float, feed: float, conversion: float, r1: float, r2: float
) -> str | None:
    # Test axes and corners: an interaction can be invisible on either axis alone.
    df, dx = row["df0"], row["dX"]
    feeds = (-df, 0.0, df) if df else (0.0,)
    conversions = (-dx, 0.0, dx) if dx else (0.0,)
    offsets = [(a, b) for a, b in product(feeds, conversions) if a or b]
    if not offsets:
        return None
    # A rounded complement can put a touching corner just inside the strict domain.
    if any(_near_exhaustion(row["f0"] + a, row["X"] + b, r1, r2) for a, b in offsets):
        return "unreliable_linearization"
    values = _probe(row, offsets, r1, r2)
    if values is None:
        return "unreliable_linearization"
    for (a, b), value in zip(offsets, values, strict=True):
        u, v = feed * a, conversion * b
        error = abs((value - predicted) - (u + v))
        if error > _RESOLUTION + _CURVATURE_LIMIT * math.hypot(u, v):
            return "unreliable_linearization"
    return None


def _point(row: dict[str, float], r1: float, r2: float) -> dict:
    predicted = drift(row["f0"], r1, r2, [row["X"]])[0]["F1_cumulative"]
    residual = row["F"] - predicted
    warnings = ["boundary"] if _boundary(row) else []
    derivatives: dict[str, float | None] = {}
    checks: dict[str, _Check] = {}
    contributions: dict[str, float | None] = {"F": row["dF"]}
    for axis in ("f0", "X"):
        slope, check = _derivative(row, axis, predicted, r1, r2)
        derivatives[axis], checks[axis] = slope, check
        sigma = row["d" + axis]
        if not check["stable"] or slope is None:
            contributions[axis] = None if sigma else 0.0
            warnings.append("unstable_derivative_" + axis)
            continue
        contributions[axis] = abs(slope) * sigma

    feed, conversion = derivatives["f0"], derivatives["X"]
    if not warnings and feed is not None and conversion is not None:
        warning = _linearization_warning(row, predicted, feed, conversion, r1, r2)
        if warning:
            warnings.append(warning)

    terms = [v for v in contributions.values() if v is not None]
    uncertainty = math.hypot(*terms) if len(terms) == 3 else None
    if uncertainty == 0:
        warnings.append("zero_variance")
    elif uncertainty is not None and uncertainty <= _RESOLUTION:
        warnings.append("below_resolution")
    return {
        **row,
        "predicted": predicted,
        "residual": residual,
        "derivatives": derivatives,
        "derivative_stability": checks,
        "contributions": contributions,
        "standard_uncertainty": uncertainty,
        "standardized_residual": residual / uncertainty if uncertainty and not warnings else None,
        "warnings": warnings,
    }


def propagate(rows: list[dict], r1: float, r2: float) -> dict:
    """Propagate independent within-row standard uncertainties at fixed ratios."""
    r1 = _number(r1, "r1", _MAX_RATIO)
    r2 = _number(r2, "r2", _MAX_RATIO)
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_ROWS:
        raise Problem("invalid_input", f"Expected 1 to {_MAX_ROWS} observations", ["rows"])
    observations = [_validate(row) for row in rows]
    return {
        "method": "first_order_independent_inputs",
        "evidence": "numerical",
        "r1": r1,
        "r2": r2,
        "units": {
            "f0": "mole fraction",
            "df0": "mole fraction",
            "F": "mole fraction",
            "dF": "mole fraction",
            "X": "fractional molar conversion",
            "dX": "fractional molar conversion",
            "r1": "dimensionless",
            "r2": "dimensionless",
            "predicted": "mole fraction",
            "residual": "mole fraction",
            "derivatives": "dimensionless",
            "contributions": "mole fraction",
            "standard_uncertainty": "mole fraction",
            "standardized_residual": "dimensionless",
        },
        "limits": [
            "Closed binary batch, fixed terminal-model ratios; not fit confidence.",
            "Independent inputs within each row; no independence assumed between aliquots.",
            "Local numerical checks only; no weights or confidence intervals.",
        ],
        "rows": [_point(row, r1, r2) for row in observations],
    }
