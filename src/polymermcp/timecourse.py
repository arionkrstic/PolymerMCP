"""Piecewise linear time lookup on a measured monotone conversion curve."""

import math
from bisect import bisect_left
from fractions import Fraction
from numbers import Real

from .domain import Problem

MIN_POINTS = 2
MAX_POINTS = 10_000


def _number(value: object, field: str, *, upper: float | None = None) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            v = float(value)
            if math.isfinite(v) and v >= 0.0 and (upper is None or v <= upper):
                return 0.0 if v == 0.0 else v
        except OverflowError:
            pass
    raise Problem("invalid_input", f"Invalid numeric value for {field}", [field])


def _curve(
    values: list[float] | tuple[float, ...], field: str, *, upper: float | None
) -> list[float]:
    if not (MIN_POINTS <= len(values) <= MAX_POINTS):
        raise Problem(
            "invalid_input",
            f"Expected {MIN_POINTS}..{MAX_POINTS} {field} values",
            [field],
        )
    out: list[float] = []
    previous: float | None = None
    for raw in values:
        current = _number(raw, field, upper=upper)
        if previous is not None and current <= previous:
            raise Problem("invalid_input", f"{field} must be strictly increasing", [field])
        out.append(current)
        previous = current
    return out


def time_at_conversion(
    minutes: list[float], conversion: list[float], target: float
) -> dict[str, float | bool]:
    """Return observed or linearly bracketed time for a target total molar conversion."""
    if not isinstance(minutes, (list, tuple)):
        raise Problem("invalid_input", "Expected a list of minutes values", ["minutes"])
    if not isinstance(conversion, (list, tuple)):
        raise Problem("invalid_input", "Expected a list of conversion values", ["conversion"])
    if len(minutes) != len(conversion):
        raise Problem(
            "invalid_input",
            "Expected equal-length minutes and conversion curves",
            ["minutes", "conversion"],
        )
    times = _curve(minutes, "minutes", upper=None)
    convs = _curve(conversion, "conversion", upper=1.0)
    goal = _number(target, "target", upper=1.0)
    if goal < convs[0] or goal > convs[-1]:
        raise Problem(
            "out_of_range",
            "Target conversion lies outside the observed range",
            ["target"],
        )
    idx = bisect_left(convs, goal)
    if convs[idx] == goal:
        t = times[idx]
        return {"minutes": t, "lower_minutes": t, "upper_minutes": t, "exact": True}
    t0, t1 = times[idx - 1], times[idx]
    x0, x1 = convs[idx - 1], convs[idx]
    # Exact rational interpolation avoids intermediate overflow, underflow, and cancellation.
    exact_time = Fraction(t0) + (
        (Fraction(t1) - Fraction(t0)) * (Fraction(goal) - Fraction(x0))
    ) / (Fraction(x1) - Fraction(x0))
    return {
        "minutes": float(exact_time),
        "lower_minutes": t0,
        "upper_minutes": t1,
        "exact": False,
    }
