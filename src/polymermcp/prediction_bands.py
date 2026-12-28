"""Pointwise composition spread from paired terminal-ratio bootstrap draws."""

from math import isfinite

import numpy as np

from . import kinetics
from .domain import Problem

_CHANNELS = ("F1", "F1_cumulative", "f1")
_MAX_DRAWS = 5_000
_MAX_GRID = 1_000
_MAX_EVALUATIONS = 500_000
_MIN_DRAWS = 100
_MIN_PER_TAIL = 5
_SPREAD_TOL = 1e-12


def _number(value: float, field: str) -> float:
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(number) and number >= 0:
                return number
    raise Problem("invalid_input", "Expected a finite nonnegative number", [field])


def _pairs(draws: list[list[float]]) -> list[tuple[float, float]]:
    pairs = []
    for pair in draws:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise Problem("invalid_input", "Expected ordered [r1, r2] pairs", ["draws"])
        pairs.append((_number(pair[0], "draws"), _number(pair[1], "draws")))
    return pairs


def _summary(lower: float, median: float, upper: float) -> dict:
    # A physical invariant may collapse one observable but not the others.
    flat = upper - lower <= _SPREAD_TOL
    return {
        "lower": None if flat else lower,
        "median": median,
        "upper": None if flat else upper,
        "abstention": "negligible_spread" if flat else None,
    }


def bands(
    f0: float, conversions: list[float], draws: list[list[float]], *, level: float = 0.95
) -> dict:
    """Propagate accepted fit draws over a fixed molar conversion grid, without refitting.

    Intervals are pointwise, not simultaneous or predictive of measurement noise.
    A failed trajectory invalidates the request; never select draws on solver success.
    """
    f0 = _number(f0, "f0")
    if f0 > 1:
        raise Problem("invalid_input", "Expected 0 <= f0 <= 1", ["f0"])
    level = _number(level, "level")
    if not 0 < level < 1:
        raise Problem("invalid_input", "Expected 0 < level < 1", ["level"])
    if not isinstance(conversions, list) or not 1 <= len(conversions) <= _MAX_GRID:
        raise Problem("invalid_input", f"Supply 1 to {_MAX_GRID} conversions", ["conversions"])
    if not isinstance(draws, list) or not 1 <= len(draws) <= _MAX_DRAWS:
        raise Problem("invalid_input", f"Supply 1 to {_MAX_DRAWS} draw pairs", ["draws"])
    n = len(draws)
    if n * len(conversions) > _MAX_EVALUATIONS:
        raise Problem(
            "invalid_input", f"At most {_MAX_EVALUATIONS} draw-points", ["draws", "conversions"]
        )
    grid = [_number(x, "conversions") for x in conversions]
    if not all(0 < x < 1 for x in grid):
        raise Problem("invalid_input", "Expected 0 < X < 1", ["conversions"])
    pairs = _pairs(draws)
    # Compare levels rather than rounding up a count computed from 1 - level.
    if n < _MIN_DRAWS or level > 1 - 2 * _MIN_PER_TAIL / n:
        raise Problem(
            "insufficient_draws",
            f"Require at least {_MIN_DRAWS} accepted pairs and {_MIN_PER_TAIL} expected per tail",
            ["draws", "level"],
        )

    samples = np.empty((n, len(grid), len(_CHANNELS)))
    for i, (r1, r2) in enumerate(pairs):
        rows = kinetics.drift(f0, r1, r2, grid)
        samples[i] = [(row["F1"], row["F1_cumulative"], row["f1"]) for row in rows]
    if not ((samples >= 0) & (samples <= 1)).all():
        raise Problem("numerical_failure", "Invalid composition", ["f0", "conversions", "draws"])

    tail = (1 - level) / 2
    quantiles = np.quantile(samples, [tail, 0.5, 1 - tail], axis=0, method="linear")
    points = []
    for x, columns in zip(grid, quantiles.transpose(1, 2, 0).tolist(), strict=True):
        point: dict = {"X": x}
        for key, values in zip(_CHANNELS, columns, strict=True):
            point[key] = _summary(*values)
        points.append(point)
    return {
        "f0": f0,
        "level": level,
        "n_draws": n,
        "scope": "pointwise_parameter_only",
        "method": "paired_bootstrap_linear_percentiles",
        "units": {"X": "total_molar_conversion", "composition": "M1_mole_fraction"},
        "evidence": "numerical_propagation",
        "limitations": [
            "Fixed feed and conversions; no measurement noise or model discrepancy.",
            "Not simultaneous intervals or evidence of experimental coverage.",
        ],
        "points": points,
    }
