"""Model-free consistency check on rounded, closed binary batch observations."""

from fractions import Fraction
from itertools import product

from .domain import Problem


def check_balance(f0: float, X: float, f1: float, F: float, tolerance: float) -> dict:
    """Compare initial M1 with remaining plus incorporated M1, on a molar basis.

    Tolerance is an absolute half-width on EACH input, not a standard error.
    This diagnostic does not modify data or relax the checks made on ingestion.
    """
    fields = {"f0": f0, "X": X, "f1": f1, "F": F, "tolerance": tolerance}
    for key, value in fields.items():
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise Problem("invalid_input", f"Use a fraction from 0 to 1 for {key}", [key])
    if not 0 < X < 1:
        raise Problem("invalid_input", "Use total molar conversion strictly between 0 and 1", ["X"])

    # Preserve decimal rounding at touching interval boundaries. The residual
    # is affine in each variable separately, so its extrema occur at corners.
    initial, x, feed, polymer, width = (Fraction(str(v)) for v in fields.values())
    bounds = [
        (max(Fraction(0), v - width), min(Fraction(1), v + width))
        for v in (initial, x, feed, polymer)
    ]
    corners = [a - (1 - b) * c - b * d for a, b, c, d in product(*bounds)]
    gap = max(Fraction(0), min(corners), -max(corners))
    return {
        "residual": float(initial - (1 - x) * feed - x * polymer),
        "minimum_gap": float(gap),
        "compatible": gap == 0,
        "tolerance": float(width),
    }
