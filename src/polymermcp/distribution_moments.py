"""Mass-weighted moments for discrete, calibrated SEC bins.

Inputs are molar masses in g/mol and relative masses already integrated over
each bin. Bin heights and widths are not accepted or reinterpreted.
"""

import math
import sys

from .domain import Problem

MIN_BINS = 1
MAX_BINS = 10000


def _finite_list(values: object, name: str) -> list[float]:
    if not isinstance(values, list):
        raise Problem("invalid_input", f"{name} must be a list", [name])
    if not MIN_BINS <= len(values) <= MAX_BINS:
        raise Problem(
            "invalid_input",
            f"{name} must contain {MIN_BINS} to {MAX_BINS} bins",
            [name],
        )
    converted: list[float] = []
    for index, value in enumerate(values):
        field = f"{name}[{index}]"
        if type(value) not in (int, float):
            raise Problem("invalid_input", f"{field} must be an int or float", [field])
        try:
            number = float(value)
        except OverflowError:
            raise Problem(
                "invalid_input", f"{field} is outside the finite float range", [field]
            ) from None
        if not math.isfinite(number):
            raise Problem("invalid_input", f"{field} must be finite", [field])
        converted.append(number)
    return converted


def _positive_sum(terms: list[float], field: str) -> float:
    try:
        total = math.fsum(terms)
    except (OverflowError, ValueError):
        raise Problem(
            "invalid_input", f"{field} moments overflow or are not finite", [field]
        ) from None
    if not math.isfinite(total) or total <= 0.0:
        raise Problem("invalid_input", f"{field} moments overflow or are not finite", [field])
    return total


def mass_moments(molar_mass: list[float], mass: list[float]) -> dict:
    """Return Mn, Mw, Mz and dispersity for discrete SEC bins.

    ``mass`` is the already integrated mass in each bin (relative units), not
    a density or height, so no bin width or calibration fit is applied.
    """
    molar_masses = _finite_list(molar_mass, "molar_mass")
    masses = _finite_list(mass, "mass")
    if len(molar_masses) != len(masses):
        raise Problem(
            "invalid_input",
            "molar_mass and mass must have the same length",
            ["molar_mass", "mass"],
        )
    for index, value in enumerate(molar_masses):
        if value <= 0.0:
            raise Problem(
                "invalid_input",
                f"molar_mass[{index}] must be positive",
                [f"molar_mass[{index}]"],
            )
    for index, value in enumerate(masses):
        if value < 0.0:
            raise Problem(
                "invalid_input",
                f"mass[{index}] must be nonnegative",
                [f"mass[{index}]"],
            )

    try:
        total_mass = math.fsum(masses)
    except (OverflowError, ValueError):
        raise Problem("invalid_input", "mass total is not finite", ["mass"]) from None
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise Problem("invalid_input", "mass must have a positive finite total", ["mass"])

    inverse_terms: list[float] = []
    weight_terms: list[float] = []
    square_terms: list[float] = []
    active: set[float] = set()
    for index, (molar, amount) in enumerate(zip(molar_masses, masses, strict=True)):
        if amount == 0:
            continue
        weight = amount / total_mass
        inverse = weight / molar
        weighted = weight * molar
        squared = weighted * molar
        # Subnormal products can distort Mz substantially even if still nonzero.
        if not all(
            sys.float_info.min <= v < math.inf for v in (weight, inverse, weighted, squared)
        ):
            raise Problem(
                "invalid_input",
                f"Cannot calculate bin {index} reliably. Check the mass and molar mass scales.",
                [f"molar_mass[{index}]", f"mass[{index}]"],
            )
        active.add(molar)
        inverse_terms.append(inverse)
        weight_terms.append(weighted)
        square_terms.append(squared)

    if len(active) == 1:
        m = active.pop()
        return {"Mn": m, "Mw": m, "Mz": m, "dispersity": 1.0}

    mn = 1.0 / _positive_sum(inverse_terms, "molar_mass")
    mw = _positive_sum(weight_terms, "molar_mass")
    mz = _positive_sum(square_terms, "molar_mass") / mw
    # The weighted means are ordered analytically. Accept only roundoff-sized
    # inversions for nearly monodisperse bins, so SEC import can reuse the result.
    if (mn > mw and not math.isclose(mn, mw, rel_tol=1e-14)) or (
        mz < mw and not math.isclose(mz, mw, rel_tol=1e-14)
    ):
        raise Problem("invalid_input", "Unreliable molar mass averages", ["molar_mass", "mass"])
    mn, mz = min(mn, mw), max(mz, mw)
    if not math.isfinite(mw / mn) or not math.isfinite(mz):
        raise Problem("invalid_input", "Computed moments are not finite", ["molar_mass", "mass"])
    return {"Mn": mn, "Mw": mw, "Mz": mz, "dispersity": mw / mn}
