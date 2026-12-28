"""Stationary terminal-copolymerization sequence statistics for a binary feed."""

import math
from numbers import Real

import numpy as np

from .domain import Problem
from .kinetics import instant


def _number(value: float, field: str) -> float:
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            number = float(value)
            if math.isfinite(number):
                return number
        except (OverflowError, ValueError, TypeError):
            pass
    raise Problem("invalid_input", f"Invalid fraction or reactivity ratio: {field}", [field])


def _probability(value: float, label: str) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise Problem(
            "numerical_failure",
            f"Unrepresentable sequence statistic: {label}",
            ["f1", "r1", "r2"],
        )
    return value


def _mean_run(switch: float, label: str) -> float:
    if switch <= 0.0:
        raise Problem("singular", f"Chain cannot leave {label}", ["f1", "r1", "r2"])
    try:
        value = 1.0 / switch
    except OverflowError:
        raise Problem(
            "numerical_failure", f"Unrepresentable mean {label} run length", ["f1", "r1", "r2"]
        ) from None
    if not math.isfinite(value) or value < 1.0:
        raise Problem(
            "numerical_failure", f"Unrepresentable mean {label} run length", ["f1", "r1", "r2"]
        )
    return value


def sequence_stats(f1: float, r1: float, r2: float) -> dict:
    """Return stationary binary sequence statistics at the current feed ``f1``.

    ``f1`` must be strictly between zero and one, with finite nonnegative
    reactivity ratios. Conditional addition probabilities are the terminal
    model ratios

    ``P(1|1) = r1*f1/(r1*f1 + f2)``,  ``P(2|1) = f2/(r1*f1 + f2)``,
    ``P(1|2) = f1/(f1 + r2*f2)``,  ``P(2|2) = r2*f2/(f1 + r2*f2)``.

    The stationary chain composition is the Mayo-Lewis instantaneous
    composition (also ``kinetics.instant``); dyads and triads are stationary
    Markov probabilities, not sampled strings. Mean runs are ``1/P(2|1)`` and
    ``1/P(1|2)``. Invalid or unrepresentable results raise ``domain.Problem``.
    """
    f = _number(f1, "f1")
    r = _number(r1, "r1")
    s = _number(r2, "r2")
    if not 0.0 < f < 1.0:
        raise Problem("invalid_input", "Feed fraction must be strictly between 0 and 1", ["f1"])
    if r < 0.0:
        raise Problem("invalid_input", "Reactivity ratios must be nonnegative", ["r1"])
    if s < 0.0:
        raise Problem("invalid_input", "Reactivity ratios must be nonnegative", ["r2"])

    q = 1.0 - f
    den1 = r * f + q
    den2 = f + s * q
    if not (math.isfinite(den1) and den1 > 0.0 and math.isfinite(den2) and den2 > 0.0):
        raise Problem(
            "singular", "Degenerate terminal transition probabilities", ["f1", "r1", "r2"]
        )
    p11 = r * f / den1
    p12 = q / den1
    p21 = f / den2
    p22 = s * q / den2
    _probability(p11, "P(1|1)")
    _probability(p12, "P(2|1)")
    _probability(p21, "P(1|2)")
    _probability(p22, "P(2|2)")
    if p12 <= 0.0 or p21 <= 0.0:
        raise Problem("singular", "Chain cannot switch between monomers", ["f1", "r1", "r2"])

    total = p12 + p21
    if not math.isfinite(total) or total <= 0.0:
        raise Problem("singular", "Stationary distribution is singular", ["f1", "r1", "r2"])
    pi1 = p21 / total
    pi2 = p12 / total
    F1 = instant(f, r, s)
    _probability(F1, "F1")
    _probability(pi1, "stationary M1")
    _probability(pi2, "stationary M2")

    mean1 = _mean_run(p12, "M1")
    mean2 = _mean_run(p21, "M2")
    if pi1 <= 0.0 or pi2 <= 0.0:
        raise Problem(
            "numerical_failure",
            "Stationary probabilities are not representable",
            ["f1", "r1", "r2"],
        )

    dyads = {
        "11": pi1 * p11,
        "12": pi1 * p12,
        "21": pi2 * p21,
        "22": pi2 * p22,
    }
    for key, value in dyads.items():
        _probability(value, f"dyad {key}")

    triads = {
        "111": dyads["11"] * p11,
        "112": dyads["11"] * p12,
        "121": dyads["12"] * p21,
        "122": dyads["12"] * p22,
        "211": dyads["21"] * p11,
        "212": dyads["21"] * p12,
        "221": dyads["22"] * p21,
        "222": dyads["22"] * p22,
    }
    for key, value in triads.items():
        _probability(value, f"triad {key}")
        # In a mixed feed only a forbidden self-addition can rule out a triad.
        forbidden = (r == 0 and "11" in key) or (s == 0 and "22" in key)
        if value == 0 and not forbidden:
            raise Problem(
                "numerical_failure", f"Triad {key} probability underflowed", ["f1", "r1", "r2"]
            )

    return {
        "F1": F1,
        "transition": [[p11, p12], [p21, p22]],
        "dyads": dyads,
        "triads": triads,
        "mean_run": [mean1, mean2],
    }
