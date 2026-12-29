"""Review only approved initial feeds for a cumulative binary composition target."""

import math
from collections import Counter
from numbers import Real

from . import kinetics
from .domain import Problem

_MAX_FEEDS = 1000
_MAX_DRAWS = 5000
_MAX_EVALUATIONS = 100_000
_MIN_REVIEW_DRAWS = 100
_PREDICTION_ERRORS = {"exhausted", "singular", "numerical_failure"}


def _number(value: object, field: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
            if field == "draws":
                if math.isfinite(number) and (number > 0 or value == 0):
                    return number
            elif 0 < number < 1:
                return number
        except OverflowError:
            pass
    expected = "nonnegative finite ratios" if field == "draws" else "fractions in (0, 1)"
    raise Problem("invalid_input", f"Expected {expected}", [field])


def _predict(feeds: list[float], x: float, pair: tuple[float, float]) -> list[float | str]:
    """Use the same batch solver pointwise if one feed invalidates a vector call."""
    try:
        values = kinetics.cumulative_many(feeds, [x] * len(feeds), *pair)
    except Problem as exc:
        reason = exc.detail["code"]
        if reason not in _PREDICTION_ERRORS:
            raise
    except ArithmeticError:
        reason = "numerical_failure"
    else:
        return [float(v) if 0 <= v <= 1 else "numerical_failure" for v in values]
    if len(feeds) == 1:
        return [reason]
    return [_predict([f], x, pair)[0] for f in feeds]


def _summarize(
    f0: float, samples: list[float | str], target: float, tolerance: float
) -> tuple[dict, tuple[int, int]]:
    values = [v for v in samples if isinstance(v, float)]
    failures = Counter(v for v in samples if isinstance(v, str))
    deviations = [abs(v - target) for v in values]
    hits = sum(d <= tolerance for d in deviations)
    # Only the review decision varies hits in the band around the literal cutoff.
    certain = sum(d < tolerance - kinetics.BALANCE_TOL for d in deviations)
    possible = sum(d <= tolerance + kinetics.BALANCE_TOL for d in deviations)
    n = len(samples)
    failed = n - len(values)
    summary = {
        "f0": f0,
        "valid_draws": len(values),
        "failed_draws": failed,
        "failures": dict(sorted(failures.items())),
        "in_tolerance": hits,
        # Do not condition a score on the solver succeeding at this particular feed.
        "fraction_in_tolerance": hits / n if n and not failed else None,
        "fraction_bounds": [hits / n, (hits + failed) / n] if n else None,
        "mean_abs_deviation": math.fsum(deviations) / len(values) if values else None,
        "max_abs_deviation": max(deviations, default=None),
        "composition_range": [min(values), max(values)] if values else None,
    }
    return summary, (certain, possible)


def _abstentions(
    ranked: list[dict], n: int, distinct: int, bounds: dict[float, tuple[int, int]]
) -> list[str]:
    if not n:
        return ["no_draws"]
    reasons = []
    if n < _MIN_REVIEW_DRAWS:
        reasons.append("few_bootstrap_draws")
    if distinct == 1:
        reasons.append("collapsed_draws")
    best = ranked[0]
    if best["failed_draws"]:
        return [*reasons, "no_complete_feed"]
    if not best["in_tolerance"]:
        reasons.append("no_complete_match")
    elif 2 * best["in_tolerance"] < n:
        reasons.append("weak_support")
    certain, possible = bounds[best["f0"]]
    if 2 * certain < n <= 2 * possible:
        reasons.append("ambiguous_support")
    low, high = best["composition_range"]
    if distinct > 1 and high - low <= kinetics.BALANCE_TOL:
        reasons.append("negligible_spread")
    # A lower-ranked feed can have more possible hits than the runner-up.
    for other in ranked[1:]:
        if other["failed_draws"]:
            break
        gap = other["mean_abs_deviation"] - best["mean_abs_deviation"]
        if other["in_tolerance"] == best["in_tolerance"] and gap <= kinetics.BALANCE_TOL:
            reasons.append("tied_feeds")
            break
        rival_max = bounds[other["f0"]][1]
        if rival_max > certain or (rival_max == certain and gap <= kinetics.BALANCE_TOL):
            reasons.append("ambiguous_winner")
            break
    return reasons


def rank_feeds(
    feeds: list[float],
    conversion: float,
    target: float,
    tolerance: float,
    draws: list[list[float]] | list[tuple[float, float]],
) -> dict:
    """Rank a finite grid by hits then mean absolute cumulative M1 deviation.

    Pass accepted paired [r1, r2] bootstrap draws in monomer order. Fractions
    are molar, not percentages. See docs/recipe.md for review and abstention rules.
    """
    if not isinstance(feeds, list) or not 1 <= len(feeds) <= _MAX_FEEDS:
        raise Problem("invalid_input", f"Expected 1 to {_MAX_FEEDS} approved feeds", ["feeds"])
    if not isinstance(draws, list) or len(draws) > _MAX_DRAWS:
        raise Problem("invalid_input", f"Expected at most {_MAX_DRAWS} paired draws", ["draws"])
    if len(feeds) * len(draws) > _MAX_EVALUATIONS:
        raise Problem("invalid_input", "Feed and draw work limit exceeded", ["feeds", "draws"])
    x = _number(conversion, "conversion")
    target = _number(target, "target")
    tolerance = _number(tolerance, "tolerance")
    grid = sorted({_number(f, "feeds") for f in feeds})
    pairs: Counter[tuple[float, float]] = Counter()
    for pair in draws:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise Problem("invalid_input", "Expected paired [r1, r2] draws", ["draws"])
        pairs[_number(pair[0], "draws"), _number(pair[1], "draws")] += 1

    # Deduplicate the computation, never the bootstrap weights.
    samples: list[list[float | str]] = [[] for _ in grid]
    for ratios, count in pairs.items():
        for column, prediction in zip(samples, _predict(grid, x, ratios), strict=True):
            column.extend([prediction] * count)
    ranked = []
    bounds: dict[float, tuple[int, int]] = {}
    for f, column in zip(grid, samples, strict=True):
        summary, bounds[f] = _summarize(f, column, target, tolerance)
        ranked.append(summary)
    ranked.sort(
        key=lambda r: (r["failed_draws"], -r["in_tolerance"], r["mean_abs_deviation"], r["f0"])
    )
    reasons = _abstentions(ranked, len(draws), len(pairs), bounds)
    return {
        "status": "abstain" if reasons else "review",
        "review_feed": None if reasons else ranked[0]["f0"],
        "abstentions": reasons,
        "conversion": x,
        "target": target,
        "tolerance": tolerance,
        "draw_count": len(draws),
        "distinct_draw_count": len(pairs),
        "ranked": ranked,
        "limits": {
            "max_feeds": _MAX_FEEDS,
            "max_draws": _MAX_DRAWS,
            "max_feed_draw_pairs": _MAX_EVALUATIONS,
            "min_review_draws": _MIN_REVIEW_DRAWS,
        },
        "units": {
            "f0": "initial M1 mole fraction",
            "conversion": "total molar conversion fraction",
            "composition": "cumulative M1 mole fraction in polymer",
            "tolerance_and_deviations": "absolute mole fraction",
            "ratios": "dimensionless",
        },
        "evidence": "Closed binary terminal model evaluated on supplied paired bootstrap draws.",
        "limitations": [
            "Finite-draw fractions are not calibrated success probabilities.",
            "Fixed feed and conversion; no measurement noise or model error included.",
            "Approved grid only; fit applicability and experimental feasibility are not verified.",
        ],
    }
