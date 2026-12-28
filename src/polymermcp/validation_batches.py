"""Leave one initial feed out at a time in a caller-supplied kinetic table."""

from collections import Counter
from decimal import Decimal
from itertools import pairwise
from statistics import fmean
from typing import Literal

import numpy as np
from pydantic import Field, ValidationError
from scipy.special import ndtr

from . import inference, kinetics
from .domain import Observation, Pair, Problem, Record
from .uncertainty import fit_warnings

_MIN_PREDICTIVE_DRAWS = 100
_PREDICTION_ERRORS = {"singular", "exhausted", "numerical_failure"}


class _Table(Record):
    format: Literal["iupac_v1"]
    pair: Pair
    conditions: str = Field(pattern=r"\S")
    standard: bool
    rows: list[Observation] = Field(min_length=1)


class _Request(Record):
    table: _Table
    evidence: Literal["synthetic", "simulated", "measured"]
    measurement_error: Literal["independent_normal"] | None
    weighting: Literal["uniform", "inverse_variance"]
    bootstrap: int = Field(ge=0, le=5000)
    seed: int = Field(ge=0, le=2147483647)


def _levels(rows: list[Observation]) -> dict[float, set[str]]:
    # Take the transitive closure of adjacent near-ties: no pair within 1e-12
    # can straddle a split, even when a chain spans more than that tolerance.
    levels: dict[float, set[str]] = {}
    groups: dict[str, float] = {}
    runs: dict[str, tuple[str, float]] = {}
    aliquots: set[tuple[str, float]] = set()
    previous = Decimal(-1)
    level = -1.0
    for row in sorted(rows, key=lambda r: r.f0):
        # Compare round-trip decimals: binary subtraction can widen an exact tie.
        feed = Decimal(str(row.f0))
        if feed - previous > Decimal("1e-12"):
            level = row.f0
            levels[level] = set()
        previous = feed
        key = (row.group, row.f0)
        if runs.setdefault(row.run_id, key) != key:
            raise Problem("invalid_input", "Group or initial feed changed within a run")
        aliquot = (row.run_id, row.X)
        if aliquot in aliquots:
            raise Problem("invalid_input", "Ambiguous duplicate aliquot", ["run_id", "X"])
        aliquots.add(aliquot)
        if groups.setdefault(row.group, level) != level:
            raise Problem("invalid_input", "Independent group spans feed levels", ["group"])
        levels[level].add(row.group)
    return levels


def _consumption_warnings(rows: list[Observation]) -> list[dict]:
    ordered = sorted(enumerate(rows, 1), key=lambda item: (item[1].run_id, item[1].X))
    warnings = []
    for (i, a), (j, b) in pairwise(ordered):
        if a.run_id != b.run_id:
            continue
        if a.X * a.F > b.X * b.F + 1e-12:
            component = "M1"
        elif a.X * (1 - a.F) > b.X * (1 - b.F) + 1e-12:
            component = "M2"
        else:
            continue
        warnings.append(
            {
                "code": "non_monotone_cumulative_consumption",
                "run_id": a.run_id,
                "rows": [i, j],
                "component": component,
                "message": (
                    f"Apparent cumulative {component} consumption decreases as X increases. "
                    "Check aliquot labels, X, cumulative F and measurement uncertainty."
                ),
            }
        )
    return warnings


def _metrics(points: list[dict]) -> dict:
    def inclusion(key: str) -> dict:
        flags = [p[key] for p in points if p[key] is not None]
        hits = sum(flags)
        n = len(flags)
        return {"hits": hits, "denominator": n, "fraction": hits / n if n else None}

    return {
        "scored_rows": len(points),
        "mae": fmean(abs(p["error"]) for p in points) if points else None,
        "bias": fmean(p["error"] for p in points) if points else None,
        "baseline_mae": fmean(abs(p["baseline_error"]) for p in points) if points else None,
        "baseline_bias": fmean(p["baseline_error"] for p in points) if points else None,
        "mean_interval_inclusion_95": inclusion("mean_included"),
        "prediction_coverage_95": inclusion("prediction_covered"),
    }


def _intervals(fold: dict, draws: list, request: _Request) -> None:
    points = fold["points"]
    f, x = [p["f0"] for p in points], [p["X"] for p in points]
    samples = []
    for pair in draws:
        try:
            samples.append(kinetics.cumulative_many(f, x, *pair))
        except Problem as exc:
            if exc.detail["code"] not in _PREDICTION_ERRORS:
                raise
    fold["bootstrap_predicted"] = len(samples)
    fold["bootstrap_prediction_failures"] = len(draws) - len(samples)
    # Never select draws on their ability to extrapolate to this feed.
    if len(samples) != len(draws) or len(samples) < 2:
        reason = "failed_draw_prediction" if len(samples) != len(draws) else "insufficient_draws"
        fold["mean_abstention"] = fold["prediction_abstention"] = reason
        return
    bounds = np.percentile(samples, [2.5, 97.5], axis=0).T
    if np.any(bounds[:, 1] - bounds[:, 0] <= 1e-12):
        fold["mean_abstention"] = fold["prediction_abstention"] = "negligible_spread"
        return
    for point, interval in zip(points, bounds.tolist(), strict=True):
        point["mean_interval_95"] = interval
        point["mean_included"] = interval[0] <= point["F"] <= interval[1]
    if request.measurement_error is None:
        fold["prediction_abstention"] = "no_measurement_error_model"
    elif not request.table.standard or any(p["dF"] is None for p in points):
        fold["prediction_abstention"] = "missing_standard_uncertainty"
    elif len(samples) < _MIN_PREDICTIVE_DRAWS or 2 * len(samples) < request.bootstrap:
        fold["prediction_abstention"] = "insufficient_draws"
    else:
        # Evaluate central 95% membership directly via the Gaussian mixture CDF.
        # This integrates measurement noise exactly, without a second Monte Carlo.
        observed = np.array([p["F"] for p in points])
        sigma = np.array([p["dF"] for p in points])
        with np.errstate(over="ignore"):
            cdf = ndtr((observed - np.asarray(samples)) / sigma).mean(axis=0)
        for point, probability in zip(points, cdf.tolist(), strict=True):
            point["prediction_covered"] = 0.025 <= probability <= 0.975


def _bootstrap_attempts(fit: dict, train: list[dict], requested: int) -> int | None:
    # Mirror inference.fit's resampling gate. Even an inconclusive fit can run
    # the full loop and reject every draw; status alone cannot distinguish this.
    if not requested or fit["status"] == "nonconverged":
        return 0
    if fit["draws"] or fit["status"] == "ok":
        return requested
    if len({r["group"] for r in train if 0 < r["f0"] < 1}) < 2:
        return 0
    rank = fit["diagnostics"].get("rank")
    if rank is None:
        return None
    return requested if rank == 2 else 0


def _fold(request: _Request, level: float, groups: set[str], seed: int) -> dict:
    rows = request.table.rows
    test = [r for r in rows if r.group in groups]
    train = [r.model_dump() for r in rows if r.group not in groups]
    if not request.table.standard:
        for training_row in train:
            training_row["dF"] = None
    fold: dict = {
        "f0": level,
        "test_groups": sorted(groups),
        "train_groups": len({r["group"] for r in train}),
        "train_rows": len(train),
        "test_rows": len(test),
        "seed": seed,
        "status": "inconclusive",
        "reason": None,
        "warnings": [],
        "points": [],
        "bootstrap_attempted": 0,
        "bootstrap_accepted": 0,
        "bootstrap_predicted": 0,
        "bootstrap_prediction_failures": 0,
        "mean_abstention": "inconclusive_fold",
        "prediction_abstention": "inconclusive_fold",
    }
    if not train:
        fold["reason"] = "no_training_feeds"
        return fold
    # An interrupted fit may not return enough information to count attempts.
    fold["bootstrap_attempted"] = None if request.bootstrap else 0
    try:
        fit = inference.fit(
            train, weighting=request.weighting, bootstrap=request.bootstrap, seed=seed
        )
        fold.update(
            warnings=fit_warnings(fit),
            bootstrap_attempted=_bootstrap_attempts(fit, train, request.bootstrap),
            bootstrap_accepted=len(fit["draws"]),
        )
        if fit["status"] != "ok":
            fold["reason"] = fit["status"]
            return fold
        predicted = kinetics.cumulative_many(
            [r.f0 for r in test], [r.X for r in test], fit["r1"], fit["r2"]
        )
    except Problem as exc:
        code = exc.detail["code"]
        if code not in _PREDICTION_ERRORS:
            raise
        fold["reason"] = code
        return fold
    fold.update(
        status="ok", r1=fit["r1"], r2=fit["r2"], mean_abstention=None, prediction_abstention=None
    )
    for row, y in zip(test, predicted.tolist(), strict=True):
        fold["points"].append(
            dict(
                row.model_dump(),
                predicted=y,
                baseline=row.f0,
                error=y - row.F,
                baseline_error=row.f0 - row.F,
                mean_interval_95=None,
                mean_included=None,
                prediction_covered=None,
            )
        )
    _intervals(fold, fit["draws"], request)
    return fold


def evaluate_batches(
    table: dict,
    *,
    evidence: str,
    weighting: str = "uniform",
    bootstrap: int = 20,
    seed: int = 1,
    measurement_error: str | None = None,
) -> dict:
    """Evaluate a validated parse_csv(..., 'iupac_v1') table without project I/O.

    Declare evidence as synthetic, simulated or measured. The caller is responsible
    for provenance, independence, ordered pair and matched experimental conditions.
    Each fold excludes all groups at one feed (adjacent gaps <= 1e-12 coalesced).
    Aggregate metrics pool scored aliquots, not folds. Inconclusive folds contribute
    neither model nor baseline errors. Seeds increase in ascending feed order.
    Consumption warnings cite one-based input rows in increasing conversion order;
    they do not exclude observations. Unknown bootstrap attempts are counted
    separately from skipped and rejected draws.

    Opt in with measurement_error='independent_normal' only for independent, unbiased
    additive Gaussian F errors with known standard dF. No process variability or
    uncertainty in f0 or X is modeled. Prediction requires >=100 accepted draws,
    at least half requested, noncollapsed spread and no held-out prediction failures.
    """
    try:
        request = _Request.model_validate(
            {
                "table": table,
                "evidence": evidence,
                "weighting": weighting,
                "bootstrap": bootstrap,
                "seed": seed,
                "measurement_error": measurement_error,
            }
        )
    except (ValidationError, OverflowError) as exc:
        raise Problem("invalid_input", "Invalid table, evidence or evaluation options") from exc
    data = request.table
    if request.weighting == "inverse_variance" and (
        not data.standard or any(r.dF is None for r in data.rows)
    ):
        raise Problem("invalid_input", "Inverse variance requires standard dF for every row")
    levels = _levels(data.rows)
    if len(data.rows) * len(levels) * max(1, request.bootstrap) > 500_000:
        raise Problem("invalid_input", "Exceeded 500000 row-resamples across feed folds")

    folds = [_fold(request, f, g, request.seed + i) for i, (f, g) in enumerate(levels.items())]
    for fold in folds:
        fold["metrics"] = _metrics(fold["points"])
    points = [p for fold in folds for p in fold["points"]]
    failures = Counter(f["reason"] for f in folds if f["status"] != "ok")
    known = [f for f in folds if f["bootstrap_attempted"] is not None]
    attempted = sum(f["bootstrap_attempted"] for f in known)
    accepted = sum(f["bootstrap_accepted"] for f in known)
    return {
        "evidence": request.evidence,
        "experimental_pass": False,
        "status": "inconclusive" if failures else "ok",
        "pair": data.pair.model_dump(),
        "conditions": data.conditions,
        "standard": data.standard,
        "measurement_error": request.measurement_error,
        "weighting": request.weighting,
        "units": "mole fraction",
        "bootstrap_requested_per_fold": request.bootstrap,
        "min_predictive_draws": _MIN_PREDICTIVE_DRAWS,
        "warnings": _consumption_warnings(data.rows),
        "counts": {
            "rows": len(data.rows),
            "folds": len(folds),
            "inconclusive_folds": failures.total(),
            "failures_by_reason": dict(failures),
            "unscored_rows": len(data.rows) - len(points),
            "bootstrap_attempted": attempted,
            "bootstrap_accepted": accepted,
            "bootstrap_not_accepted": attempted - accepted,
            "bootstrap_not_attempted": request.bootstrap * len(known) - attempted,
            "bootstrap_attempts_unknown": request.bootstrap * (len(folds) - len(known)),
            "bootstrap_prediction_failures": sum(f["bootstrap_prediction_failures"] for f in folds),
        },
        "metrics": _metrics(points),
        "folds": folds,
        "limitations": [
            "Caller-declared evidence and independence; no experimental pass/fail test.",
            "Errors are prediction minus observed F. Each scored aliquot counts equally.",
            "Observed F inside a group-bootstrap mean interval is not prediction coverage.",
            "Pointwise only, conditional on known f0 and X. Few groups or draws limit precision.",
            "Prediction assumes independent normal errors with standard dF, no process variation.",
        ],
    }
