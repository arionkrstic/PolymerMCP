"""Local Fisher design and a separate, review-only finite campaign."""

import json
import random
from collections.abc import Callable
from copy import deepcopy
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from fractions import Fraction as Rational
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from math import lcm
from threading import Lock
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError

from .domain import Fraction, Identifier, Observation, Problem, Record
from .kinetics import cumulative_many

_Ratio = Annotated[float, Field(ge=0)]
_Draw = Annotated[list[_Ratio], Field(min_length=2, max_length=2)]
_RANK_TOL = 1e-8


class _Point(Record):
    f0: Fraction
    X: float = Field(gt=0, lt=1)
    dF: float = Field(gt=0)


class _Design(Record):
    rows: list[Observation]
    r1: _Ratio
    r2: _Ratio
    grid: list[_Point] = Field(min_length=1)
    draws: Annotated[list[_Draw], Field(min_length=1)] | None


def _validate[T: Record](model: type[T], **fields) -> T:
    try:
        return model.model_validate(fields)
    except ValidationError as exc:
        errors = exc.errors(include_input=False)
        paths = [".".join(map(str, error["loc"])) for error in errors]
        raise Problem("invalid_input", errors[0]["msg"], paths) from exc
    except OverflowError as exc:
        raise Problem("invalid_input", "Number outside representable range") from exc


def _check_real(value, field):
    # Strict float validation can still call NumPy's lossy __float__ conversion.
    if isinstance(value, (np.generic, np.ndarray)) and value.dtype.kind not in "iuf":
        raise Problem("invalid_input", "Expected a real number", [field])


def _predictions(f, x, ratios):
    """Differentiate the whole paired vector, never crossing a zero ratio."""
    prediction = cumulative_many(f, x, *ratios)
    jac = np.zeros((len(f), 2))
    # At constant feed, differencing nearly equal predictions can manufacture
    # a second direction. Linearize df/dt = f - F_instant, t = -log(1-X):
    # the feed sensitivity has decay rate k/(1+k) and forcing along (f, f-1).
    k = (ratios[0] - 1) * f
    other = (ratios[1] - 1) * (1 - f)
    fixed = np.isclose(k, other, rtol=8 * np.finfo(float).eps, atol=0)
    # For unstable fixed points, initial roundoff can grow as fast as 1/(1-X).
    fixed &= (k >= 0) | (abs(k - other) <= _RANK_TOL * (1 - x))
    if fixed.any():
        u, conversion, a = f[fixed], x[fixed], k[fixed]
        t = -np.log1p(-conversion)
        z = -(a / (1 + a)) * t
        factor = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
        scale = u * (1 - u) / (1 + a) * (1 - conversion) * (t / conversion) * factor
        jac[fixed] = scale[:, None] * np.column_stack((u, u - 1))

    moving = ~fixed & (f > 0) & (f < 1)
    if not moving.any():
        return prediction, jac
    for axis, r in enumerate(ratios):
        h = np.cbrt(np.finfo(float).eps) * max(1, r)

        def shifted(step, axis=axis):
            pair = list(ratios)
            pair[axis] += step
            return cumulative_many(f[moving], x[moving], *pair)

        plus = shifted(h)
        if r > h:
            jac[moving, axis] = (plus - shifted(-h)) / (2 * h)
        else:
            base = prediction[moving]
            jac[moving, axis] = (4 * (plus - base) - (shifted(2 * h) - base)) / (2 * h)
    return prediction, jac


def _scores(f, x, sd, n, ratios):
    prediction, jac = _predictions(f, x, ratios)
    # Work with the weighted Jacobian, not the squared condition number of J.T @ J.
    base = jac[:n] / sd[:n, None]
    _, s, axes = np.linalg.svd(base, full_matrices=n < 2)
    if not np.isfinite(s).all():
        raise Problem("numerical_failure", "Nonfinite singular value")
    rank = int(np.count_nonzero(s > s.max(initial=0) * _RANK_TOL))
    candidates = jac[n:] @ axes.T
    if rank == 2:
        # Mean uncertainty is independent of candidate noise. Evaluate the
        # determinant lemma in log space without squaring extreme leverages.
        sigma = np.hypot.reduce(candidates / s, axis=1)
        with np.errstate(divide="ignore"):  # log(0) gives zero gain for pure feeds
            gains = np.logaddexp(0, 2 * (np.log(sigma) - np.log(sd[n:])))
        return prediction[n:], rank, np.full(len(gains), 2), gains, sigma

    # A row can recover at most one dimension. Score its new direction, not a
    # fictitious finite log gain from an arbitrary diagonal regularizer.
    candidates /= sd[n:, None]
    lengths = np.hypot.reduce(candidates, axis=1)
    novel = np.hypot.reduce(candidates[:, rank:], axis=1)
    improves = novel > _RANK_TOL * np.maximum(lengths, s.max(initial=0))
    return prediction[n:], rank, rank + improves, np.where(improves, novel, lengths), None


def information(rows: list[dict], r1: float, r2: float, grid: list[dict], draws=None) -> list[dict]:
    """Rank single additional measurements; see docs/design.md for singular/draw semantics."""
    for name, batch in (("rows", rows), ("grid", grid)):
        if not isinstance(batch, list):
            continue  # Let _Design report malformed containers.
        for i, point in enumerate(batch):
            if isinstance(point, dict):
                _check_real(point.get("dF"), f"{name}.{i}.dF")
    if isinstance(draws, np.ndarray):
        draws = draws.tolist()
    data = _validate(_Design, rows=rows, r1=r1, r2=r2, grid=grid, draws=draws)
    if any(row.dF is None for row in data.rows):
        raise Problem("invalid_input", "Every observation needs a standard uncertainty", ["dF"])
    points: list[Observation | _Point] = [*data.rows, *data.grid]
    f = np.array([p.f0 for p in points])
    x = np.array([p.X for p in points])
    sd = np.array([p.dF for p in points], dtype=float)
    args = f, x, sd, len(data.rows)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            pred, rank, after, scores, sigma = _scores(*args, (data.r1, data.r2))
            robust: list[dict | None] = [None] * len(grid)
            order = np.lexsort((-scores, -after))
            if data.draws:
                samples = [_scores(*args, pair) for pair in data.draws]
                predictions, ranks, updated, utilities, _ = zip(*samples, strict=True)
                worst_rank = np.min(updated, axis=0)
                full = min(ranks) == 2
                spread = np.std(predictions, axis=0)
                # Don't mix gains and direction lengths if only some fits are singular.
                if full:
                    worst = np.min(utilities, axis=0)
                    mean = np.mean(utilities, axis=0)
                    order = np.lexsort((-scores, -after, -mean, -worst))
                else:
                    order = np.lexsort((-scores, -after, -np.mean(updated, axis=0), -worst_rank))
                for i in range(len(grid)):
                    robust[i] = {
                        "draw_count": len(samples),
                        "singular_draws": sum(r < 2 for r in ranks),
                        "min_rank_after": int(worst_rank[i]),
                        "prediction_sd": float(spread[i]),
                        "min_logdet_gain": float(worst[i]) if full else None,
                        "mean_logdet_gain": float(mean[i]) if full else None,
                    }
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise Problem("numerical_failure", "Cannot resolve Fisher information") from exc
    return [
        {
            **data.grid[i].model_dump(),
            "prediction": float(pred[i]),
            "uncertainty": float(sigma[i]) if sigma is not None else None,
            "logdet_gain": float(scores[i]) if rank == 2 else None,
            "rank_before": rank,
            "rank_after": int(after[i]),
            "singular": rank < 2,
            "robustness": robust[i],
        }
        for i in order
    ]


_Label = Annotated[str, Field(pattern=r"\S", max_length=96)]


class _Parameter(Record):
    lower: float
    upper: float
    decimals: int = Field(ge=0, le=12)
    unit: _Label


class _Candidate(Record):
    id: Identifier
    values: dict[Identifier, float]
    cost: float = Field(ge=0)


class _Config(Record):
    campaign_id: Identifier
    candidates: list[_Candidate] = Field(min_length=1)
    parameters: dict[Identifier, _Parameter] = Field(min_length=1)
    objective: _Label
    direction: Literal["minimize", "maximize"]
    unit: _Label
    cost_unit: _Label
    seed: int = Field(ge=0)


class _Measurement(Record):
    candidate_id: Identifier
    value: float
    unit: _Label
    reviewer: Identifier
    version: int = Field(ge=0)


def _finite_space(config, feasible):
    """Validate the entire finite table after decimal quantization."""
    space = {}
    seen = set()
    for candidate in config.candidates:
        if candidate.values.keys() != config.parameters.keys():
            raise Problem("invalid_input", "Candidate must supply exactly the declared parameters")
        values = {}
        for name, p in config.parameters.items():
            try:
                step = Decimal(1).scaleb(-p.decimals)
                raw = Decimal(str(candidate.values[name]))
                value = float(raw.quantize(step, rounding=ROUND_HALF_EVEN))
            except InvalidOperation as exc:
                raise Problem("invalid_input", "Cannot round parameter", [name]) from exc
            if (
                not np.isfinite(p.upper - p.lower)
                or not p.lower < p.upper
                or not p.lower <= value <= p.upper
            ):
                raise Problem(
                    "infeasible", "Invalid bounds or rounded value outside bounds", [name]
                )
            values[name] = value
        if feasible is not None:
            decision = feasible(values.copy())
            if not isinstance(decision, (bool, np.bool_)):
                raise Problem("invalid_input", "Feasibility predicate must return a boolean")
            if not decision:
                raise Problem("infeasible", "Rounded candidate violates a constraint")
        key = tuple(values.values())
        if candidate.id in space or key in seen:
            raise Problem("duplicate", "Duplicate ID or rounded settings")
        seen.add(key)
        space[candidate.id] = candidate.model_copy(update={"values": values})
    return space


def presets() -> dict[str, dict]:
    """Report local implementations and optional distribution discovery, not validation."""
    result: dict[str, dict] = {
        name: {"available": True} for name in ("random", "maximin", "optimizer")
    }
    try:
        result["baybe"] = {"available": True, "version": version("baybe"), "validated": False}
    except PackageNotFoundError:
        result["baybe"] = {"available": False, "reason": "BayBE not installed"}
    return result


# Python, NumPy and Torch use process-wide default generators. Serialize our
# calls across campaigns; unrelated threads using those generators aren't isolated.
_BAYBE_LOCK = Lock()


def _baybe_recommend(pool, observed, response, seed):
    """Lazy CPU backend. Never construct the Cartesian product of approved levels."""
    import pandas as pd
    import torch

    with torch.random.fork_rng(devices=[]):
        from baybe.objectives import SingleTargetObjective
        from baybe.parameters import NumericalDiscreteParameter
        from baybe.recommenders import BotorchRecommender
        from baybe.searchspace import SearchSpace
        from baybe.targets import NumericalTarget

        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed)
        columns = [f"p{i}" for i in range(len(pool[0]))]
        table = pd.DataFrame(pool, columns=columns)
        measurements = pd.DataFrame(observed, columns=columns).assign(score=response)
        parameters = [
            NumericalDiscreteParameter(
                name=k, values=sorted(set(table[k]) | set(measurements[k])), tolerance=0
            )
            for k in columns
        ]
        space = SearchSpace.from_dataframe(table, parameters=parameters)
        # Older targets require a mode; newer numerical targets maximize by default.
        options = {"mode": "MAX"} if "mode" in signature(NumericalTarget).parameters else {}
        objective = SingleTargetObjective(target=NumericalTarget(name="score", **options))
        proposed = BotorchRecommender().recommend(
            batch_size=1, searchspace=space, objective=objective, measurements=measurements
        )
        if not isinstance(proposed, pd.DataFrame) or proposed.shape != (1, len(columns)):
            raise ValueError("Expected one BayBE recommendation with exactly the parameters")
        if not proposed.columns.is_unique:
            raise ValueError("Duplicate BayBE parameter")
        return list(proposed[columns].itertuples(index=False, name=None))


def _baybe(pool, observed, response, seed):
    """Require one exact match against immutable, unnormalized approved coordinates."""
    try:
        with _BAYBE_LOCK:
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                rows = _baybe_recommend(pool, observed, response, seed)
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
        (row,) = rows
        if any(type(v) not in (int, float) for v in row) or pool.count(row) != 1:
            raise ValueError("Recommendation outside the eligible table")
        return pool.index(row)
    except Exception as exc:
        # Optional native imports and backend-specific errors must fail closed.
        raise Problem("unavailable", "BayBE backend or discrete configuration unsupported") from exc


def _dist2(a, b):
    return np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)


def _optimizer(pool, observed, response):
    """Fixed RBF Gaussian process upper confidence bound on the finite pool."""

    def kernel(a, b):
        return np.exp(-_dist2(a, b) / (2 * 0.25**2))

    # Remove a common offset before scaling; subtraction is safe for like signs.
    if response.min() >= 0 or response.max() <= 0:
        response = response - response[0]
    response = response / (np.abs(response).max() or 1)
    y = response - response.mean()
    y /= y.std() or 1
    lower = np.linalg.cholesky(kernel(observed, observed) + 1e-6 * np.eye(len(y)))
    cross = np.linalg.solve(lower, kernel(observed, pool))
    mean = cross.T @ np.linalg.solve(lower, y)
    std = np.sqrt(np.maximum(0, 1 - np.sum(cross**2, axis=0)))
    # The pool is already in seeded order. A symmetric solve can differ by ulps.
    ucb = mean + 2 * std
    tied = np.isclose(ucb, ucb.max(), rtol=32 * np.finfo(float).eps, atol=0)
    return int(np.argmax(tied))


class Campaign:
    """One in-memory campaign. Share this instance between concurrent reviewers."""

    def __init__(
        self,
        campaign_id: str,
        candidates: list[dict],
        *,
        parameters: dict[str, dict],
        objective: str,
        direction: str,
        unit: str,
        cost_unit: str,
        seed: int,
        feasible: Callable[[dict[str, float]], bool] | None = None,
    ):
        self._config = _validate(
            _Config,
            campaign_id=campaign_id,
            candidates=candidates,
            parameters=parameters,
            objective=objective,
            direction=direction,
            unit=unit,
            cost_unit=cost_unit,
            seed=seed,
        )
        self._space = _finite_space(self._config, feasible)
        # Seeded priority also breaks distance and acquisition ties reproducibly.
        self._ids = sorted(self._space)
        np.random.default_rng(seed).shuffle(self._ids)
        self._version = 0
        self._pending: dict[str, dict] = {}
        self._completed: dict[str, dict] = {}
        self._offers: dict[str, dict] = {}
        self._lock = Lock()

    def snapshot(self) -> dict:
        with self._lock:
            return deepcopy(
                {
                    "campaign_id": self._config.campaign_id,
                    "version": self._version,
                    "pending": list(self._pending.values()),
                    "completed": list(self._completed.values()),
                }
            )

    def _matrix(self, ids):
        return np.array(
            [
                [
                    (self._space[i].values[k] - p.lower) / (p.upper - p.lower)
                    for k, p in self._config.parameters.items()
                ]
                for i in ids
            ]
        )

    @cached_property
    def _lattice(self):
        # Maximin only compares distances. Clear the common denominators of
        # normalized decimal coordinates so ties are exact, even far from lower.
        widths = {
            k: Rational(str(p.upper)) - Rational(str(p.lower))
            for k, p in self._config.parameters.items()
        }
        coords = {
            i: [Rational(str(c.values[k])) / w for k, w in widths.items()]
            for i, c in self._space.items()
        }
        scale = lcm(*(v.denominator for row in coords.values() for v in row))
        return {i: [int(v * scale) for v in row] for i, row in coords.items()}

    def _select(self, preset):
        free = [i for i in self._ids if i not in self._pending and i not in self._completed]
        if not free:
            raise Problem("exhausted", "Campaign exhausted")
        used = [*self._completed, *self._pending]
        if preset == "baybe":
            if not presets()["baybe"]["available"] or len(self._completed) < 2:
                raise Problem("unavailable", "BayBE requires installation and two measurements")
        elif preset not in ("random", "maximin", "optimizer"):
            raise Problem("unavailable", "Unknown preset")
        if preset == "random" or not used:
            return free[0]
        if preset == "maximin" or (preset == "optimizer" and len(self._completed) < 3):
            coords = self._lattice

            def distance(i):
                return min(
                    sum((x - y) ** 2 for x, y in zip(coords[i], coords[j], strict=True))
                    for j in used
                )

            return max(free, key=distance)
        response = np.array([m["value"] for m in self._completed.values()])
        if self._config.direction == "minimize":
            response = -response
        if preset == "baybe":
            # A dimension fixed across the pool and measurements is not a valid
            # discrete parameter. Keep original units: normalizing by the configured
            # range can collapse distinct rounded points to the same float.
            active = [*free, *self._completed]
            keys = [
                k
                for k in self._config.parameters
                if len({self._space[i].values[k] for i in active}) > 1
            ]

            def points(ids):
                return tuple(tuple(self._space[i].values[k] for k in keys) for i in ids)

            sequence = np.random.SeedSequence(self._config.seed, spawn_key=(self._version,))
            seed = int(sequence.generate_state(1)[0])
            return free[_baybe(points(free), points(self._completed), response, seed)]
        return free[_optimizer(self._matrix(free), self._matrix(self._completed), response)]

    def ask(self, preset: str = "maximin") -> dict:
        """Review only. No reservation, measurement or execution."""
        with self._lock:
            if not isinstance(preset, str):
                raise Problem("invalid_input", "Expected a preset name")
            if preset not in self._offers:
                c = self._space[self._select(preset)]
                cfg = self._config
                self._offers[preset] = {
                    "campaign_id": cfg.campaign_id,
                    "version": self._version,
                    "candidate_id": c.id,
                    "values": c.values,
                    "units": {k: p.unit for k, p in cfg.parameters.items()},
                    "cost": c.cost,
                    "cost_unit": cfg.cost_unit,
                    "objective": cfg.objective,
                    "unit": cfg.unit,
                    "direction": cfg.direction,
                    "preset": preset,
                    "seed": cfg.seed,
                    "review_only": True,
                }
            return deepcopy(self._offers[preset])

    def _check_version(self, version):
        if type(version) is not int or version != self._version:
            raise Problem("stale", "Review the current campaign version", ["version"])

    def _advance(self):
        self._offers.clear()
        self._version += 1
        return self._version

    def reserve(self, proposal: dict) -> int:
        """Atomically accept one unmodified outstanding proposal; return new version."""
        with self._lock:
            if not isinstance(proposal, dict):
                raise Problem("invalid_input", "Expected a review proposal")
            self._check_version(proposal.get("version"))
            key, preset = proposal.get("candidate_id"), proposal.get("preset")
            if not isinstance(key, str) or not isinstance(preset, str):
                raise Problem("invalid_input", "Expected a candidate ID and preset")
            if key in self._pending or key in self._completed:
                raise Problem("duplicate", "Candidate already reserved or completed")
            offer = self._offers.get(preset)
            # Dict equality conflates booleans and numbers; JSON stringifies integer keys.
            # Require both comparisons to match the reviewed offer.
            try:
                reviewed = json.dumps(proposal, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise Problem("invalid_input", "Expected a JSON proposal") from exc
            if offer is None or reviewed != json.dumps(offer, sort_keys=True) or proposal != offer:
                raise Problem("invalid_input", "Not a current review proposal")
            self._pending[offer["candidate_id"]] = offer | {"review_only": False}
            return self._advance()

    def tell(
        self, candidate_id: str, value: float, *, unit: str, reviewer: str, version: int
    ) -> int:
        """Record a human-supplied measurement against a pending reservation."""
        _check_real(value, "value")
        m = _validate(
            _Measurement,
            candidate_id=candidate_id,
            value=value,
            unit=unit,
            reviewer=reviewer,
            version=version,
        )
        with self._lock:
            self._check_version(m.version)
            if m.unit != self._config.unit or m.candidate_id not in self._pending:
                raise Problem("invalid_input", "Expected a pending ID and matching objective unit")
            current = self._advance()
            self._completed[m.candidate_id] = {
                **self._pending.pop(m.candidate_id),
                "value": m.value,
                "reviewer": m.reviewer,
                "completed_version": current,
            }
            return current
