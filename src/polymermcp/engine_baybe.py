"""Stateless, review-only BayBE recommendation adapter over finite candidates."""

import importlib.metadata
import math

import numpy as np
from pydantic import Field

from . import design
from .domain import Identifier, Problem, Record

MAX_CANDIDATES = 128
MAX_DIMENSIONS = 8
_BAYBE_VERSION = "0.16.0"
_MAX_JSON_DEPTH = 8
_REQUEST_KEYS = frozenset(
    {
        "campaign_id",
        "seed",
        "objective",
        "unit",
        "cost_unit",
        "direction",
        "parameters",
        "candidates",
        "measurements",
        "pending",
    }
)


class _Observed(Record):
    candidate_id: Identifier
    value: float
    unit: design._Label


class _Request(design._Config):
    candidates: list[design._Candidate] = Field(min_length=1, max_length=MAX_CANDIDATES)
    parameters: dict[Identifier, design._Parameter] = Field(min_length=1, max_length=MAX_DIMENSIONS)
    measurements: list[_Observed] = Field(max_length=MAX_CANDIDATES)
    pending: list[Identifier] = Field(max_length=MAX_CANDIDATES)


def example() -> dict:
    """Return a synthetic, review-only request payload for the BayBE adapter."""
    return {
        "campaign_id": "synthetic_baybe_example",
        "seed": 17,
        "objective": "synthetic_response",
        "unit": "score",
        "cost_unit": "credits",
        "direction": "maximize",
        "parameters": {
            "x": {"lower": 0.0, "upper": 1.0, "decimals": 1, "unit": "fraction"},
            "y": {"lower": 0.0, "upper": 1.0, "decimals": 1, "unit": "fraction"},
        },
        "candidates": [
            {"id": "c1", "values": {"x": 0.0, "y": 0.0}, "cost": 1.0},
            {"id": "c2", "values": {"x": 1.0, "y": 1.0}, "cost": 1.0},
            {"id": "c3", "values": {"x": 0.0, "y": 1.0}, "cost": 1.0},
            {"id": "c4", "values": {"x": 1.0, "y": 0.0}, "cost": 1.0},
            {"id": "c5", "values": {"x": 0.5, "y": 0.5}, "cost": 1.0},
            {"id": "c6", "values": {"x": 0.2, "y": 0.8}, "cost": 1.0},
        ],
        "measurements": [
            {"candidate_id": "c1", "value": 0.2, "unit": "score"},
            {"candidate_id": "c2", "value": 0.8, "unit": "score"},
        ],
        "pending": ["c3"],
    }


def _check_json(value: object, path: str = "", depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise Problem("invalid_input", "Payload nesting is too deep", [path] if path else None)
    fields = [path] if path else None
    if isinstance(value, dict):
        if type(value) is not dict:
            raise Problem("invalid_input", "Expected a plain JSON object", fields)
        for key, item in value.items():
            if type(key) is not str:
                raise Problem("invalid_input", "Expected string JSON object keys", fields)
            _check_json(item, f"{path}.{key}" if path else key, depth + 1)
    elif isinstance(value, list):
        if type(value) is not list:
            raise Problem("invalid_input", "Expected a plain JSON list", fields)
        for index, item in enumerate(value):
            _check_json(item, f"{path}.{index}" if path else str(index), depth + 1)
    elif isinstance(value, float):
        if type(value) is not float or not math.isfinite(value):
            raise Problem("invalid_input", "Expected a finite JSON number", fields)
    elif type(value) not in (str, int, bool) and value is not None:
        raise Problem("invalid_input", "Expected strict JSON values", fields)


def _require_baybe() -> str:
    try:
        installed = importlib.metadata.version("baybe")
    except importlib.metadata.PackageNotFoundError as exc:
        raise Problem("unavailable", f"BayBE {_BAYBE_VERSION} is not installed") from exc
    except Exception as exc:
        raise Problem("unavailable", f"Cannot verify BayBE {_BAYBE_VERSION} metadata") from exc
    if type(installed) is not str or installed != _BAYBE_VERSION:
        raise Problem("unavailable", f"Expected BayBE {_BAYBE_VERSION}, found {installed}")
    return installed


def run(payload: dict) -> dict:
    """Return one stateless, review-only BayBE candidate suggestion without reserving it."""
    if type(payload) is not dict:
        raise Problem("invalid_input", "Expected a JSON object payload")
    extra = payload.keys() - _REQUEST_KEYS
    if extra:
        raise Problem("invalid_input", "Unexpected payload fields", sorted(map(str, extra)))
    missing = _REQUEST_KEYS - payload.keys()
    if missing:
        raise Problem("invalid_input", "Missing required payload fields", sorted(missing))

    raw_candidates = payload["candidates"]
    if type(raw_candidates) is list and len(raw_candidates) > MAX_CANDIDATES:
        raise Problem(
            "invalid_input", f"At most {MAX_CANDIDATES} candidates are supported", ["candidates"]
        )
    raw_parameters = payload["parameters"]
    if type(raw_parameters) is dict and len(raw_parameters) > MAX_DIMENSIONS:
        raise Problem(
            "invalid_input", f"At most {MAX_DIMENSIONS} parameters are supported", ["parameters"]
        )
    raw_measurements = payload["measurements"]
    if type(raw_measurements) is list and len(raw_measurements) > MAX_CANDIDATES:
        raise Problem(
            "invalid_input",
            f"At most {MAX_CANDIDATES} measurements are supported",
            ["measurements"],
        )
    raw_pending = payload["pending"]
    if type(raw_pending) is list and len(raw_pending) > MAX_CANDIDATES:
        raise Problem(
            "invalid_input",
            f"At most {MAX_CANDIDATES} pending IDs are supported",
            ["pending"],
        )

    _check_json(payload)
    request = design._validate(_Request, **payload)
    space = design._finite_space(request, None)

    measured: dict[str, float] = {}
    for index, item in enumerate(request.measurements):
        if item.candidate_id not in space:
            raise Problem(
                "invalid_input",
                "Unknown measured candidate ID",
                [f"measurements.{index}.candidate_id"],
            )
        if item.unit != request.unit:
            raise Problem(
                "invalid_input",
                "Measurement unit must match objective unit",
                [f"measurements.{index}.unit"],
            )
        if item.candidate_id in measured:
            raise Problem(
                "duplicate",
                "Duplicate or conflicting measurement candidate ID",
                [f"measurements.{index}.candidate_id"],
            )
        measured[item.candidate_id] = item.value

    pending: set[str] = set()
    for index, candidate_id in enumerate(request.pending):
        if candidate_id not in space:
            raise Problem(
                "invalid_input",
                "Unknown pending candidate ID",
                [f"pending.{index}"],
            )
        if candidate_id in pending:
            raise Problem(
                "duplicate",
                "Duplicate pending candidate ID",
                [f"pending.{index}"],
            )
        if candidate_id in measured:
            raise Problem(
                "duplicate",
                "Candidate ID cannot be both measured and pending",
                [f"pending.{index}"],
            )
        pending.add(candidate_id)

    ids = sorted(space)
    np.random.default_rng(request.seed).shuffle(ids)
    free = [
        candidate_id
        for candidate_id in ids
        if candidate_id not in pending and candidate_id not in measured
    ]
    if not free:
        raise Problem("exhausted", "No eligible candidates remain")
    if len(measured) < 2:
        raise Problem("unavailable", "BayBE requires at least two measurements", ["measurements"])

    baybe_version = _require_baybe()

    observed_ids = list(measured)
    response = np.array([measured[candidate_id] for candidate_id in observed_ids], dtype=float)
    if not np.isfinite(response).all():
        raise Problem("invalid_input", "Measurements must be finite", ["measurements"])
    if request.direction == "minimize":
        response = -response

    active = [*free, *observed_ids]
    keys = [
        name for name in request.parameters if len({space[cid].values[name] for cid in active}) > 1
    ]

    def points(selected: list[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(space[cid].values[name] for name in keys) for cid in selected)

    sequence = np.random.SeedSequence(request.seed, spawn_key=(0,))
    baybe_seed = int(sequence.generate_state(1)[0])
    try:
        index = design._baybe(points(free), points(observed_ids), response, baybe_seed)
    except Problem:
        raise
    except Exception as exc:
        raise Problem("unavailable", "BayBE backend failed") from exc
    if type(index) is not int or not 0 <= index < len(free):
        raise Problem("unavailable", "BayBE returned an invalid candidate index")

    chosen = space[free[index]]
    return {
        "campaign_id": request.campaign_id,
        "candidate_id": chosen.id,
        "values": dict(chosen.values),
        "units": {name: param.unit for name, param in request.parameters.items()},
        "cost": chosen.cost,
        "cost_unit": request.cost_unit,
        "objective": request.objective,
        "unit": request.unit,
        "direction": request.direction,
        "preset": "baybe",
        "backend": "baybe",
        "backend_version": baybe_version,
        "seed": request.seed,
        "review_only": True,
    }
