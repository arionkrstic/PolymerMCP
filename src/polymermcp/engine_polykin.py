"""PolyKin 0.8.0 numerical comparison adapter for binary copolymerization drift.

Numerical comparison only; this is not experimental validation.
"""

import importlib
import importlib.metadata
import math
from numbers import Real
from typing import Any

import numpy as np

from . import kinetics
from .domain import Problem

POLYKIN_VERSION = "0.8.0"
TOLERANCE = 1e-6
ATOL = 1e-12
RTOL = 1e-10
METHOD = "RK45"
FIELDS = ("f1", "F1", "F1_cumulative")
PAYLOAD_FIELDS = ("f0", "r1", "r2", "X")


def _number(value: object, field: str, low: float, high: float, *, strict: bool = False) -> float:
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            result = float(value)
        except (OverflowError, ValueError, TypeError):
            pass
        else:
            inside = low < result < high if strict else low <= result <= high
            if math.isfinite(result) and inside:
                return result
    bounds = f"({low:g}, {high:g})" if strict else f"[{low:g}, {high:g}]"
    raise Problem("invalid_input", f"Expected a finite number in {bounds} for {field}", [field])


def _validate(payload: object) -> tuple[float, float, float, list[float]]:
    if not isinstance(payload, dict):
        raise Problem(
            "invalid_input",
            "Expected a JSON object with exactly f0, r1, r2 and X",
            list(PAYLOAD_FIELDS),
        )
    expected = set(PAYLOAD_FIELDS)
    keys = set(payload)
    if keys != expected:
        missing = [key for key in PAYLOAD_FIELDS if key not in payload]
        extra = sorted(str(key) for key in keys - expected)
        raise Problem(
            "invalid_input",
            "Expected exactly the keys f0, r1, r2 and X",
            missing + extra or list(PAYLOAD_FIELDS),
        )
    f0 = _number(payload["f0"], "f0", 0.0, 1.0, strict=True)
    r1 = _number(payload["r1"], "r1", 0.01, 100.0)
    r2 = _number(payload["r2"], "r2", 0.01, 100.0)
    raw_x = payload["X"]
    if not isinstance(raw_x, list) or not 1 <= len(raw_x) <= 100:
        raise Problem("invalid_input", "Expected 1 to 100 conversions in a list for X", ["X"])
    conversions = [_number(x, "X", 1e-4, 0.95) for x in raw_x]
    return f0, r1, r2, conversions


def _require_polykin() -> tuple[Any, Any]:
    try:
        installed = importlib.metadata.version("polykin")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    except Exception as exc:
        raise Problem(
            "unavailable",
            "Could not determine the installed PolyKin version; "
            "install with: pip install polykin==0.8.0",
            ["polykin"],
        ) from exc
    if installed != POLYKIN_VERSION:
        found = "not installed" if installed is None else f"found {installed}"
        raise Problem(
            "unavailable",
            f"PolyKin {POLYKIN_VERSION} is required ({found}); "
            f"install with: pip install polykin=={POLYKIN_VERSION}",
            ["polykin"],
        )
    try:
        try:
            module: Any = importlib.import_module("polykin.copolymerization")
        except ModuleNotFoundError:
            package: Any = importlib.import_module("polykin")
            module = package.copolymerization
        drift = module.monomer_drift_binary
        instant = module.inst_copolymer_binary
    except Exception as exc:
        raise Problem(
            "unavailable",
            f"PolyKin {POLYKIN_VERSION} copolymerization API is unavailable; "
            f"install with: pip install polykin=={POLYKIN_VERSION}",
            ["polykin"],
        ) from exc
    if not callable(drift) or not callable(instant):
        raise Problem(
            "unavailable",
            f"PolyKin {POLYKIN_VERSION} copolymerization API is incomplete; "
            f"install with: pip install polykin=={POLYKIN_VERSION}",
            ["polykin"],
        )
    return drift, instant


def _polykin_drift(drift: Any, f0: float, r1: float, r2: float, unique: list[float]) -> list[float]:
    try:
        result = drift(
            f10=float(f0),
            x=unique,
            r1=float(r1),
            r2=float(r2),
            atol=ATOL,
            rtol=RTOL,
            method=METHOD,
        )
    except Exception as exc:
        raise Problem(
            "numerical_failure",
            f"PolyKin monomer_drift_binary failed: {exc}",
            list(PAYLOAD_FIELDS),
        ) from exc
    if not isinstance(result, np.ndarray):
        raise Problem(
            "numerical_failure",
            "PolyKin monomer_drift_binary must return a 1D numpy array",
            list(PAYLOAD_FIELDS),
        )
    expected_shape = (len(unique),)
    if result.ndim != 1 or result.shape != expected_shape:
        raise Problem(
            "numerical_failure",
            f"PolyKin monomer_drift_binary returned shape {result.shape}, expected {expected_shape}",
            list(PAYLOAD_FIELDS),
        )
    if result.dtype.kind not in "iuf":
        raise Problem(
            "numerical_failure",
            "PolyKin monomer_drift_binary must return numeric values",
            list(PAYLOAD_FIELDS),
        )
    values = result.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise Problem(
            "numerical_failure",
            "PolyKin monomer_drift_binary returned nonfinite values",
            list(PAYLOAD_FIELDS),
        )
    if ((values <= 0.0) | (values >= 1.0)).any():
        raise Problem(
            "numerical_failure",
            "PolyKin monomer_drift_binary returned a clipped or exhausted endpoint",
            list(PAYLOAD_FIELDS),
        )
    return [float(value) for value in values]


def _polykin_inst(instant: Any, f1: float, r1: float, r2: float) -> float:
    try:
        raw = instant(float(f1), float(r1), float(r2))
    except Exception as exc:
        raise Problem(
            "numerical_failure",
            f"PolyKin inst_copolymer_binary failed: {exc}",
            list(PAYLOAD_FIELDS),
        ) from exc
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (Real, np.integer, np.floating)):
        raise Problem(
            "numerical_failure",
            "PolyKin inst_copolymer_binary must return a finite scalar",
            list(PAYLOAD_FIELDS),
        )
    try:
        value = float(raw)
    except (OverflowError, ValueError, TypeError):
        raise Problem(
            "numerical_failure",
            "PolyKin inst_copolymer_binary must return a finite scalar",
            list(PAYLOAD_FIELDS),
        ) from None
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise Problem(
            "numerical_failure",
            "PolyKin inst_copolymer_binary returned a nonfinite or unphysical value",
            list(PAYLOAD_FIELDS),
        )
    return value


def _cumulative(f0: float, x: float, f1: float) -> float:
    value = f1 + (f0 - f1) / x
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise Problem(
            "numerical_failure",
            "PolyKin inventory balance produced a nonfinite or unphysical cumulative fraction",
            list(PAYLOAD_FIELDS),
        )
    return float(value)


def _native_points(
    f0: float, r1: float, r2: float, conversions: list[float]
) -> list[dict[str, float]]:
    try:
        rows = kinetics.drift(f0, r1, r2, list(conversions))
    except Problem:
        raise
    except Exception as exc:
        raise Problem(
            "numerical_failure",
            f"Native kinetics.drift failed: {exc}",
            list(PAYLOAD_FIELDS),
        ) from exc
    if not isinstance(rows, list) or len(rows) != len(conversions):
        raise Problem(
            "numerical_failure",
            "Native kinetics.drift returned unexpected points",
            ["X"],
        )
    result: list[dict[str, float]] = []
    for expected_x, row in zip(conversions, rows, strict=True):
        if not isinstance(row, dict):
            raise Problem(
                "numerical_failure",
                "Native kinetics.drift returned a malformed point",
                ["X"],
            )
        raw_x = row.get("X")
        if isinstance(raw_x, (bool, np.bool_)) or not isinstance(
            raw_x, (Real, np.integer, np.floating)
        ):
            raise Problem(
                "numerical_failure",
                "Native kinetics.drift returned a malformed conversion",
                ["X"],
            )
        if float(raw_x) != expected_x:
            raise Problem(
                "numerical_failure",
                "Native kinetics.drift did not preserve conversion order",
                ["X"],
            )
        values: dict[str, float] = {}
        for field in FIELDS:
            raw_value = row.get(field)
            if isinstance(raw_value, (bool, np.bool_)) or not isinstance(
                raw_value, (Real, np.integer, np.floating)
            ):
                raise Problem(
                    "numerical_failure",
                    f"Native kinetics.drift returned a malformed {field}",
                    ["X"],
                )
            value = float(raw_value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise Problem(
                    "numerical_failure",
                    f"Native kinetics.drift returned an unphysical {field}",
                    ["X"],
                )
            values[field] = value
        result.append(values)
    return result


def example() -> dict:
    """Return a synthetic asymmetric binary drift request."""
    return {"f0": 0.4, "r1": 0.16, "r2": 0.70, "X": [0.1, 0.5, 0.9]}


def run(payload: dict) -> dict:
    """Compare PolyKin binary drift against native PolymerMCP kinetics."""
    f0, r1, r2, conversions = _validate(payload)
    drift, instant = _require_polykin()
    unique = sorted(set(conversions))
    f1_unique = _polykin_drift(drift, f0, r1, r2, unique)
    F1_unique = [_polykin_inst(instant, value, r1, r2) for value in f1_unique]
    unique_index = {value: index for index, value in enumerate(unique)}
    polykin_points: list[dict[str, float]] = []
    for x in conversions:
        index = unique_index[x]
        f1 = f1_unique[index]
        polykin_points.append(
            {
                "f1": f1,
                "F1": F1_unique[index],
                "F1_cumulative": _cumulative(f0, x, f1),
            }
        )
    native_points = _native_points(f0, r1, r2, conversions)
    maxima = {field: 0.0 for field in FIELDS}
    points: list[dict[str, object]] = []
    for x, polykin_values, native_values in zip(
        conversions, polykin_points, native_points, strict=True
    ):
        for field in FIELDS:
            error = abs(polykin_values[field] - native_values[field])
            maxima[field] = max(maxima[field], error)
        point: dict[str, object] = {
            "X": float(x),
            "polykin": dict(polykin_values),
            "polymermcp": dict(native_values),
        }
        points.append(point)
    agrees = all(maxima[field] <= TOLERANCE for field in FIELDS)
    return {
        "engine": "polykin",
        "engine_version": POLYKIN_VERSION,
        "f0": float(f0),
        "r1": float(r1),
        "r2": float(r2),
        "sources": ["polykin", "polymermcp"],
        "tolerance": TOLERANCE,
        "agrees": bool(agrees),
        "max_abs_error": maxima,
        "points": points,
        "method": METHOD,
        "atol": ATOL,
        "rtol": RTOL,
        "scope": "numerical comparison only",
    }
