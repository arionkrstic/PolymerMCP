"""Project-free registry and lazy loader for allowlisted local engines."""

import importlib
import importlib.metadata
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import ModuleType
from typing import Any

from .domain import Problem

MAX_INPUT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class _EngineSpec:
    name: str
    task: str
    scope: str
    distribution: str | None = None
    required_version: str | None = None
    conflicting_distributions: tuple[str, ...] = ()
    builtin: bool = False

    @property
    def requirement(self) -> str | None:
        if self.distribution is None or self.required_version is None:
            return None
        return f"{self.distribution}=={self.required_version}"


_SPECS: dict[str, _EngineSpec] = {
    spec.name: spec
    for spec in (
        _EngineSpec(
            name="polykin",
            task="Cross-check batch composition drift",
            scope="Cross-check batch composition drift using polykin==0.8.0.",
            distribution="polykin",
            required_version="0.8.0",
        ),
        _EngineSpec(
            name="baybe",
            task="Recommend an approved candidate for review",
            scope="Recommend an approved candidate for human review using baybe==0.16.0.",
            distribution="baybe",
            required_version="0.16.0",
        ),
        _EngineSpec(
            name="radonpy",
            task="Analyze a methyl-capped finite chain (without MD)",
            scope=(
                "Methyl-capped finite-chain calculation only. "
                "Molecular dynamics is outside this engine's scope."
            ),
            distribution="radonpy-pypi",
            required_version="0.2.11",
            conflicting_distributions=("radonpy",),
        ),
        _EngineSpec(
            name="iupac",
            task=(
                "Compare cumulative predictions at supplied reactivity ratios "
                "(CC0 V15, without Contour)"
            ),
            scope=(
                "Built-in numerical check comparing cumulative predictions at supplied reactivity "
                "ratios, adapted from CC0 V15. Contour fitting is outside this engine's scope."
            ),
            builtin=True,
        ),
    )
}


def _spec(name: str) -> _EngineSpec:
    if type(name) is not str or name not in _SPECS:
        choices = ", ".join(_SPECS)
        raise Problem("invalid_input", f"Choose a supported engine: {choices}.", ["engine"])
    return _SPECS[name]


class _MetadataError(Exception):
    """Internal marker for unreadable or malformed distribution metadata."""

    def __init__(self, distribution: str) -> None:
        super().__init__(distribution)
        self.distribution = distribution


def _dist_version(dist: str) -> str | None:
    try:
        raw: object = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        raise _MetadataError(dist) from exc
    if not isinstance(raw, str) or not raw.strip():
        raise _MetadataError(dist)
    return raw


def _adapter_available(name: str) -> bool:
    module_name = f"{__package__}.engine_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _dependency_state(spec: _EngineSpec) -> tuple[str | None, list[dict[str, str]], list[str]]:
    if spec.builtin or spec.distribution is None:
        return None, [], []
    conflicts: list[dict[str, str]] = []
    metadata_errors: list[str] = []
    for dist in spec.conflicting_distributions:
        try:
            found = _dist_version(dist)
        except _MetadataError:
            metadata_errors.append(dist)
            continue
        if found is not None:
            conflicts.append({"distribution": dist, "version": found})
    try:
        installed = _dist_version(spec.distribution)
    except _MetadataError:
        metadata_errors.append(spec.distribution)
        installed = None
    return installed, conflicts, metadata_errors


def _conflict_text(conflicts: list[dict[str, str]]) -> str:
    return ", ".join(f"{item['distribution']}=={item['version']}" for item in conflicts)


def _require_dependency(spec: _EngineSpec) -> None:
    if spec.builtin:
        return
    req = spec.requirement
    installed, conflicts, metadata_errors = _dependency_state(spec)
    if metadata_errors:
        names = ", ".join(metadata_errors)
        raise Problem(
            "unavailable",
            f"Couldn't read valid package metadata for {names}. "
            "Check the environment before running this engine. "
            "PolymerMCP doesn't change packages automatically.",
            ["engine"],
        )
    if conflicts:
        raise Problem(
            "conflict",
            f"Conflicting package {_conflict_text(conflicts)} is installed. "
            f"Remove it before using {spec.name} with {req}. "
            "PolymerMCP doesn't change packages automatically.",
            ["engine"],
        )
    if installed is None:
        raise Problem(
            "unavailable",
            f"{req} isn't installed. PolymerMCP doesn't install or download packages.",
            ["engine"],
        )
    if installed != spec.required_version:
        raise Problem(
            "version_mismatch",
            f"Found {spec.distribution}=={installed}, need {req}. "
            "PolymerMCP doesn't switch or install packages.",
            ["engine"],
        )


def _inspect_spec(spec: _EngineSpec) -> dict[str, Any]:
    installed, conflicts, metadata_errors = _dependency_state(spec)
    adapter_available = _adapter_available(spec.name)
    req = spec.requirement
    next_command: str | None

    if spec.builtin:
        dependency_status = "built_in"
        verification = "built_in_unverified"
        if adapter_available:
            status = "ready"
            available = True
            next_command = f"polymermcp engines {spec.name} --demo"
            status_note = "Built-in adapter available. Not run yet."
        else:
            status = "adapter_missing"
            available = False
            next_command = None
            status_note = "The adapter module isn't in this build."
    elif metadata_errors:
        dependency_status = "metadata_error"
        status = "metadata_error"
        available = False
        verification = "none"
        names = ", ".join(metadata_errors)
        status_note = (
            f"Couldn't read valid package metadata for {names}. "
            "Check the environment. PolymerMCP doesn't change packages automatically."
        )
        next_command = f"polymermcp engines {spec.name} --example" if adapter_available else None
    elif conflicts:
        dependency_status = "conflict"
        status = "conflict"
        available = False
        verification = "none"
        status_note = (
            f"Conflicting package {_conflict_text(conflicts)} is installed. "
            f"Remove it before using {req}."
        )
        next_command = f"polymermcp engines {spec.name} --example" if adapter_available else None
    elif installed is None:
        dependency_status = "missing"
        status = "missing"
        available = False
        verification = "none"
        status_note = f"{req} isn't installed. PolymerMCP doesn't install packages automatically."
        next_command = f"polymermcp engines {spec.name} --example" if adapter_available else None
    elif installed != spec.required_version:
        dependency_status = "wrong_version"
        status = "wrong_version"
        available = False
        verification = "metadata_only"
        status_note = (
            f"Found {spec.distribution}=={installed}, need {req}. "
            "PolymerMCP doesn't switch packages automatically."
        )
        next_command = f"polymermcp engines {spec.name} --example" if adapter_available else None
    else:
        dependency_status = "installed"
        verification = "metadata_only"
        if adapter_available:
            status = "ready"
            available = True
            status_note = f"Metadata matches {req}. This doesn't confirm the engine runs."
            next_command = f"polymermcp engines {spec.name} --demo"
        else:
            status = "adapter_missing"
            available = False
            status_note = f"Metadata matches {req}, but the adapter module isn't in this build."
            next_command = None

    return {
        "name": spec.name,
        "task": spec.task,
        "scope": spec.scope,
        "builtin": spec.builtin,
        "distribution": spec.distribution,
        "required_version": spec.required_version,
        "requirement": req,
        "installed_version": installed,
        "conflicts": conflicts,
        "metadata_errors": metadata_errors,
        "dependency_status": dependency_status,
        "adapter_available": adapter_available,
        "available": available,
        "status": status,
        "verified": False,
        "verification": verification,
        "next_command": next_command,
        "status_note": status_note,
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _validate_json_structure(value: Any, label: str, *, error_code: str) -> None:
    active: set[int] = set()
    stack: list[tuple[Any, bool]] = [(value, False)]
    while stack:
        current, exiting = stack.pop()
        if exiting:
            active.remove(id(current))
            continue
        if isinstance(current, tuple):
            raise Problem(error_code, f"Expected JSON arrays, not tuples, for {label}.")
        if isinstance(current, dict):
            obj_id = id(current)
            if obj_id in active:
                raise Problem(error_code, f"Expected finite JSON data for {label}.")
            active.add(obj_id)
            stack.append((current, True))
            for key, item in current.items():
                if not isinstance(key, str):
                    raise Problem(error_code, f"Expected string object keys for {label}.")
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, False))
        elif isinstance(current, list):
            obj_id = id(current)
            if obj_id in active:
                raise Problem(error_code, f"Expected finite JSON data for {label}.")
            active.add(obj_id)
            stack.append((current, True))
            for item in current:
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, False))


def _clone_json_object(
    value: object,
    label: str,
    *,
    error_code: str,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    if type(value) is not dict:
        raise Problem(error_code, f"Expected a JSON object for {label}.")
    _validate_json_structure(value, label, error_code=error_code)
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        raw_bytes = encoded.encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise Problem(error_code, f"Expected finite JSON data for {label}.") from exc
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        raise Problem("too_large", "Supply a JSON input object up to 1 MiB.", ["input"])
    try:
        cloned = json.loads(encoded)
    except (ValueError, RecursionError) as exc:
        raise Problem(error_code, f"Expected finite JSON data for {label}.") from exc
    if type(cloned) is not dict:
        raise Problem(error_code, f"Expected a JSON object for {label}.")
    return cloned


def _load_input(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise Problem(
            "invalid_input",
            f"Couldn't read input file {path}: {exc.strerror or exc}",
            ["input"],
        ) from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise Problem("too_large", "Supply a JSON input file up to 1 MiB.", ["input"])
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_finite,
            parse_float=_finite,
        )
    except (ValueError, RecursionError) as exc:
        raise Problem(
            "invalid_input",
            "Expected a valid UTF-8 JSON object with unique keys and finite numbers.",
            ["input"],
        ) from exc
    if type(parsed) is not dict:
        raise Problem(
            "invalid_input",
            "Expected a valid UTF-8 JSON object with unique keys and finite numbers.",
            ["input"],
        )
    return parsed


def _load_adapter(name: str) -> ModuleType:
    module_name = f"{__package__}.engine_{name}"
    if module_name in sys.modules:
        module = sys.modules[module_name]
        if module is None:
            raise Problem(
                "unavailable",
                f"The {name} adapter module isn't available in this build.",
                ["engine"],
            )
        return module
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise Problem(
                "unavailable",
                f"The {name} adapter module isn't available in this build.",
                ["engine"],
            ) from exc
        raise Problem(
            "unavailable",
            f"The {name} adapter couldn't import a required dependency.",
            ["engine"],
        ) from exc
    except ImportError as exc:
        raise Problem(
            "unavailable",
            f"The {name} adapter couldn't import a required dependency.",
            ["engine"],
        ) from exc


def _adapter_callable(module: ModuleType, attr: str, name: str) -> Callable[..., Any]:
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise Problem(
            "unavailable",
            f"The {name} adapter module is missing a callable {attr}().",
            ["engine"],
        )
    return fn


def catalog() -> dict[str, Any]:
    """List allowlisted engines and metadata-only dependency status without importing engines."""
    return {
        "engines": {spec.name: _inspect_spec(spec) for spec in _SPECS.values()},
        "verification_note": "Installed package metadata doesn't prove an engine works.",
        "project_required": False,
    }


def example(name: str) -> dict[str, Any]:
    """Return a fresh raw JSON input example without checking optional package installation."""
    spec = _spec(name)
    module = _load_adapter(spec.name)
    fn = _adapter_callable(module, "example", spec.name)
    try:
        raw = fn()
    except ImportError as exc:
        raise Problem(
            "unavailable",
            f"The {spec.name} adapter couldn't import a required dependency.",
            ["engine"],
        ) from exc
    return _clone_json_object(raw, f"{spec.name} example", error_code="invalid_result")


def run(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate input and dependency metadata, then lazy-load and run an allowlisted engine."""
    spec = _spec(name)
    clean_payload = _clone_json_object(
        payload,
        "input",
        error_code="invalid_input",
        max_bytes=MAX_INPUT_BYTES,
    )
    _require_dependency(spec)
    module = _load_adapter(spec.name)
    fn = _adapter_callable(module, "run", spec.name)
    try:
        raw = fn(clean_payload)
    except ImportError as exc:
        raise Problem(
            "unavailable",
            f"The {spec.name} adapter couldn't import a required dependency.",
            ["engine"],
        ) from exc
    return _clone_json_object(raw, f"{spec.name} result", error_code="invalid_result")
