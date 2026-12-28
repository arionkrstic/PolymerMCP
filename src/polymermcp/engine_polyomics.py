"""Offline readiness check for the local PolyOmics interchange, never a fit."""

import hashlib
import json
import re

from pydantic import TypeAdapter, ValidationError

from . import polyomics, screen
from .domain import Identifier, Problem
from .identity import register
from .ingestion import MAX_BYTES

_FIELDS = ("subset_text", "sha256", "revision")
_REVISION: TypeAdapter[str] = TypeAdapter(Identifier)
_DEMO_REVISION = "synthetic_v1"
_MIN_GROUPS = 4


def example() -> dict:
    """Build a fresh synthetic fixture, including both levels of intake pins."""
    rows: list[dict] = []
    for i, repeat in enumerate(("*CC*", "*CO*", "*CN*", "*CS*"), start=1):
        row: dict = {
            "record_id": f"r{i}",
            "material_id": f"m{i}",
            "conditions_id": "demo",
            "family_id": f"f{i}",
            "repeat_smiles": repeat,
            "mn_g_mol": 12000,
            "dispersity": 1.5,
            "tg_K": 290 + 10 * i,
            "source": {
                "id": f"s{i}",
                "kind": "simulated",
                "revision": _DEMO_REVISION,
                "evidence_id": "synthetic_fixture",
            },
        }
        row["source"]["sha256"] = screen.source_sha256([row])
        rows.append(row)
    text = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    return {
        "subset_text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "revision": _DEMO_REVISION,
    }


def _read(payload: dict) -> dict:
    if type(payload) is not dict or payload.keys() != set(_FIELDS):
        raise Problem(
            "invalid_input", "Supply only subset_text, sha256 and revision", list(_FIELDS)
        )
    text, digest, revision = (payload[key] for key in _FIELDS)
    if type(text) is not str:
        raise Problem("invalid_input", "Supply the UTF-8 subset as text", ["subset_text"])
    if len(text) > MAX_BYTES:
        raise Problem("too_large", "Supply up to 4 MiB of UTF-8 text", ["subset_text"])
    if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise Problem("invalid_pin", "Supply an independent lowercase SHA-256", ["sha256"])
    try:
        revision = _REVISION.validate_python(revision, strict=True)
    except ValidationError:
        raise Problem("invalid_revision", "Supply a fixed dataset revision", ["revision"]) from None
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError:
        raise Problem("invalid_input", "Expected valid UTF-8 text", ["subset_text"]) from None

    # Never parse and reserialize the supplied text before checking the outer pin.
    try:
        return polyomics.read_subset(raw, revision=revision, sha256=digest)
    except Problem as exc:
        code = exc.detail["code"]
        fields = ["subset_text"]
        if code == "invalid_revision":
            fields = ["revision"]
        elif code == "pin_mismatch":
            fields = list(_FIELDS)
        raise Problem(code, exc.detail["message"], fields) from None


def _identity(row: dict) -> dict:
    if "units" in row:
        return register(row["architecture"], row["units"], row["stereo"])
    # Same normalization as screen._describe, after read_subset checked its domain.
    unit = {"psmiles": row["repeat_smiles"], "mole_fraction": 1}
    return register("linear_homo", [unit], "unknown")


def _group_count(rows: list[dict], structures: list[str]) -> int:
    """Count the components of screen._split even below its four-group minimum."""
    try:
        from scipy.cluster.hierarchy import DisjointSet
    except ImportError as exc:
        raise Problem("unavailable", "SciPy grouping is unavailable", ["engine"]) from exc

    groups = DisjointSet(range(len(rows)))
    owners: dict[tuple[str, str], int] = {}
    for i, (row, structure) in enumerate(zip(rows, structures, strict=True)):
        keys = [
            ("source", row["source"]["id"]),
            ("material", row["material_id"]),
            ("repeat", structure),
            ("family", row["family_id"]),
        ]
        keys.extend(("family", family) for family in row.get("related_families", []))
        if row.get("group_id") is not None:
            keys.append(("group", row["group_id"]))
        for key in keys:
            groups.merge(i, owners.setdefault(key, i))
    return groups.n_subsets


def run(payload: dict) -> dict:
    """Validate simulated records and summarize coverage without returning the records."""
    subset = _read(payload)
    rows = subset["records"]
    compatible = subset["screen_compatible"]
    structures = []
    units: set[str] = set()
    for row in rows:
        identity = _identity(row)
        structures.append(identity["material_id"])
        units.update(identity["unit_ids"])
    distinct = len(set(structures))
    conditions = {row["conditions_id"] for row in rows}
    temperatures = [row["tg_K"] for row in rows]
    groups = _group_count(rows, structures) if compatible else None
    warnings = []
    if groups is None:
        warnings.append("catalog_only")
    elif groups < _MIN_GROUPS:
        warnings.append("insufficient_groups")
    if distinct < len(rows):
        warnings.append("repeated_structures")
    if len(conditions) > 1:
        warnings.append("mixed_catalog_conditions")

    return {
        "revision": subset["revision"],
        "sha256": subset["sha256"],
        "synthetic_fixture": (
            subset["revision"] == _DEMO_REVISION and subset["sha256"] == example()["sha256"]
        ),
        "evidence": subset["evidence"],
        "endpoint": "tg_K",
        "tg_range_K": {"min": min(temperatures), "max": max(temperatures)},
        "records": len(rows),
        "distinct_sources": len({row["source"]["id"] for row in rows}),
        "distinct_conditions": len(conditions),
        "distinct_structures": distinct,
        "distinct_repeat_units": len(units),
        "duplicate_rows": len(rows) - distinct,
        "composition": {
            "explicit_rows": 0 if compatible else len(rows),
            "linear_homo": sum(row.get("architecture") == "linear_homo" for row in rows),
            "linear_statistical": sum(
                row.get("architecture") == "linear_statistical" for row in rows
            ),
        },
        "screen_compatible": compatible,
        "independent_groups": groups,
        "screen_ready": groups is not None and groups >= _MIN_GROUPS,
        "warnings": warnings,
        "limits": (
            "Readiness checks format and at least four declared independent groups only. "
            "No training, prediction, experimental validation or verification of rights."
        ),
    }
