"""Offline intake of a caller-prepared PolyOmics subset, not an upstream file parser.

Supply one UTF-8 JSON array (1–10,000 rows, at most 4 MiB) in ONE local form:

* Tg training rows exactly as in docs/screen.md (K, g/mol, dimensionless Mw/Mn).
* Catalog rows with exactly record_id, material_id, conditions_id, tg_K, source,
  architecture, units and stereo. The last three follow docs/identity.md, e.g.
  linear_statistical, [{"psmiles":"*CC*","mole_fraction":0.75},
  {"psmiles":"*CC(C)*","mole_fraction":0.25}], unknown. Shares are incorporated
  mole fractions in source order. Never project a mixture onto a single repeat.

Both use the screen source manifest: id, revision, kind (explicitly simulated),
evidence_id and sha256 (screen.source_sha256 over that source's local rows).
These per-source checksums exclude the manifest. Separately supply the trusted
revision and SHA-256 of the exact file bytes, including all manifests. Pins bind
content, not permission or scientific validity. No fetching, conversion or fit.
"""

import hashlib

from pydantic import Field, TypeAdapter, ValidationError

from . import screen, screening
from .domain import Identifier, Problem, Record
from .identity import register


class _Composition(Record):
    record_id: Identifier
    material_id: Identifier
    conditions_id: Identifier
    tg_K: float = Field(gt=0, le=5000)
    source: screen._Source
    architecture: str
    units: list[dict]
    stereo: str


def _validate_catalog(rows: list[dict]) -> None:
    try:
        samples = TypeAdapter(list[_Composition]).validate_python(rows, strict=True)
    except ValidationError:
        raise Problem("invalid_rows", "Expected complete composition records in K") from None
    if len({s.record_id for s in samples}) != len(samples):
        raise Problem("invalid_records", "Supply unique record IDs")

    # As in screen, hash the original dictionaries, not normalized values or defaults.
    manifests: dict[str, screen._Source] = {}
    subsets: dict[str, list[dict]] = {}
    for sample, row in zip(samples, rows, strict=True):
        source = sample.source
        if manifests.setdefault(source.id, source) != source:
            raise Problem("source_conflict", "One manifest required per source ID")
        register(sample.architecture, sample.units, sample.stereo)
        subsets.setdefault(source.id, []).append(row)
    for sid, subset in subsets.items():
        if screen.source_sha256(subset) != manifests[sid].sha256:
            raise Problem("pin_mismatch", "Composition subset does not match its pinned digest")


def read_subset(raw: bytes, *, revision: str, sha256: str) -> dict:
    """Check independent intake pins and return the unmodified rows in source order.

    Only screen_compatible records can be passed to screen.train (which still
    requires independent groups). Catalog records are for provenance only.
    """
    rows = screening._rows(raw, "PolyOmics subset", 10_000)
    if not isinstance(sha256, str) or hashlib.sha256(raw).hexdigest() != sha256:
        raise Problem("pin_mismatch", "Subset bytes do not match the supplied SHA-256")
    if not isinstance(revision, str) or revision.lower() in {"main", "master", "latest", "head"}:
        raise Problem("invalid_revision", "Supply a fixed dataset revision")
    for row in rows:
        source = row.get("source")
        if not isinstance(source, dict) or source.get("kind") != "simulated":
            raise Problem("invalid_evidence", "Every source must declare simulated evidence")
        if source.get("revision") != revision:
            raise Problem("pin_mismatch", "Source does not match the supplied revision")

    catalog = "units" in rows[0]
    if catalog:
        _validate_catalog(rows)
    else:
        samples, _ = screen._validate(rows)
        for sample in samples:
            screen._describe(sample)
    return {
        "revision": revision,
        "sha256": sha256,
        "evidence": "simulated",
        "screen_compatible": not catalog,
        "records": rows,
    }
