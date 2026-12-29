"""Compare verified SEC and DSC observations in one read-only catalog snapshot."""

import csv
import io
import re
import sqlite3
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from statistics import mean

from . import service, store
from .audit import _Snapshot
from .domain import Problem
from .ingestion import MAX_BYTES

_RUN = re.compile(r"run_[0-9a-f]{64}")
_PROTOCOL = {
    "sec_v1": ("method", "calibration", "standard"),
    "dsc_v1": ("cycle", "rate", "criterion", "history"),
}
_ENDPOINTS = {
    "sec_v1": {
        "Mn": ("number-average molar mass", "g/mol"),
        "Mw": ("weight-average molar mass", "g/mol"),
        "dispersity": ("Mw/Mn per observation", "1"),
    },
    "dsc_v1": {"Tg": ("glass transition temperature", "K")},
}
_UNKNOWN = {"-", "?", "unknown", "missing", "unspecified", "not reported", "not recorded"}
_NA = {"na", "n/a", "none", "not applicable"}


class _Imports(_Snapshot):
    """Bound the service's source replay, including unselected preceding revisions."""

    def __init__(self, db: sqlite3.Connection):
        super().__init__(db)
        self.tables: dict[str, dict] = {}
        self.raw: dict[str, bytes] = {}
        self.rows_left = 5000
        self.bytes_left = 2 * MAX_BYTES

    def read(self, artifact_id: str) -> bytes:
        raw = super().read(artifact_id)
        self.bytes_left -= len(raw)
        if self.bytes_left < 0 or len(raw) > MAX_BYTES:
            raise Problem("too_large", "Limit source replay to 8 MiB total", ["table_ids"])
        self.raw[artifact_id] = raw
        return raw

    def get(self, id: str) -> dict:
        if id in self.tables:
            return self.tables[id]
        record = super().get(id)
        if record["kind"] not in ("table", "source"):
            return record  # service.required reports wrong_kind.
        parents, data = record["parents"], record["data"]
        artifacts = record["metadata"]["artifacts"]
        if (
            record["id"] != id
            or record["evidence"] not in ("measured", "synthetic", "simulated")
            or not isinstance(parents, list)
            or len(parents) not in (1, 2, 3)
            or not isinstance(data, dict)
            or not isinstance(artifacts, dict)
            or len(artifacts) != 1
        ):
            raise Problem("wrong_source", "Invalid import manifest", ["table_ids"])
        artifact, digest = next(iter(artifacts.items()))
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or store._artifact_id(self._id, digest) != artifact
        ):
            raise Problem("corrupt", "Invalid artifact manifest", ["table_ids"])
        if record["kind"] == "source":
            if parents != [artifact] or type(data.get("standard")) is not bool:
                raise Problem("wrong_source", "Invalid CSV declaration", ["table_ids"])
            return record
        if (
            len(parents) < 2
            or parents[1] != artifact
            or not _RUN.fullmatch(parents[0])
            or (len(parents) == 3 and not _RUN.fullmatch(parents[2]))
            or data.get("format") not in _PROTOCOL
            or not isinstance(data.get("rows"), list)
            or not data["rows"]
        ):
            raise Problem("wrong_source", "Choose imported SEC or DSC tables", ["table_ids"])
        self.rows_left -= len(data["rows"])
        if self.rows_left < 0 or len(self.tables) >= 64:
            raise Problem("too_large", "Limit replay to 64 tables and 5000 rows", ["table_ids"])
        self.tables[id] = record
        return record


def _verified(root: Path, ids: list[str]) -> tuple[dict[str, dict], dict[str, bytes]]:
    # Project(root) can migrate. Follow audit_project's snapshot and WAL handling instead.
    path = root.resolve() / store._CATALOG
    original = path.lstat()
    if not S_ISREG(original.st_mode):
        raise Problem("invalid_project", "Catalog must be a project-local file")
    if not original.st_size:
        raise Problem("corrupt", "Empty project catalog")
    with store._connect(path, "ro") as db:
        if not all(path.with_name(path.name + s).is_file() for s in ("-wal", "-shm")):
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 5 * 1024**2)
        db.text_factory = bytes.decode
        db.execute("BEGIN")
        if store._schema(db) != store._SCHEMA:
            raise Problem("unsupported_schema", "Comparison requires the current catalog schema")
        project = _Imports(db)
        verified: set[str] = set()
        for table_id in ids:
            table = service.required(project, table_id, "table")
            service._verify_sources(project, table, verified)
        if not samestat(original, path.lstat()):
            raise Problem("project_changed", "Project changed during read; retry", retryable=True)
        return project.tables, project.raw


def _origins(tables: dict[str, dict]) -> dict[tuple[str, str], list[str]]:
    # An append stores a complete CSV. Resolve each inherited position to its first
    # artifact, even if an identical file was also imported without a previous ID.
    origins: dict[tuple[str, str], list[str]] = {}
    for table in sorted(tables.values(), key=lambda t: len(t["data"]["rows"])):
        parents, evidence = table["parents"], table["evidence"]
        artifact = parents[1]
        rows = origins.setdefault((evidence, artifact), [artifact] * len(table["data"]["rows"]))
        if len(parents) == 3:
            previous = tables[parents[2]]["parents"][1]
            prefix = origins[evidence, previous]
            if any(old not in (artifact, prior) for old, prior in zip(rows, prefix, strict=False)):
                raise Problem("wrong_source", "Conflicting import histories", ["table_ids"])
            rows[: len(prefix)] = prefix
    return origins


def _protocol(fmt: str, row: dict) -> tuple[dict, list[str]]:
    protocol = {name: row[name] for name in _PROTOCOL[fmt]}
    if fmt == "dsc_v1":
        if row["cycle"] > 2**31 - 1:
            raise Problem("too_large", "Cycle exceeds 2147483647", ["cycle"])
        protocol["rate_units"] = "K/min"
    missing = []
    for field in ("sample_id", *_PROTOCOL[fmt]):
        value = row[field]
        if not isinstance(value, str):
            continue
        if len(value) > 256:
            raise Problem("too_large", "Limit protocol text to 256 characters", [field])
        label = value.casefold()
        optional = field == "standard" and row["calibration"] == "absolute"
        if label in _UNKNOWN or (label in _NA and not optional):
            missing.append(field)
    return protocol, missing


def _statistics(group: dict) -> dict:
    stats = {}
    for field, (basis, units) in _ENDPOINTS[group["format"]].items():
        values = [item["values"][field] for item in group["observations"]]
        low, high = min(values), max(values)
        stats[field] = {
            "basis": basis,
            "units": units,
            "mean": mean(values),
            "min": low,
            "max": high,
            "range": high - low if len(values) > 1 else None,
        }
    return stats


def _compare(ids: list[str], tables: dict[str, dict], raw: dict[str, bytes]) -> dict:
    origins = _origins(tables)
    groups: dict[tuple, dict] = {}
    observations: dict[tuple, dict] = {}
    warnings: set[str] = set()
    by_data: dict[str, str] = {}
    by_artifact: dict[str, str] = {}
    imports = []
    if len(ids) != len(set(ids)):
        warnings.add("duplicate_import")
    for table_id in dict.fromkeys(ids):
        table = tables[table_id]
        data, parents, evidence = table["data"], table["parents"], table["evidence"]
        fmt, artifact = data["format"], parents[1]
        digest = table["metadata"]["data_sha256"]
        if by_data.setdefault(digest, artifact) != artifact:
            warnings.add("possible_duplicate_import")
        for origin in {artifact, *origins[evidence, artifact]}:
            if by_artifact.setdefault(origin, evidence) != evidence:
                warnings.add("conflicting_evidence")
        imports.append(
            {
                "table_id": table_id,
                "manifest_id": parents[0],
                "artifact_id": artifact,
                "previous": parents[2] if len(parents) == 3 else None,
                "format": fmt,
                "evidence": evidence,
                "rows": len(data["rows"]),
            }
        )
        # The verified table has canonical values; only the source retains input units.
        source = csv.DictReader(io.StringIO(raw[artifact].decode("utf-8-sig"), newline=""))
        for index, (row, original) in enumerate(zip(data["rows"], source, strict=True), 1):
            link = {"table_id": table_id, "row": index, "units": original["units"].strip()}
            identity = (evidence, origins[evidence, artifact][index - 1], index)
            if identity in observations:
                warnings.add("duplicate_import")
                observations[identity]["sources"].append(link)
                continue
            protocol, missing = _protocol(fmt, row)
            if missing:
                warnings.add("missing_metadata")
            key = (
                fmt,
                evidence,
                row["sample_id"],
                tuple(protocol.values()),
                identity if missing else None,
            )
            if key not in groups:
                groups[key] = {
                    "format": fmt,
                    "sample_id": row["sample_id"],
                    "evidence": evidence,
                    "protocol": protocol,
                    "missing_metadata": missing,
                    "observations": [],
                }
            observation = {
                "values": {field: row[field] for field in _ENDPOINTS[fmt]},
                "sources": [link],
            }
            observations[identity] = observation
            groups[key]["observations"].append(observation)
    for group in groups.values():
        group["replicate_count"] = len(group["observations"])
        group["statistics"] = _statistics(group)
    return {
        "tables": imports,
        "groups": list(groups.values()),
        "warnings": sorted(warnings),
        "limits": [
            "Counts describe repeated observations, not independent batches or uncertainty.",
            "Evidence and protocol labels are declarations; unrecorded conditions may differ.",
            "Only identical imports and linked revision prefixes are deduplicated.",
        ],
    }


def summarize(root: Path, table_ids: list[str]) -> dict:
    """Compare selected imported measurement tables without creating or migrating a project."""
    if not isinstance(root, Path):
        raise Problem("validation", "Choose an existing project directory", ["root"])
    if (
        type(table_ids) is not list
        or not 1 <= len(table_ids) <= 32
        or any(type(i) is not str or not _RUN.fullmatch(i) for i in table_ids)
    ):
        raise Problem("validation", "Choose 1–32 project table IDs", ["table_ids"])
    try:
        tables, raw = _verified(root, table_ids)
        return _compare(table_ids, tables, raw)
    except Problem as exc:
        if exc.detail["code"] == "validation":
            raise Problem("wrong_source", "Invalid measurement CSV", ["table_ids"]) from None
        if isinstance(exc.__cause__, sqlite3.DataError):
            raise Problem("too_large", "Catalog record exceeds 5 MiB", ["table_ids"]) from None
        if isinstance(exc.__cause__, sqlite3.DatabaseError):
            code = getattr(exc.__cause__, "sqlite_errorcode", 0)
            if code == sqlite3.SQLITE_IOERR_LOCK or code & 0xFF == sqlite3.SQLITE_READONLY:
                raise Problem(
                    "store_error", "Cannot obtain a read-only snapshot", retryable=True
                ) from None
        if exc.detail["code"] in ("wrong_source", "wrong_kind", "not_found", "corrupt"):
            raise Problem(exc.detail["code"], exc.detail["message"], ["table_ids"]) from None
        raise
    except FileNotFoundError:
        raise Problem("not_found", "Select an existing project") from None
    except OSError:
        raise Problem("store_error", "Cannot access the project catalog") from None
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError, csv.Error):
        raise Problem("corrupt", "Invalid measurement record", ["table_ids"]) from None
