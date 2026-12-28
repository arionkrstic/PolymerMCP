"""Read-only recovery of import and fit identifiers from a project catalog."""

import json
import re
import sqlite3
from os.path import samestat
from pathlib import Path
from stat import S_ISREG

from . import store
from .domain import Problem


def _job(db: sqlite3.Connection, run_id: str, data: dict) -> dict:
    row = db.execute(
        "SELECT job_id, state, payload FROM jobs WHERE request_id = ? AND kind = 'fit'", (run_id,)
    ).fetchone()
    if not row:  # Recording the request and submitting the job are separate commits.
        return {}
    job_id, state, payload = row
    if json.loads(payload) != {**data, "request": run_id}:
        raise Problem("corrupt", "Fit job differs from recorded request")
    states = ("queued", "running", "cancelled", "succeeded", "failed")
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or state not in states:
        raise Problem("corrupt", "Invalid fit job")
    return {"job_id": job_id, "state": state}


def _page(db: sqlite3.Connection, limit: int, offset: int) -> dict:
    project_id = store._identity(db)
    has_jobs = db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='jobs' AND type='table'"
    ).fetchone()
    # As in Project.list, rowid gives append order even for identical timestamps.
    # Walk it directly instead of sorting both kinds' documents by rowid.
    rows = db.execute(
        store._RUNS + " NOT INDEXED WHERE kind IN ('table', 'fit_request')"
        " ORDER BY rowid DESC LIMIT ? OFFSET ?",
        (limit + 1, offset),
    )
    items: list[dict] = []
    for row in rows:
        if len(items) == limit:
            return {"items": items, "next_offset": offset + limit}
        record = store._decode(project_id, row)
        run_id = row[0]
        fit = record["kind"] == "fit_request"
        evidence = record["evidence"]
        table_id = run_id
        if fit:
            # Service fit runs are derived; the request records the input table's evidence.
            table_id = record["data"]["table_id"]
            evidence = record["data"].get("evidence", evidence)
        if evidence not in ("synthetic", "simulated", "measured", "derived") or not re.fullmatch(
            r"run_[0-9a-f]{64}", table_id
        ):
            raise Problem("corrupt", "Invalid history record")
        item = {
            "type": "fit" if fit else "import",
            "run_id": run_id,
            "table_id": table_id,
            "evidence": evidence,
        }
        if fit and has_jobs:
            item.update(_job(db, run_id, record["data"]))
        items.append(item)
    return {"items": items, "next_offset": None}


def recent(root: Path, limit: int = 20, offset: int = 0) -> dict:
    """Return up to 100 imports and fit requests, newest first in one committed snapshot."""
    if (
        type(limit) is not int
        or not 1 <= limit <= 100
        or type(offset) is not int
        or not 0 <= offset < 2**63
    ):
        raise Problem("invalid_page", "Expected limit 1–100 and a nonnegative integer offset")
    try:
        path = Path(root).resolve() / store._CATALOG
        original = path.lstat()
        if not S_ISREG(original.st_mode):
            raise Problem("invalid_project", "Catalog must be a project-local file")
        if not original.st_size:
            raise Problem("corrupt", "Empty project catalog")
        with store._connect(path, "ro") as db:
            # As in audit_project, prevent a read-only open from creating WAL sidecars.
            if not all(path.with_name(path.name + s).is_file() for s in ("-wal", "-shm")):
                db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.text_factory = bytes.decode
            db.execute("BEGIN")
            if store._schema(db) != store._SCHEMA:
                raise Problem("unsupported_schema", "History requires the current catalog schema")
            page = _page(db, limit, offset)
            if not samestat(original, path.lstat()):
                raise Problem(
                    "project_changed", "Project changed during read; retry", retryable=True
                )
            return page
    except Problem as exc:
        if not isinstance(exc.__cause__, sqlite3.DatabaseError):
            raise
        code = getattr(exc.__cause__, "sqlite_errorcode", 0)
        if code == sqlite3.SQLITE_IOERR_LOCK or code & 0xFF == sqlite3.SQLITE_READONLY:
            raise Problem(
                "store_error", "Cannot obtain a read-only snapshot", retryable=True
            ) from None
        if code & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_ERROR):
            raise Problem("corrupt", "Invalid project catalog or schema") from None
        raise exc from None
    except FileNotFoundError:
        raise Problem("not_found", "Project not found; select an existing project") from None
    except OSError:
        raise Problem("store_error", "Cannot access the project catalog") from None
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise Problem("corrupt", "Invalid catalog record") from None
