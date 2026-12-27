"""Read-only integrity checks for an existing project catalog."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from os.path import samestat
from pathlib import Path
from stat import S_ISREG

from . import store
from .domain import Problem


class _Snapshot(store.Project):
    """Bind Project._verify to the audit transaction without opening or migrating again."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._id = store._identity(db)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        if write:
            raise Problem("store_error", "Audit is read-only")
        yield self._db

    def check_links(self) -> None:
        # _verify checks bytes and parent order. Also bind the declared raw digests
        # to exactly the direct artifact parents, including repeated inputs.
        for (document,) in self._db.execute("SELECT document FROM runs"):
            record = json.loads(document)
            parents = record["parents"]
            if "id" in record or not isinstance(parents, list):
                raise Problem("corrupt", "Invalid run manifest")
            artifacts = record["metadata"]["artifacts"]
            expected = {parent for parent in parents if parent.startswith("art_")}
            if (
                not isinstance(artifacts, dict)
                or artifacts.keys() != expected
                or any(
                    not isinstance(digest, str) or store._artifact_id(self._id, digest) != parent
                    for parent, digest in artifacts.items()
                )
            ):
                raise Problem("corrupt", "Artifact manifest mismatch")


def audit_project(root: Path) -> dict:
    """Verify and count one committed snapshot; never initialize a project or queue."""
    try:
        path = Path(root).resolve() / store._CATALOG
        original = path.lstat()
        if not S_ISREG(original.st_mode):
            raise Problem("invalid_project", "Catalog must be a project-local file")
        if not original.st_size:
            raise Problem("corrupt", "Empty project catalog")
        with store._connect(path, "ro") as db:
            # Even mode=ro can create WAL sidecars. Without an existing pair,
            # disable shared-memory initialization, not SQLite's file locks.
            if not all(path.with_name(path.name + s).is_file() for s in ("-wal", "-shm")):
                db.execute("PRAGMA locking_mode=EXCLUSIVE")
            # Surface invalid UTF-8 as a decoding failure, not a SQLite error quoting data.
            db.text_factory = bytes.decode
            db.execute("BEGIN")
            version = store._schema(db)
            if version != store._SCHEMA:
                raise Problem("unsupported_schema", "Audit requires the current catalog schema")
            project = _Snapshot(db)
            project._verify()
            project.check_links()
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise Problem("corrupt", "Catalog foreign key check failed")
            counts = {
                "runs": db.execute("SELECT count(*) FROM runs").fetchone()[0],
                "artifacts": db.execute("SELECT count(*) FROM artifacts").fetchone()[0],
                "jobs": 0,
            }
            if db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='jobs' AND type='table'"
            ).fetchone():
                counts["jobs"] = db.execute("SELECT count(*) FROM jobs").fetchone()[0]
            if not samestat(original, path.lstat()):
                raise Problem(
                    "project_changed", "Project changed during audit; retry", retryable=True
                )
            return {
                "ok": True,
                "schema_version": version,
                "counts": counts,
                "limits": [
                    "Checks parent links, not identifiers embedded in run data.",
                    "Jobs are counted only. No scientific replay or authenticity check.",
                ],
            }
    except Problem as exc:
        if not isinstance(exc.__cause__, sqlite3.DatabaseError):
            raise
        code = getattr(exc.__cause__, "sqlite_errorcode", 0)
        if code == sqlite3.SQLITE_IOERR_LOCK or code & 0xFF == sqlite3.SQLITE_READONLY:
            raise Problem(
                "store_error",
                "Cannot obtain a read-only snapshot; for WAL, retry with a connection open",
                retryable=True,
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
