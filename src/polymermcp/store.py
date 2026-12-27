"""Project-local, append-only run and artifact catalog. See docs/store.md."""

import hashlib
import json
import re
import shutil
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from os.path import samestat
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import __version__
from .domain import Problem

_CATALOG = "catalog.sqlite3"
_CHECKSUM = "catalog.sha256"
_SCHEMA = 2
_RUNS = "SELECT id, kind, request_id, document FROM runs"


@contextmanager
def _connect(path: Path, mode: str) -> Iterator[sqlite3.Connection]:
    try:
        uri = f"{path.as_uri()}?mode={mode}"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db, db:
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("PRAGMA temp_store = MEMORY")
            yield db
    except sqlite3.Error as exc:
        primary_code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        busy = primary_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
        raise Problem("store_error", "Catalog operation failed", retryable=busy) from exc


def _schema(db: sqlite3.Connection) -> int:
    return db.execute("PRAGMA user_version").fetchone()[0]


def _migrate(db: sqlite3.Connection, new: bool) -> None:
    # Individual statements: executescript would commit the surrounding transaction.
    version = _schema(db)
    if version == 0 and new:
        db.execute("CREATE TABLE project (id TEXT PRIMARY KEY NOT NULL)")
        db.execute("INSERT INTO project VALUES (?)", (uuid4().hex,))
        db.execute("CREATE TABLE artifacts (id TEXT PRIMARY KEY NOT NULL, raw BLOB NOT NULL)")
        db.execute("PRAGMA user_version = 1")
        version = 1
    if version == 1:
        db.execute("""CREATE TABLE runs (
            id TEXT PRIMARY KEY NOT NULL,
            kind TEXT NOT NULL,
            request_id TEXT UNIQUE,
            document TEXT NOT NULL
        )""")
        db.execute("CREATE INDEX runs_by_kind ON runs(kind)")
        db.execute("PRAGMA user_version = 2")
    elif version != _SCHEMA:
        raise Problem("unsupported_schema", "Unsupported project catalog version")

    # Check the required columns before committing, without loading any payloads.
    db.execute("SELECT id, raw FROM artifacts LIMIT 0")
    db.execute(_RUNS + " LIMIT 0")


def _create_catalog(path: Path) -> None:
    # Don't expose SQLite's empty file between connect() and the first schema commit.
    with TemporaryDirectory(dir=path.parent) as staging:
        catalog = Path(staging) / _CATALOG
        with _connect(catalog, "rwc") as db:
            db.execute("BEGIN IMMEDIATE")
            _migrate(db, new=True)
        # Never let SQLite recover another catalog's pages into the new project.
        sidecars = ("-wal", "-shm", "-journal")
        if any(path.with_name(path.name + suffix).exists() for suffix in sidecars):
            if path.exists():
                return  # Another creator already published a catalog and started writing.
            raise Problem("invalid_project", "Found SQLite sidecars without a project catalog")
        # Queue switches databases as soon as the catalog exists.
        if (path.parent / "jobs.sqlite").exists():
            raise Problem("invalid_project", "Choose a directory without a standalone queue")
        try:
            if sys.platform == "win32":
                catalog.rename(path)
            else:
                path.hardlink_to(catalog)  # POSIX rename would overwrite another creator.
        except FileExistsError:
            pass  # Open and validate the winning catalog normally.


def _identity(db: sqlite3.Connection) -> str:
    rows = db.execute("SELECT id FROM project LIMIT 2").fetchall()
    if len(rows) != 1 or not re.fullmatch("[0-9a-f]{32}", str(rows[0][0])):
        raise Problem("corrupt", "Invalid project identity")
    return rows[0][0]


def _json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _validate(value: object) -> None:
    # The standard encoder silently coerces tuples and non-string dictionary keys.
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError
            _validate(item)
    elif type(value) is list:
        for item in value:
            _validate(item)
    elif value is not None and type(value) not in (str, int, float, bool):
        raise ValueError


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _artifact_id(project_id: str, sha256: str) -> str:
    return "art_" + _digest(f"{project_id}:{sha256}")


def _check_artifact(project_id: str, artifact_id: str, raw: bytes) -> str:
    if not isinstance(raw, bytes):
        raise Problem("corrupt", "Invalid artifact bytes")
    digest = hashlib.sha256(raw).hexdigest()
    if _artifact_id(project_id, digest) != artifact_id:
        raise Problem("corrupt", "Artifact digest mismatch")
    return digest


def _artifact(db: sqlite3.Connection, project_id: str, artifact_id: str) -> tuple[bytes, str]:
    row = db.execute("SELECT raw FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
    if row is None:
        raise Problem("not_found", "Artifact not found in this project")
    return row[0], _check_artifact(project_id, artifact_id, row[0])


def _decode(project_id: str, row: tuple | None) -> dict:
    if row is None:
        raise Problem("not_found", "Run not found in this project")
    run_id, kind, request_id, document = row
    if not isinstance(document, str) or run_id != "run_" + _digest(document):
        raise Problem("corrupt", "Run digest mismatch")
    record = json.loads(document)
    meta = record["metadata"]
    if (
        meta["project_id"] != project_id
        or meta["request_id"] != request_id
        or record["kind"] != kind
        or meta["data_sha256"] != _digest(_json(record["data"]))
    ):
        raise Problem("corrupt", "Run manifest mismatch")
    return {"id": run_id, **record}


def _run(db: sqlite3.Connection, project_id: str, run_id: str) -> dict:
    return _decode(project_id, db.execute(_RUNS + " WHERE id = ?", (run_id,)).fetchone())


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,96}", value):
        raise Problem("invalid_id", "Invalid identifier")


class Project:
    """A handle to one project; connections and transactions last one operation."""

    def __init__(self, root: Path, create: bool = False):
        self.root = Path(root).resolve()
        path = self.root / _CATALOG
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if not create:
                raise FileNotFoundError(path)
            _create_catalog(path)
        if path.is_symlink():
            raise Problem("invalid_project", "Catalog must be a project-local file")
        self._catalog_stat = path.stat()
        with _connect(path, "rw") as db:
            db.execute("BEGIN IMMEDIATE")
            _migrate(db, new=False)
            self._id = _identity(db)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        path = self.root / _CATALOG
        with _connect(path, "rw") as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            # A restored snapshot has the same project ID but can lack later requests.
            if (
                not samestat(self._catalog_stat, path.lstat())
                or _schema(db) != _SCHEMA
                or _identity(db) != self._id
            ):
                raise Problem("project_changed", "Project identity or schema changed; reopen it")
            yield db

    def is_empty(self) -> bool:
        with self._transaction() as db:
            if db.execute(
                "SELECT EXISTS(SELECT 1 FROM runs) OR EXISTS(SELECT 1 FROM artifacts)"
            ).fetchone()[0]:
                return False
            # Queue creates its table lazily, independently of runs and artifacts.
            if db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='jobs' AND type='table'"
            ).fetchone():
                return db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone() is None
            return True

    def stage(self, raw: bytes) -> str:
        if not isinstance(raw, bytes):
            raise Problem("invalid_artifact", "Expected bytes")
        artifact_id = _artifact_id(self._id, hashlib.sha256(raw).hexdigest())
        with self._transaction(write=True) as db:
            inserted = db.execute(
                "INSERT INTO artifacts(id, raw) VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                (artifact_id, raw),
            )
            if not inserted.rowcount:
                _artifact(db, self._id, artifact_id)
        return artifact_id

    def read(self, artifact_id: str) -> bytes:
        _identifier(artifact_id)
        with self._transaction() as db:
            return _artifact(db, self._id, artifact_id)[0]

    def put(
        self,
        kind: str,
        data: dict,
        *,
        parents: Iterable[str] = (),
        evidence: str = "derived",
        request_id: str | None = None,
    ) -> str:
        """Append a run, or replay the exact same request without adding a revision."""
        if request_id is not None:
            _identifier(request_id)
        if not all(isinstance(s, str) and s.strip() for s in (kind, evidence)):
            raise Problem("invalid_run", "Expected nonempty kind and evidence labels")
        if not isinstance(parents, Iterable) or isinstance(
            parents, (str, bytes, dict, set, frozenset)
        ):
            raise Problem("invalid_run", "Expected ordered parent identifiers")
        parent_ids = list(parents)
        for parent in parent_ids:
            _identifier(parent)
        intent = {"kind": kind, "data": data, "parents": parent_ids, "evidence": evidence}
        try:
            if type(data) is not dict:
                raise ValueError
            _validate(intent)
            canonical = _json(intent)
            canonical.encode()
        except (ValueError, RecursionError) as exc:
            raise Problem("invalid_run", "Expected a finite UTF-8 JSON object") from exc

        with self._transaction(write=True) as db:
            if request_id is not None:
                row = db.execute(_RUNS + " WHERE request_id = ?", (request_id,)).fetchone()
                if row is not None:
                    prior = _decode(self._id, row)
                    if _json({k: prior[k] for k in intent}) != canonical:
                        raise Problem(
                            "request_conflict", "Request ID already used for a different run"
                        )
                    return prior["id"]

            artifacts = {}
            for parent in parent_ids:
                if parent.startswith("art_"):
                    artifacts[parent] = _artifact(db, self._id, parent)[1]
                else:
                    _run(db, self._id, parent)
            record = json.loads(canonical)
            record["metadata"] = {
                "project_id": self._id,
                "event_id": uuid4().hex,
                "request_id": request_id,
                "created_at": datetime.now(UTC).isoformat(),
                "actor": "local",
                "version": __version__,
                "schema_version": _SCHEMA,
                "environment": {
                    "python": sys.version.split()[0],
                    "platform": sys.platform,
                    "sqlite": sqlite3.sqlite_version,
                },
                "data_sha256": _digest(_json(record["data"])),
                "artifacts": artifacts,
            }
            document = _json(record)
            run_id = "run_" + _digest(document)
            db.execute(
                "INSERT INTO runs(id, kind, request_id, document) VALUES (?, ?, ?, ?)",
                (run_id, kind, request_id, document),
            )
            return run_id

    def get(self, id: str) -> dict:
        _identifier(id)
        with self._transaction() as db:
            return _run(db, self._id, id)

    def list(self, kind: str, limit: int = 100, offset: int = 0) -> list[dict]:
        if not isinstance(kind, str) or not kind.strip():
            raise Problem("invalid_run", "Expected a nonempty kind")
        if any(type(n) is not int or not 0 <= n <= 2**63 - 1 for n in (limit, offset)):
            raise Problem("invalid_page", "Expected nonnegative integer limit and offset")
        with self._transaction() as db:
            rows = db.execute(
                _RUNS + " WHERE kind = ? ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (kind, limit, offset),
            )
            return [_decode(self._id, row) for row in rows]

    def _verify(self) -> None:
        with self._transaction() as db:
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise Problem("corrupt", "Catalog integrity check failed")
            known = set()
            for artifact_id, raw in db.execute("SELECT id, raw FROM artifacts"):
                _check_artifact(self._id, artifact_id, raw)
                known.add(artifact_id)
            for row in db.execute(_RUNS + " ORDER BY rowid"):
                record = _decode(self._id, row)
                if not known.issuperset(record["parents"]):
                    raise Problem("corrupt", "Missing or out-of-order parent")
                known.add(record["id"])

    def backup(self, destination: Path) -> None:
        """Publish a consistent SQLite snapshot plus a whole-file checksum."""
        with _publish(destination) as temp:
            path = temp / _CATALOG
            with self._transaction() as db, _connect(path, "rwc") as snapshot:
                db.backup(snapshot)
            Project(temp)._verify()
            (temp / _CHECKSUM).write_bytes(_checksum(path))


def _checksum(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii")


@contextmanager
def _publish(destination: Path) -> Iterator[Path]:
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temp = Path(staging)
        yield temp
        # mkdir, unlike POSIX directory rename, cannot replace an existing empty directory.
        destination.mkdir()
        # A standalone Queue can claim the directory as soon as it becomes visible.
        if any(destination.iterdir()):
            raise FileExistsError(destination)
        try:
            if (temp / _CHECKSUM).exists():
                (temp / _CHECKSUM).rename(destination / _CHECKSUM)
            (temp / _CATALOG).rename(destination / _CATALOG)
        except OSError:
            (destination / _CHECKSUM).unlink(missing_ok=True)
            destination.rmdir()
            raise


def restore(source: Path, destination: Path) -> None:
    """Verify and restore a backup directory into a new project directory."""
    source = Path(source)
    with _publish(destination) as temp:
        path = temp / _CATALOG
        # A backup opened for writing can have committed changes outside the checksum.
        wal = source / f"{_CATALOG}-wal"
        if wal.exists() and wal.stat().st_size:
            raise Problem("corrupt", "Backup has a nonempty write-ahead log")
        shutil.copyfile(source / _CATALOG, path)
        with (source / _CHECKSUM).open("rb") as stream:
            if stream.read(65) != _checksum(path):
                raise Problem("corrupt", "Backup checksum mismatch")
        Project(temp)._verify()
