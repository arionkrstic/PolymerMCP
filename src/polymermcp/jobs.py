"""Project-local job leases and an offline, data-only density protocol."""

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from math import fsum, sqrt
from os import stat_result
from os.path import samestat
from pathlib import Path
from threading import Event, Thread
from time import time as _now
from typing import Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter, ValidationError

from .domain import Identifier, Problem, Record

_LEASE_SECONDS = 30
_HEARTBEAT_SECONDS = 5
_MAX_ATTEMPTS = 3
_IDENTIFIER = TypeAdapter(Identifier)


def _identifier(value: str) -> str:
    try:
        return _IDENTIFIER.validate_python(value, strict=True)
    except ValidationError:
        raise Problem("invalid_identifier", "Expected a project identifier") from None


def _object(value: dict) -> str:
    """Canonical, lossless JSON objects only (no implicit tuple/key conversions)."""

    def check(item):
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise TypeError
                check(child)
        elif type(item) is list:
            for child in item:
                check(child)
        elif item is not None and type(item) not in (str, bool, int, float):
            raise TypeError

    try:
        if type(value) is not dict:
            raise TypeError
        check(value)
        encoded = json.dumps(
            value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
        )
        encoded.encode("utf-8")
        return encoded
    except (ValueError, TypeError, RecursionError):
        raise Problem("invalid_json", "Expected a finite JSON object") from None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY NOT NULL,
    request_id TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued','running','cancelled','succeeded','failed')),
    attempt INTEGER NOT NULL DEFAULT 0,
    ready_at REAL NOT NULL DEFAULT 0,
    lease_until REAL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    progress REAL NOT NULL DEFAULT 0,
    checkpoint TEXT,
    result TEXT,
    error TEXT,
    CHECK ((state = 'running') = (lease_until IS NOT NULL))
)
"""

# The attempt is a monotonically increasing fence for this job. Never renew or
# publish after expiry, even when nobody has reclaimed the slot yet.
_LIVE = "job_id=? AND attempt=? AND state='running' AND lease_until>?"


class Queue:
    """One durable execution slot per project. Connections are per operation."""

    def __init__(self, root: Path, *, catalog_stat: stat_result | None = None):
        if not root.is_dir():
            raise Problem("invalid_root", "An existing project directory is required")
        catalog = root.resolve() / "catalog.sqlite3"
        self._path = catalog
        if catalog_stat is not None:
            # Fence even the first transaction (including DDL) to the opened Project.
            self._file_stat = catalog_stat
        elif not catalog.exists():
            self._path = catalog.with_name("jobs.sqlite")
        if self._path.is_symlink():
            raise Problem("invalid_root", "The jobs database cannot be a symbolic link")
        with self._db(write=True, initialize=catalog_stat is None) as db:
            if catalog_stat is None:
                self._file_stat = self._path.lstat()
            db.execute(_SCHEMA)
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS one_runner ON jobs(state) WHERE state='running'"
            )
            db.execute("CREATE INDEX IF NOT EXISTS by_state ON jobs(state)")

    @contextmanager
    def _db(self, *, write: bool = False, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        with self._worker_db(write=write, initialize=initialize) as db:
            if db is None:
                raise Problem("project_changed", "Jobs database changed; reopen the queue")
            yield db

    @contextmanager
    def _worker_db(
        self, *, write: bool = False, initialize: bool = False
    ) -> Iterator[sqlite3.Connection | None]:
        """Yield None on lost ownership so workers stop as for an expired lease."""
        # A restored snapshot can reuse both job ID and attempt. Fence the actual
        # database file too, and never recreate a missing file on worker access.
        mode = "rwc" if initialize and self._path.name == "jobs.sqlite" else "rw"
        try:
            connection = sqlite3.connect(
                f"{self._path.as_uri()}?mode={mode}", uri=True, isolation_level=None
            )
        except sqlite3.OperationalError:
            if initialize or self._path.exists():
                raise
            yield None
            return
        with closing(connection) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            try:
                same = initialize or samestat(self._file_stat, self._path.lstat())
            except FileNotFoundError:
                same = False
            yield db if same else None

    def submit(self, kind: str, payload: dict, request_id: str) -> str:
        kind, request_id = _identifier(kind), _identifier(request_id)
        if (
            kind == "fit"
            and isinstance(payload, dict)
            and payload.get("request", request_id) != request_id
        ):
            raise Problem("request_conflict", "Fit job must match the recorded request")
        if kind == "density_v1":
            payload = validate_density_protocol(payload)
        data = _object(payload)
        with self._db(write=True) as db:
            row = db.execute(
                "SELECT job_id,kind,payload,attempt,cancel_requested,lease_until "
                "FROM jobs WHERE request_id=?",
                (request_id,),
            ).fetchone()
            if row:
                if (kind, data) != (row["kind"], row["payload"]):
                    raise Problem("request_conflict", "Request ID already used for different input")
                # The service starts a worker only if the replayed job is queued.
                self._recover_expired(db, row, _now())
                return row["job_id"]
            job_id = uuid4().hex
            db.execute(
                "INSERT INTO jobs(job_id,request_id,kind,payload) VALUES(?,?,?,?)",
                (job_id, request_id, kind, data),
            )
            return job_id

    def get(self, job_id: str) -> dict:
        with self._db() as db:
            row = db.execute(
                "SELECT job_id,state,kind,payload,result,error,progress,checkpoint,attempt,"
                "cancel_requested FROM jobs WHERE job_id=?",
                (_identifier(job_id),),
            ).fetchone()
        if not row:
            raise Problem("job_not_found", "Unknown job")
        result = dict(row)
        for key in ("payload", "result", "error", "checkpoint"):
            if result[key] is not None:
                result[key] = json.loads(result[key])
        result["cancel_requested"] = bool(row["cancel_requested"])
        return result

    def cancel(self, job_id: str) -> None:
        self._cancel(job_id)

    def _cancel(self, job_id: str) -> bool:
        """Return whether cancellation freed an expired slot with pending work."""
        with self._db(write=True) as db:
            # A running handler still occupies the slot until it exits or loses its lease.
            row = db.execute(
                "SELECT state,lease_until FROM jobs WHERE job_id=?", (_identifier(job_id),)
            ).fetchone()
            if not row:
                raise Problem("job_not_found", "Unknown job")
            if row["state"] == "queued" or (
                row["state"] == "running" and row["lease_until"] <= _now()
            ):
                db.execute(
                    "UPDATE jobs SET state='cancelled',cancel_requested=1,"
                    "lease_until=NULL,error=NULL,result=NULL WHERE job_id=?",
                    (job_id,),
                )
                return row["state"] == "running" and self._has_queued(db)
            if row["state"] == "running":
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE job_id=?", (job_id,))
            return False

    @staticmethod
    def _settle(
        db: sqlite3.Connection,
        row: sqlite3.Row,
        now: float,
        result: str | None,
        failure: Problem | None,
        *,
        expired: bool = False,
    ) -> None:
        """Called only with the current row under the writer lock."""
        ready_at = now
        error = None
        if row["cancel_requested"]:
            state, result = "cancelled", None
        elif failure is None:
            if result is None:
                # Interrupted or never dispatched: leave recovery to lease expiry.
                return
            state = "succeeded"
        else:
            try:
                error = _object(failure.detail)
            except Problem:
                failure = Problem("handler_error", "Invalid handler error")
                error = _object(failure.detail)
            state = "failed"
            if failure.detail.get("retryable") is True and row["attempt"] < _MAX_ATTEMPTS:
                state = "queued"
                if not expired:
                    ready_at += 2 ** (row["attempt"] - 1)
        db.execute(
            "UPDATE jobs SET state=?,result=?,error=?,lease_until=NULL,ready_at=?,"
            "progress=CASE WHEN ?='succeeded' THEN 1 ELSE progress END WHERE job_id=?",
            (state, result, error, ready_at, state, row["job_id"]),
        )

    def _recover_expired(self, db: sqlite3.Connection, row: sqlite3.Row, now: float) -> bool:
        if row["lease_until"] is None or row["lease_until"] > now:
            return False
        failure = Problem("lease_expired", "Worker lease expired", retryable=True)
        self._settle(db, row, now, None, failure, expired=True)
        return True

    @staticmethod
    def _has_queued(db: sqlite3.Connection) -> bool:
        return db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone() is not None

    @staticmethod
    def _active(db: sqlite3.Connection) -> sqlite3.Row | None:
        return db.execute(
            "SELECT job_id,attempt,cancel_requested,lease_until FROM jobs WHERE state='running'"
        ).fetchone()

    def _recover_for_poll(self) -> bool | None:
        """Return None if unchanged; only the poll releasing the slot can request a wake."""
        with self._db(write=True) as db:
            active = self._active(db)
            if active is None or not self._recover_expired(db, active, _now()):
                return None
            return self._has_queued(db)

    def _retry_delay(self) -> float | None:
        """After a missed claim, wait for the slot or the first deferred retry."""
        with self._worker_db() as db:
            if db is None:
                return None
            deadline = db.execute(
                "SELECT coalesce((SELECT lease_until FROM jobs WHERE state='running'),"
                "(SELECT min(ready_at) FROM jobs WHERE state='queued'))"
            ).fetchone()[0]
        if deadline is None:
            return None
        return min(_LEASE_SECONDS, max(0.0, deadline - _now()))

    def _claim(self) -> sqlite3.Row | None:
        with self._worker_db(write=True) as db:
            if db is None:
                return None
            now = _now()
            active = self._active(db)
            if active and not self._recover_expired(db, active, now):
                return None
            return db.execute(
                "UPDATE jobs SET state='running',attempt=attempt+1,lease_until=?,error=NULL "
                "WHERE rowid=(SELECT rowid FROM jobs WHERE state='queued' AND ready_at<=? "
                "ORDER BY rowid LIMIT 1) RETURNING job_id,attempt,kind,payload,checkpoint",
                (now + _LEASE_SECONDS, now),
            ).fetchone()

    def run_one(self, handler: Callable[[str, dict, "JobControl"], dict]) -> bool:
        """Run at most one attempt; True means claimed, not necessarily succeeded."""
        job = self._claim()
        if job is None:
            return False
        control = JobControl(self, job)
        heartbeat = Thread(target=control._heartbeat, daemon=True)
        result, failure = None, None
        try:
            heartbeat.start()
            if not control():
                try:
                    result = _object(handler(job["kind"], json.loads(job["payload"]), control))
                except Problem as exc:
                    failure = exc
                except Exception:  # noqa: BLE001 - never persist unexpected handler details.
                    failure = Problem("handler_error", "Job handler failed")
        finally:
            # Thread.start itself can be interrupted after launching the thread.
            control._stop.set()
            if heartbeat.is_alive():
                heartbeat.join()
            # Honor committed cancellation even when an interrupt propagates.
            self._finish(control, result, failure)
        return True

    def _finish(self, control: "JobControl", result: str | None, failure: Problem | None) -> None:
        with self._worker_db(write=True) as db:
            if db is None:
                return
            now = _now()
            current = db.execute(
                f"SELECT job_id,attempt,cancel_requested FROM jobs WHERE {_LIVE}",
                (*control._fence, now),
            ).fetchone()
            if current:
                self._settle(db, current, now, result, failure)


class JobControl:
    """Callable cancellation predicate with attempt-scoped checkpoint updates."""

    def __init__(self, queue: Queue, job: sqlite3.Row):
        self._queue = queue
        self._stop = Event()
        self._fence = job["job_id"], job["attempt"]
        self.checkpoint = json.loads(job["checkpoint"]) if job["checkpoint"] else None

    def __call__(self) -> bool:
        if self._stop.is_set():
            return True
        with self._queue._worker_db() as db:
            if db is None:
                return True
            row = db.execute(
                f"SELECT cancel_requested FROM jobs WHERE {_LIVE}", (*self._fence, _now())
            ).fetchone()
            return row is None or bool(row["cancel_requested"])

    def report(self, progress: float, checkpoint: dict | None = None) -> bool:
        """Persist a fraction and optional resume data; False means stop work."""
        if type(progress) not in (int, float) or not 0 <= progress <= 1:
            raise Problem("invalid_progress", "Progress must be a fraction from zero to one")
        data = None if checkpoint is None else _object(checkpoint)
        with self._queue._worker_db(write=True) as db:
            if db is None or self._stop.is_set():
                return False
            updated = db.execute(
                "UPDATE jobs SET progress=?,checkpoint=coalesce(?,checkpoint) "
                f"WHERE {_LIVE} AND cancel_requested=0",
                (progress, data, *self._fence, _now()),
            )
            return updated.rowcount == 1

    def _heartbeat(self) -> None:
        while not self._stop.wait(_HEARTBEAT_SECONDS):
            try:
                with self._queue._worker_db(write=True) as db:
                    if db is None or self._stop.is_set():
                        return
                    now = _now()
                    updated = db.execute(
                        f"UPDATE jobs SET lease_until=? WHERE {_LIVE}",
                        (now + _LEASE_SECONDS, *self._fence, now),
                    )
                    if not updated.rowcount:
                        return
            except sqlite3.OperationalError:
                # A temporary lock can clear. If not, the fence expires on its own.
                continue


class _DensityProtocol(Record):
    preset: Literal["density_v1"]
    material_id: Identifier
    protocol_id: Identifier
    seed: int = Field(ge=1, le=2147483647)
    cores: int = Field(ge=1, le=128)
    ram_mib: int = Field(ge=1, le=524288)
    wall_minutes: int = Field(ge=1, le=10080)


def validate_density_protocol(protocol: dict) -> dict:
    """Validate the density_v1 subset of poly_simulate, excluding request_id."""
    try:
        return _DensityProtocol.model_validate(protocol).model_dump(mode="json")
    except ValidationError:
        raise Problem("invalid_protocol", "Expected a bounded density_v1 protocol") from None


def density_bundle(protocol: dict, density_g_cm3: list[float]) -> dict:
    """Package supplied, evenly spaced production samples; no simulation or equilibration inference."""
    protocol = validate_density_protocol(protocol)
    if type(density_g_cm3) is not list or not 20 <= len(density_g_cm3) <= 100_000:
        raise Problem("invalid_trace", "Expected 20 to 100000 density samples")
    samples = density_g_cm3.copy()
    if any(type(x) not in (int, float) or not 1e-6 <= x <= 100 for x in samples):
        raise Problem("invalid_trace", "Expected densities in [1e-6, 100] g/cm³")

    n = len(samples)
    mean = fsum(samples) / n
    blocks = [samples[i * n // 4 : (i + 1) * n // 4] for i in range(4)]
    means = [fsum(block) / len(block) for block in blocks]
    deviations = [
        sqrt(fsum((x - avg) ** 2 for x in block) / len(block))
        for block, avg in zip(blocks, means, strict=True)
    ]
    spread = (max(means) - min(means)) / mean
    variability = (max(deviations) - min(deviations)) / mean
    # Least-squares slope versus sample index, rescaled to the full record.
    center = (n - 1) / 2
    slope = fsum((i - center) * (x - mean) for i, x in enumerate(samples)) / (n * (n * n - 1) / 12)
    drift = abs(slope) * (n - 1) / mean
    tolerance = 0.01
    return {
        "format": "density_bundle_v1",
        "protocol": protocol,
        "density_g_cm3": samples,
        "stationarity": {
            "block_means_g_cm3": means,
            "block_stddev_g_cm3": deviations,
            "relative_block_range": spread,
            "relative_stddev_range": variability,
            "relative_linear_drift": drift,
            "tolerance": tolerance,
            "passed": max(spread, variability, drift) <= tolerance,
        },
    }
