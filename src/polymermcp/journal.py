"""Local, single-campaign SQLite journal. No execution or optional recommenders."""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import TypeAdapter, ValidationError

from . import __version__
from .design import Campaign
from .domain import Identifier, Problem

_IDENTIFIER = TypeAdapter(Identifier)
_FORMAT = 1
_NEW = object()  # A stored JSON null is not a request for a fresh recommendation.


def _identifier(value: str) -> str:
    try:
        return _IDENTIFIER.validate_python(value, strict=True)
    except ValidationError as exc:
        raise Problem("invalid_input", "Expected an identifier") from exc


def _json(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise Problem("invalid_input", "Expected finite JSON data") from exc


def _digest(previous: str, revision: int, request_id: str, payload: str) -> str:
    # Link each receipt to the original configuration and all preceding receipts.
    return hashlib.sha256(_json([previous, revision, request_id, payload]).encode()).hexdigest()


def _append(db, previous, revision, request_id, entry):
    payload = _json(entry)
    digest = _digest(previous, revision, request_id, payload)
    db.execute("INSERT INTO events VALUES (?,?,?,?)", (revision, request_id, payload, digest))


def _initialize(db, pin):
    db.execute("""CREATE TABLE events (
        revision INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL,
        payload TEXT NOT NULL, digest TEXT NOT NULL
    )""")
    for action in ("UPDATE", "DELETE"):
        db.execute(f"""CREATE TRIGGER prevent_{action} BEFORE {action} ON events
            BEGIN SELECT RAISE(ABORT, 'append only'); END""")
    # REPLACE can otherwise implicitly delete a row without firing DELETE triggers.
    db.execute("""CREATE TRIGGER append_only BEFORE INSERT ON events
        WHEN NEW.revision != COALESCE((SELECT MAX(revision) FROM events), -1) + 1
          OR EXISTS (SELECT 1 FROM events WHERE request_id=NEW.request_id)
        BEGIN SELECT RAISE(ABORT, 'append only'); END""")
    _append(db, "", 0, "", {"journal_id": uuid4().hex, "pin": pin})


class _Replay(Campaign):
    """Transaction-local Campaign. Never retain a mutated instance across commits."""

    def __init__(self, config: dict, journal_id: str):
        super().__init__(**config)
        self.journal_id = journal_id
        self.issued: dict[int, dict] = {}
        self.approvals: dict[str, list[int]] = {}
        self.rejected: list[str] = []

    def apply(self, revision: int, operation: str, args: dict, saved=_NEW) -> dict | int:
        if operation == "propose":
            preset = args["preset"]
            if preset not in ("random", "maximin", "optimizer"):
                raise Problem("unavailable", "Expected a built-in campaign preset")
            if saved is _NEW:
                proposal = self.ask(preset) | {"journal_id": self.journal_id, "revision": revision}
            else:
                # Validate against the pinned, feasible table without rerunning selection.
                key = saved.get("candidate_id") if isinstance(saved, dict) else None
                if (
                    not isinstance(key, str)
                    or key not in self._space
                    or key in self.rejected
                    or key in self._pending
                    or key in self._completed
                    or _json(saved.get("values")) != _json(self._space[key].values)
                    or saved.get("campaign_id") != self._config.campaign_id
                    or saved.get("journal_id") != self.journal_id
                    or saved.get("preset") != preset
                    or type(saved.get("revision")) is not int
                    or saved["revision"] != revision
                    or type(saved.get("version")) is not int
                    or saved["version"] != self._version
                    or saved.get("review_only") is not True
                ):
                    raise Problem("corrupt", "Invalid saved campaign proposal")
                proposal = saved
                self._offers[preset] = {
                    k: v for k, v in saved.items() if k not in ("journal_id", "revision")
                }
            self.issued[revision] = proposal
            return proposal

        if saved is not _NEW and (type(saved) is not int or saved != revision):
            raise Problem("corrupt", "Journal receipt does not match its revision")
        _identifier(args["reviewer"])
        if operation in ("pending", "reject"):
            proposal = args["proposal"]
            issued = proposal.get("revision") if isinstance(proposal, dict) else None
            if type(issued) is not int or _json(proposal) != _json(self.issued.get(issued)):
                raise Problem("invalid_input", "Expected an unmodified proposal from this journal")
            self.reserve({k: v for k, v in proposal.items() if k not in ("journal_id", "revision")})
            key = proposal["candidate_id"]
            if operation == "pending":
                self.approvals.setdefault(key, []).append(revision)
            else:
                # reserve validates the review and invalidates every outstanding offer.
                # Exclude this ID without inventing an observation or a distance anchor.
                del self._pending[key]
                self._ids.remove(key)
                self.rejected.append(key)
        elif operation in ("record", "release"):
            key = _identifier(args["candidate_id"])
            if key not in self._pending:
                raise Problem("invalid_input", "Expected a pending candidate")
            approvals = self.approvals[key]
            if "reservation_revision" in args:
                binding = args["reservation_revision"]
                if type(binding) is not int:
                    raise Problem(
                        "invalid_input", "Expected an integer revision", ["reservation_revision"]
                    )
                if binding != approvals[-1]:
                    raise Problem("stale", "Reservation has changed", ["reservation_revision"])
            elif saved is _NEW and len(approvals) > 1:
                # Legacy receipts lacked a binding, even after release and reapproval.
                raise Problem(
                    "invalid_input",
                    "Supply reservation_revision from the pending approval",
                    ["reservation_revision"],
                )
            if operation == "record":
                self.tell(
                    key,
                    args["value"],
                    unit=args["unit"],
                    reviewer=args["reviewer"],
                    version=self._version,
                )
            else:
                del self._pending[key]
                self._advance()
        else:
            raise Problem("corrupt", "Unknown journal operation")
        self.issued.clear()
        return revision


class CampaignJournal:
    """One local file per campaign; reopen with the same Campaign options.

    Each new request advances revision (including review-only proposals), not
    necessarily Campaign.version. Retry with identical arguments and request ID.
    Keep the revision returned by pending() with the experiment. Pass it as
    reservation_revision to record() or release(); only the first reservation
    of a candidate allows omission. expected_revision tracks the journal instead.
    Supply a stable constraint_id for a fixed feasible predicate; it is checked
    over the entire rounded table on every open, never serialized or imported.

    Example with synthetic Campaign keyword arguments in ``config``::

        j = CampaignJournal("review.sqlite", **config)
        p = j.propose(expected_revision=0, request_id="offer")
        # Only after human approval:
        r = j.pending(p, reviewer="sam", expected_revision=p["revision"], request_id="approve")
        j.record(p["candidate_id"], 0.42, unit=p["unit"], reviewer="sam",
                 reservation_revision=r, expected_revision=r, request_id="result")
    """

    def __init__(
        self,
        path: str | Path,
        campaign_id: str,
        candidates: list[dict],
        *,
        parameters: dict[str, dict],
        objective: str,
        direction: str,
        unit: str,
        cost_unit: str,
        seed: int,
        feasible: Callable[[dict[str, float]], bool] | None = None,
        constraint_id: str | None = None,
    ):
        if (feasible is None) != (constraint_id is None) or (
            feasible is not None and not callable(feasible)
        ):
            raise Problem("invalid_input", "Supply feasible and its constraint_id together")
        if constraint_id is not None:
            _identifier(constraint_id)
        campaign = Campaign(
            campaign_id,
            candidates,
            parameters=parameters,
            objective=objective,
            direction=direction,
            unit=unit,
            cost_unit=cost_unit,
            seed=seed,
            feasible=feasible,
        )
        self._config = campaign._config.model_dump()
        # Parameter order affects the optimizer's matrix, even with sorted JSON keys.
        self._pin = {
            "format": _FORMAT,
            "polymermcp": __version__,
            "numpy": np.__version__,
            "config": self._config,
            "parameter_order": list(self._config["parameters"]),
            "constraint_id": constraint_id,
            "rounded": {k: c.values for k, c in campaign._space.items()},
        }
        self._path = Path(path).absolute()
        self._identity: str | None = None
        with self._db(write=True, create=True) as db:
            if not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                _initialize(db, self._pin)
            self._load(db)

    @contextmanager
    def _db(self, *, write=False, create=False) -> Iterator[sqlite3.Connection]:
        if self._path.is_symlink():
            raise Problem("invalid_input", "Expected a local journal file, not a symbolic link")
        uri = self._path.as_uri() + ("?mode=rwc" if create else "?mode=rw")
        try:
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        except sqlite3.Error as exc:
            busy = getattr(exc, "sqlite_errorcode", 0) & 255 in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            )
            raise Problem(
                "journal_error", "Cannot access campaign journal", retryable=busy
            ) from exc

    def _restore(self, header) -> _Replay:
        if not header or header[:2] != (0, "") or header[3] != _digest("", 0, "", header[2]):
            raise Problem("corrupt", "Missing or damaged journal header")
        entry = json.loads(header[2])
        identity = entry["journal_id"]
        if self._identity is not None and self._identity != identity:
            raise Problem("journal_changed", "Journal identity changed")
        if _json(entry["pin"]) != _json(self._pin):
            raise Problem("incompatible", "Campaign configuration or version changed")
        self._identity = identity
        state = _Replay(self._config, identity)
        if {k: c.values for k, c in state._space.items()} != self._pin["rounded"]:
            raise Problem("incompatible", "Rounded campaign table changed")
        return state

    def _load(self, db) -> tuple[_Replay, list[dict], str]:
        history: list[dict] = []
        sql = "SELECT revision, request_id, payload, digest FROM events ORDER BY revision"
        # A traceback retaining an unfinished cursor can keep SQLite's read lock alive.
        with closing(db.execute(sql)) as rows:
            header = rows.fetchone()
            state = self._restore(header)
            previous = header[3]
            provenance = {
                "journal_id": state.journal_id,
                "campaign_id": self._config["campaign_id"],
                "header_digest": previous,
                "format": self._pin["format"],
                "polymermcp": self._pin["polymermcp"],
                "numpy": self._pin["numpy"],
                "constraint_id": self._pin["constraint_id"],
            }
            for index, (revision, request_id, payload, digest) in enumerate(rows, 1):
                if revision != index or digest != _digest(previous, revision, request_id, payload):
                    raise Problem("corrupt", "Broken journal sequence or checksum")
                previous = digest
                entry = json.loads(payload)
                state.apply(revision, entry["operation"], entry["args"], entry["result"])
                history.append(
                    {
                        **entry,
                        **provenance,
                        "expected_revision": revision - 1,
                        "revision": revision,
                        "request_id": request_id,
                        "digest": digest,
                    }
                )
        return state, history, previous

    def snapshot(self) -> dict:
        """Detached journal state, including reservation_revision on each pending item."""
        with self._db() as db:
            state, history, _ = self._load(db)
            snapshot = state.snapshot()
            for item in snapshot["pending"]:
                item["reservation_revision"] = state.approvals[item["candidate_id"]][-1]
            return snapshot | {
                "journal_id": state.journal_id,
                "revision": len(history),
                "proposals": list(state.issued.values()),
                "rejected": state.rejected,
            }

    def events(self) -> list[dict]:
        """Ordered requests and receipts; header_digest pins identity, config and versions."""
        with self._db() as db:
            return self._load(db)[1]

    def _submit(
        self,
        operation: str,
        expected_revision: int,
        request_id: str,
        *,
        reservation_revision: int | None = None,
        **args,
    ):
        # Use the same plain text for lookup, checksum and SQLite parameter binding.
        request_id = _identifier(request_id)
        if type(expected_revision) is not int or expected_revision < 0:
            raise Problem("invalid_input", "Expected a nonnegative integer revision")
        # Keep omitted bindings byte-compatible with legacy requests for exact retries.
        if reservation_revision is not None:
            args["reservation_revision"] = reservation_revision
        request = _json(args)
        frozen = json.loads(request)
        # JSON stringifies integer mapping keys; never silently change a reviewed name.
        if frozen != args:
            raise Problem("invalid_input", "Expected JSON arguments with string keys")
        with self._db(write=True) as db:
            state, history, previous = self._load(db)
            for event in history:
                if event["request_id"] == request_id:
                    if (
                        event["operation"] != operation
                        or event["expected_revision"] != expected_revision
                        or _json(event["args"]) != request
                    ):
                        raise Problem(
                            "request_conflict", "Request ID already used for different input"
                        )
                    return event["result"]
            if expected_revision != len(history):
                raise Problem("stale", "Review the current journal revision", ["expected_revision"])
            revision = expected_revision + 1
            result = state.apply(revision, operation, frozen)
            entry = {"operation": operation, "args": frozen, "result": result}
            _append(db, previous, revision, request_id, entry)
            return result

    def propose(self, preset: str = "maximin", *, expected_revision: int, request_id: str) -> dict:
        """Log a review-only offer; no reservation, measurement or execution."""
        return self._submit("propose", expected_revision, request_id, preset=preset)

    def pending(
        self, proposal: dict, *, reviewer: str, expected_revision: int, request_id: str
    ) -> int:
        """Accept an exact outstanding offer after review; return the new revision."""
        return self._submit(
            "pending", expected_revision, request_id, proposal=proposal, reviewer=reviewer
        )

    def record(
        self,
        candidate_id: str,
        value: float,
        *,
        unit: str,
        reviewer: str,
        expected_revision: int,
        request_id: str,
        reservation_revision: int | None = None,
    ) -> int:
        """Record one human-supplied result for the approved reservation."""
        return self._submit(
            "record",
            expected_revision,
            request_id,
            candidate_id=candidate_id,
            reservation_revision=reservation_revision,
            value=value,
            unit=unit,
            reviewer=reviewer,
        )

    def release(
        self,
        candidate_id: str,
        *,
        reviewer: str,
        expected_revision: int,
        request_id: str,
        reservation_revision: int | None = None,
    ) -> int:
        """Cancel a reservation, returning its candidate to the free pool."""
        return self._submit(
            "release",
            expected_revision,
            request_id,
            candidate_id=candidate_id,
            reservation_revision=reservation_revision,
            reviewer=reviewer,
        )

    def reject(
        self, proposal: dict, *, reviewer: str, expected_revision: int, request_id: str
    ) -> int:
        """Permanently exclude an outstanding offer without measuring it."""
        return self._submit(
            "reject", expected_revision, request_id, proposal=proposal, reviewer=reviewer
        )
