"""Read-only, revision-ordered audit of one CampaignJournal event history."""

import math
import re

from pydantic import TypeAdapter

from .domain import Identifier, Problem
from .journal import CampaignJournal

_IDENTIFIER = TypeAdapter(Identifier)
_MAX_EVENTS = 10_000
_TRAILS = {
    "propose": "proposed",
    "pending": "pending",
    "record": "recorded",
    "release": "released",
    "reject": "rejected",
}
_PROVENANCE = (
    "journal_id",
    "campaign_id",
    "header_digest",
    "format",
    "polymermcp",
    "numpy",
    "constraint_id",
)


def _require(condition: bool) -> None:
    if not condition:
        raise Problem("corrupt", "Inconsistent campaign event history", ["events"])


def _identifier(value: object) -> str:
    return _IDENTIFIER.validate_python(value, strict=True)


def _label(value: str) -> str:
    _require(isinstance(value, str) and 1 <= len(value) <= 96 and bool(value.strip()))
    return value


def _revision(value: int) -> int:
    _require(type(value) is int and value >= 0)
    return value


def _check_sequence(events: list[dict]) -> dict | None:
    """Check receipt continuity; events() already verifies the stored digest chain."""
    _require(isinstance(events, list))
    if not events:
        return None
    if len(events) > _MAX_EVENTS:
        raise Problem("invalid_input", f"Audit supports at most {_MAX_EVENTS} events", ["events"])
    origin = {key: events[0][key] for key in _PROVENANCE}
    if type(origin["format"]) is not int or origin["format"] != 1:
        raise Problem("incompatible", "Unsupported campaign journal format", ["events"])
    _identifier(origin["campaign_id"])
    _identifier(origin["journal_id"])
    _label(origin["polymermcp"])
    _label(origin["numpy"])
    if origin["constraint_id"] is not None:
        _identifier(origin["constraint_id"])
    _require(re.fullmatch("[0-9a-f]{64}", origin["header_digest"]) is not None)
    requests: set[str] = set()
    for revision, event in enumerate(events, 1):
        request = _identifier(event["request_id"])
        _require(
            _revision(event["revision"]) == revision
            and _revision(event["expected_revision"]) == revision - 1
            and request not in requests
            and type(event["format"]) is int
            and all(event[key] == origin[key] for key in _PROVENANCE)
            and re.fullmatch("[0-9a-f]{64}", event["digest"]) is not None
        )
        requests.add(request)
    return origin


def _summarize(events: list[dict]) -> dict:
    origin = _check_sequence(events)
    trails: dict[str, list[dict]] = {name: [] for name in _TRAILS.values()}
    offers: dict[int, dict] = {}
    pending: dict[str, int] = {}
    closed: set[str] = set()
    objective: str | None = None
    unit: str | None = None
    direction: str | None = None
    version = 0
    best: dict | None = None
    trace: list[dict] = []

    for event in events:
        revision, operation = event["revision"], event["operation"]
        args, result = event["args"], event["result"]
        row: dict = {"revision": revision, "request_id": event["request_id"], "best_before": best}
        if operation == "propose":
            key = _identifier(result["candidate_id"])
            _require(
                _revision(result["revision"]) == revision
                and _revision(result["version"]) == version
                and result["journal_id"] == event["journal_id"]
                and result["campaign_id"] == event["campaign_id"]
                and result["review_only"] is True
                and result["preset"] == args["preset"]
                and key not in pending
                and key not in closed
            )
            if objective is None:
                objective, unit = _label(result["objective"]), _label(result["unit"])
                direction = result["direction"]
                _require(direction in ("minimize", "maximize"))
            _require(
                result["objective"] == objective
                and result["unit"] == unit
                and result["direction"] == direction
            )
            offers[revision] = result
            row["preset"] = _label(result["preset"])
        else:
            _require(_revision(result) == revision)
            row["reviewer"] = _identifier(args["reviewer"])
            if operation in ("pending", "reject"):
                proposal = args["proposal"]
                issued = _revision(proposal["revision"])
                _require(offers[issued] == proposal)
                key = proposal["candidate_id"]
                row["proposal_revision"] = issued
                if operation == "pending":
                    pending[key] = revision
                else:
                    closed.add(key)
            else:
                _require(operation in ("record", "release"))
                key = _identifier(args["candidate_id"])
                approval = pending.pop(key)
                # Older receipts may lack an explicit binding. Report that distinction.
                row["reservation_revision"] = approval
                row["explicit_binding"] = "reservation_revision" in args
                if row["explicit_binding"]:
                    _require(_revision(args["reservation_revision"]) == approval)
            # Any state change invalidates all unreviewed offers, not just this candidate.
            offers.clear()
            version += 1

        if operation == "record":
            value = args["value"]
            _require(args["unit"] == unit and type(value) in (int, float) and math.isfinite(value))
            closed.add(key)
            row["value"] = value
            if (
                best is None
                or (direction == "minimize" and value < best["value"])
                or (direction == "maximize" and value > best["value"])
            ):
                best = {"revision": revision, "candidate_id": key, "value": value}
            trace.append({"revision": revision, "best_observed": best})

        row["candidate_id"] = key
        trails[_TRAILS[operation]].append(row)

    return {
        "revision": len(events),
        "provenance": origin,
        "digest": events[-1]["digest"] if events else None,
        "objective": objective,
        "unit": unit,
        "direction": direction,
        "evidence": "Journal receipts only; recorded responses are not independently verified.",
        "counts": {name: len(rows) for name, rows in trails.items()},
        "trails": trails,
        "pending_ids": list(pending),
        "best_observed": best,
        "best_so_far": trace,
    }


def summarize(journal: CampaignJournal) -> dict:
    """Audit one verified read, without taking a second snapshot or issuing proposals.

    Counts refer to receipts, not unique candidates. Each trail reports the best
    observation strictly before its revision. The trace includes every record,
    retaining the earliest winner on ties. An empty history has no public metadata.
    """
    if not callable(getattr(journal, "events", None)):
        raise Problem("invalid_input", "Expected an open campaign journal", ["journal"])
    try:
        return _summarize(journal.events())
    except Problem:
        raise
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError) as exc:
        raise Problem("corrupt", "Malformed campaign event history", ["events"]) from exc
