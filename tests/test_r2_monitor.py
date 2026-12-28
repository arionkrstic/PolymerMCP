"""Synthetic journal receipts only; no recommender reruns or experiments."""

import doctest
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from polymermcp.campaign_audit import summarize
from polymermcp.domain import Problem
from polymermcp.journal import CampaignJournal


def campaign(path, direction="minimize"):
    return CampaignJournal(
        path,
        campaign_id="synthetic",
        candidates=[{"id": f"c{i}", "values": {"x": i}, "cost": 1} for i in range(5)],
        parameters={"x": {"lower": 0, "upper": 4, "decimals": 0, "unit": "g"}},
        objective="response",
        direction=direction,
        unit="MPa",
        cost_unit="credits",
        seed=17,
    )


def review(revision, request_id):
    return {"reviewer": "sam", "expected_revision": revision, "request_id": request_id}


def reserve(journal, revision):
    offer = journal.propose(expected_revision=revision, request_id=f"offer_{revision}")
    approval = journal.pending(offer, **review(revision + 1, f"approve_{revision}"))
    return offer["candidate_id"], approval


def test_does_not_open_paths(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(Problem) as error:
        summarize(path)
    assert error.value.detail["fields"] == ["journal"]
    assert not path.exists()


def test_empty_and_review_only_use_one_history(tmp_path, monkeypatch):
    journal = campaign(tmp_path / "run.sqlite")
    empty = summarize(journal)
    assert empty["revision"] == 0 and not any(empty["counts"].values())
    assert empty["provenance"] is empty["unit"] is empty["direction"] is None
    assert empty["best_observed"] is None and empty["best_so_far"] == []
    offer = journal.propose(expected_revision=0, request_id="offer")
    events = journal.events
    reads = 0

    def read_then_advance():
        nonlocal reads
        reads += 1
        history = events()
        journal.pending(offer, **review(1, "concurrent"))
        return history

    monkeypatch.setattr(journal, "snapshot", lambda: pytest.fail("second state read"))
    monkeypatch.setattr(journal, "events", read_then_advance)
    report = summarize(journal)
    assert report["revision"] == 1 and report["pending_ids"] == []
    assert report["trails"]["proposed"][0]["candidate_id"] == offer["candidate_id"]
    assert report["digest"] == events()[0]["digest"]
    assert report["provenance"]["header_digest"] == events()[0]["header_digest"]
    assert reads == 1 and len(events()) == 2


def test_restart_lost_acknowledgements_and_distinct_offers(tmp_path):
    path = tmp_path / "run.sqlite"
    journal = campaign(path)
    first = journal.propose(expected_revision=0, request_id="first")
    second = journal.propose(expected_revision=1, request_id="second")
    key = first["candidate_id"]
    assert key == second["candidate_id"]
    journal.pending(first, **review(2, "approve"))
    journal.record(key, 0, unit="MPa", **review(3, "result"))
    before = journal.events()
    report = summarize(journal)
    again = campaign(path)
    assert again.propose(expected_revision=0, request_id="first") == first
    assert again.pending(first, **review(2, "approve")) == 3
    assert again.record(key, 0, unit="MPa", **review(3, "result")) == 4
    with pytest.raises(Problem) as conflict:
        again.record(key, 1, unit="MPa", **review(3, "result"))
    assert conflict.value.detail["code"] == "request_conflict"
    assert summarize(again) == json.loads(json.dumps(report, allow_nan=False))
    assert before == again.events()
    assert report["counts"] == {
        "proposed": 2,
        "pending": 1,
        "recorded": 1,
        "released": 0,
        "rejected": 0,
    }
    assert report["trails"]["pending"][0]["proposal_revision"] == 1
    assert report["trails"]["recorded"][0]["reservation_revision"] == 3
    assert report["trails"]["recorded"][0]["explicit_binding"] is False
    assert report["best_observed"] == {"revision": 4, "candidate_id": key, "value": 0}
    assert report["pending_ids"] == []


def test_release_reapproval_stale_binding_and_rejection(tmp_path):
    journal = campaign(tmp_path / "run.sqlite")
    key, old = reserve(journal, 0)
    journal.release(key, reservation_revision=old, **review(2, "release"))
    same, current = reserve(journal, 3)
    assert same == key
    with pytest.raises(Problem) as stale:
        journal.record(key, 99, unit="MPa", reservation_revision=old, **review(5, "stale"))
    assert stale.value.detail["code"] == "stale"
    other = journal.propose(expected_revision=5, request_id="other")
    journal.reject(other, **review(6, "reject"))
    assert journal.reject(other, **review(6, "reject")) == 7
    report = summarize(journal)
    assert report["revision"] == 7 and report["pending_ids"] == [key]
    assert report["best_observed"] is None and not report["best_so_far"]
    assert report["trails"]["released"][0]["reservation_revision"] == old
    assert report["trails"]["rejected"][0]["candidate_id"] == other["candidate_id"]
    assert report["counts"]["rejected"] == 1 and not report["trails"]["recorded"]
    journal.record(key, -1, unit="MPa", reservation_revision=current, **review(7, "result"))
    (recorded,) = summarize(journal)["trails"]["recorded"]
    assert recorded["reservation_revision"] == current and recorded["explicit_binding"] is True


@pytest.mark.parametrize(
    ("direction", "winners"), [("minimize", [0, 1, 1, 1]), ("maximize", [0, 0, 2, 2])]
)
def test_best_in_receipt_order_not_proposal_order(tmp_path, direction, winners):
    journal = campaign(tmp_path / "run.sqlite", direction)
    first, _ = reserve(journal, 0)
    second, _ = reserve(journal, 2)
    assert summarize(journal)["pending_ids"] == [first, second]
    observations = []
    revision = 4
    for i, value in enumerate([2, -1, 4, 4]):
        if i < 2:
            key = (second, first)[i]
        else:
            key, revision = reserve(journal, revision)
        revision = journal.record(key, value, unit="MPa", **review(revision, f"r{i}"))
        observations.append({"candidate_id": key, "value": value, "revision": revision})
    report = summarize(journal)
    assert report["objective"] == "response" and report["unit"] == "MPa"
    assert report["direction"] == direction
    bests = [observations[i] for i in winners]
    assert report["best_observed"] == bests[-1]
    assert report["best_so_far"] == [
        {"revision": row["revision"], "best_observed": best}
        for row, best in zip(observations, bests, strict=True)
    ]
    assert [r["best_before"] for r in report["trails"]["recorded"]] == [None, *bests[:-1]]
    assert [p["best_before"] for p in report["trails"]["proposed"]] == [None, None, *bests[1:3]]


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.pop(1),
        lambda rows: rows[0].update(expected_revision=False),
        lambda rows: rows[1].update(expected_revision=0),
        lambda rows: rows[1].update(header_digest="0" * 64),
        lambda rows: rows[2]["args"].pop("value"),
        lambda rows: rows[2]["args"].update(value=True),
        lambda rows: rows[3]["result"].update(version=1),
        lambda rows: rows[1].update(journal_id="other"),
        lambda rows: rows[2].update(request_id=rows[0]["request_id"]),
        lambda rows: rows[2]["args"].update(value=float("inf")),
        lambda rows: rows[2]["args"].update(unit="Pa"),
        lambda rows: rows[2]["args"].update(reservation_revision=1),
        lambda rows: rows[3]["result"].update(direction="maximize"),
    ],
)
def test_inconsistent_receipts_fail_closed(tmp_path, monkeypatch, change):
    journal = campaign(tmp_path / "run.sqlite")
    key, _ = reserve(journal, 0)
    journal.record(key, 2, unit="MPa", **review(2, "result"))
    journal.propose(expected_revision=3, request_id="next")
    rows = journal.events()
    change(rows)
    monkeypatch.setattr(journal, "events", lambda: rows)
    with pytest.raises(Problem) as error:
        summarize(journal)
    assert error.value.detail["fields"] == ["events"]


def test_broken_journal_checksum_is_not_a_partial_report(tmp_path):
    path = tmp_path / "run.sqlite"
    journal = campaign(path)
    reserve(journal, 0)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO events VALUES (3, 'broken', '{}', 'bad')")
    with pytest.raises(Problem) as error:
        summarize(journal)
    assert error.value.detail["code"] == "corrupt"


def test_history_limit_is_not_silent_truncation(tmp_path, monkeypatch):
    journal = campaign(tmp_path / "run.sqlite")
    offer = journal.propose(expected_revision=0, request_id="offer")
    monkeypatch.setattr("polymermcp.campaign_audit._MAX_EVENTS", 1)
    assert summarize(journal)["revision"] == 1
    journal.reject(offer, **review(1, "reject"))
    with pytest.raises(Problem) as error:
        summarize(journal)
    assert error.value.detail["fields"] == ["events"]


def test_documented_example():
    doc = Path(__file__).resolve().parents[1] / "docs" / "monitor.md"
    failed, attempted = doctest.testfile(str(doc), module_relative=False, encoding="utf-8")
    assert attempted and not failed
