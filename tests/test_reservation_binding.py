"""Synthetic approvals, delayed submissions and pre-binding SQLite receipts."""

import sqlite3
from contextlib import closing

import pytest

from polymermcp.domain import Problem
from polymermcp.journal import CampaignJournal, _append


def _journal(path, ids=("A",)):
    return CampaignJournal(
        path,
        "synthetic",
        [{"id": key, "values": {"x": i / 10}, "cost": 1} for i, key in enumerate(ids, 1)],
        parameters={"x": {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"}},
        objective="response",
        direction="maximize",
        unit="score",
        cost_unit="credits",
        seed=17,
    )


def _review(revision, request_id):
    return {"expected_revision": revision, "request_id": request_id, "reviewer": "sam"}


def _approve(journal, revision):
    offer = journal.propose(expected_revision=revision, request_id=f"offer_{revision}")
    approval = journal.pending(offer, **_review(revision + 1, f"approve_{revision}"))
    assert offer["review_only"] is True
    return approval


@pytest.mark.parametrize("operation", ["record", "release"])
def test_reapproval_requires_exact_approval_even_at_current_revision(tmp_path, operation):
    path = tmp_path / "review.sqlite"
    journal = _journal(path)
    first = _approve(journal, 0)
    assert journal.release("A", **_review(first, "cancel")) == 3
    second = _approve(journal, 3)
    again = _journal(path)
    assert again.release("A", **_review(first, "cancel")) == 3
    before = again.snapshot()

    def submit(client, **binding):
        request = _review(second, "finish")
        if operation == "record":
            return client.record("A", 1.5, unit="score", **request, **binding)
        return client.release("A", **request, **binding)

    with pytest.raises(Problem):
        submit(again)
    for wrong in (first, second - 1, True, float(second), str(second)):
        with pytest.raises(Problem):
            submit(again, reservation_revision=wrong)
    assert again.snapshot() == before
    (pending,) = before["pending"]
    assert pending["reservation_revision"] == second
    assert pending["review_only"] is False
    assert submit(again, reservation_revision=second) == 6
    restarted = _journal(path)
    assert submit(restarted, reservation_revision=second) == 6
    with pytest.raises(Problem) as conflict:
        submit(restarted, reservation_revision=first)
    assert conflict.value.detail["code"] == "request_conflict"
    events = restarted.events()
    assert events[-1]["args"]["reservation_revision"] == second
    assert events[3]["result"]["review_only"] is True
    assert events[4]["args"]["proposal"] == events[3]["result"]
    state = restarted.snapshot()
    assert not state["pending"]
    if operation == "record":
        assert state["completed"][0]["review_only"] is False
    else:
        assert not state["completed"]


def test_binding_is_per_candidate_not_the_latest_journal_revision(tmp_path):
    journal = _journal(tmp_path / "review.sqlite", ("A", "B"))
    first = _approve(journal, 0)
    key = journal.snapshot()["pending"][0]["candidate_id"]
    journal.release(key, **_review(first, "cancel"))
    second = _approve(journal, 3)
    other = _approve(journal, 5)
    a, b = journal.snapshot()["pending"]
    assert a["candidate_id"] == key and a["reservation_revision"] == second
    assert b["reservation_revision"] == other
    with pytest.raises(Problem):
        journal.release(key, reservation_revision=other, **_review(other, "release"))
    assert journal.release(key, reservation_revision=second, **_review(other, "release")) == 8
    assert journal.record(b["candidate_id"], 1, unit="score", **_review(8, "tell")) == 9


def test_first_approval_allows_omission_but_not_wrong_revision(tmp_path):
    journal = _journal(tmp_path / "review.sqlite")
    approval = _approve(journal, 0)
    request = _review(approval, "tell")
    with pytest.raises(Problem):
        journal.record("A", 1, unit="score", reservation_revision=approval - 1, **request)
    assert journal.record("A", 1, unit="score", **request) == 3
    assert journal.record("A", 1, unit="score", **request) == 3


@pytest.mark.parametrize("operation", ["record", "release"])
def test_legacy_unbound_receipt_after_reapproval_replays_and_retries(tmp_path, operation):
    path = tmp_path / "old.sqlite"
    journal = _journal(path)
    journal.release("A", **_review(_approve(journal, 0), "cancel"))
    assert _approve(journal, 3) == 5
    args = {"candidate_id": "A", "reviewer": "sam"}
    if operation == "record":
        args.update(value=1.5, unit="score")
    entry = {"operation": operation, "args": args, "result": 6}
    previous = journal.events()[-1]["digest"]
    with closing(sqlite3.connect(path)) as db, db:
        _append(db, previous, 6, "old", entry)

    restarted = _journal(path)
    assert getattr(restarted, operation)(**args, expected_revision=5, request_id="old") == 6
    assert restarted.events()[-1]["args"] == args
    assert restarted.snapshot()["revision"] == 6
    if operation == "release":
        approval = _approve(restarted, 6)
        with pytest.raises(Problem):
            restarted.record("A", 2, unit="score", **_review(approval, "new"))
    else:
        assert restarted.snapshot()["completed"][0]["review_only"] is False
