"""Synthetic reservation and receipt checks against a local SQLite file."""

import multiprocessing
import sqlite3
from contextlib import closing
from multiprocessing.queues import Queue

import pytest

from polymermcp.domain import Problem
from polymermcp.journal import CampaignJournal, _append


def _journal(path, limit=0.5):
    return CampaignJournal(
        path,
        "synthetic",
        [{"id": "sample", "values": {"x": 0.46}, "cost": 1}],
        parameters={"x": {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"}},
        objective="response",
        direction="maximize",
        unit="score",
        cost_unit="credits",
        seed=17,
        constraint_id="ceiling",
        feasible=lambda values: values["x"] <= limit,
    )


def _review(revision, request_id):
    return {"reviewer": "sam", "expected_revision": revision, "request_id": request_id}


def test_request_id_uses_same_text_for_lookup_digest_and_storage(tmp_path):
    class AdaptedID(str):
        def __conform__(self, protocol):
            if protocol is sqlite3.PrepareProtocol:
                return self.lower()

    path = tmp_path / "review.sqlite"
    offer = _journal(path).propose(expected_revision=0, request_id=AdaptedID("Ask"))
    restarted = _journal(path)
    assert restarted.propose(expected_revision=0, request_id="Ask") == offer
    assert [event["request_id"] for event in restarted.events()] == ["Ask"]
    assert restarted.pending(offer, **_review(1, "ask")) == 2


def test_rounded_feasibility_is_required_on_reopen(tmp_path):
    path = tmp_path / "review.sqlite"
    journal = _journal(path)
    offer = journal.propose(expected_revision=0, request_id="ask")
    assert offer["values"] == {"x": 0.5}
    with pytest.raises(Problem) as error:
        _journal(path, limit=0.47)
    assert error.value.detail["code"] == "infeasible"
    assert _journal(path).pending(offer, **_review(1, "accept")) == 2


@pytest.mark.parametrize("values", [{"x": 0.6}, None])
def test_replay_rejects_infeasible_or_missing_offer_with_valid_checksum(tmp_path, values):
    path = tmp_path / "review.sqlite"
    journal = _journal(path)
    offer = journal.propose(expected_revision=0, request_id="ask")
    first = journal.events()[0]
    # A well-linked receipt is not evidence that its settings belong to the pinned table.
    entry = {
        "operation": "propose",
        "args": first["args"],
        "result": None if values is None else offer | {"revision": 2, "values": values},
    }
    with closing(sqlite3.connect(path)) as db, db:
        _append(db, first["digest"], 2, "another", entry)
    with pytest.raises(Problem) as error:
        _journal(path)
    assert error.value.detail["code"] == "corrupt"


def test_replay_rejects_wrong_reservation_receipt(tmp_path):
    path = tmp_path / "review.sqlite"
    journal = _journal(path)
    offer = journal.propose(expected_revision=0, request_id="ask")
    entry = {
        "operation": "pending",
        "args": {"proposal": offer, "reviewer": "sam"},
        "result": 99,
    }
    with closing(sqlite3.connect(path)) as db, db:
        _append(db, journal.events()[0]["digest"], 2, "accept", entry)
    with pytest.raises(Problem) as error:
        journal.pending(offer, **_review(1, "accept"))
    assert error.value.detail["code"] == "corrupt"


def _reviewer(path, gate, replies, request_id):
    journal = _journal(path)
    gate.wait(timeout=30)
    offer = journal.propose(expected_revision=0, request_id="ask")
    gate.wait(timeout=30)
    try:
        outcome = journal.pending(offer, **_review(1, request_id))
    except Problem as exc:
        outcome = exc.detail["code"]
    gate.wait(timeout=30)
    receipt = journal.record(offer["candidate_id"], 1.5, unit="score", **_review(2, "tell"))
    replies.put((request_id, offer, outcome, receipt))


@pytest.mark.parametrize("second_id", ["accept_a", "accept_b"])
def test_processes_share_ask_and_tell_but_only_one_reservation_wins(tmp_path, second_id):
    path = tmp_path / "review.sqlite"
    ctx = multiprocessing.get_context("spawn")
    gate = ctx.Barrier(2)
    replies: Queue[tuple[str, dict, int | str, int]] = ctx.Queue()
    workers = [
        ctx.Process(target=_reviewer, args=(path, gate, replies, request))
        for request in ("accept_a", second_id)
    ]
    try:
        for worker in workers:
            worker.start()
        results = [replies.get(timeout=60) for _ in workers]
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
        replies.close()

    expected = {2} if second_id == "accept_a" else {2, "stale"}
    assert {result[2] for result in results} == expected
    assert {result[3] for result in results} == {3}
    winner, offer, _, _ = next(result for result in results if result[2] == 2)
    restarted = _journal(path)
    assert results[0][1] == results[1][1]
    assert restarted.propose(expected_revision=0, request_id="ask") == offer
    assert restarted.pending(offer, **_review(1, winner)) == 2
    assert restarted.record("sample", 1.5, unit="score", **_review(2, "tell")) == 3
    with pytest.raises(Problem) as conflict:
        restarted.record("sample", 2.5, unit="score", **_review(2, "tell"))
    assert conflict.value.detail["code"] == "request_conflict"
    with pytest.raises(Problem) as stale:
        restarted.record("sample", 1.5, unit="score", **_review(2, "fresh"))
    assert stale.value.detail["code"] == "stale"
    assert [event["request_id"] for event in restarted.events()] == ["ask", winner, "tell"]
    state = restarted.snapshot()
    assert not state["pending"] and not state["proposals"]
    (completed,) = state["completed"]
    assert (completed["candidate_id"], completed["value"]) == ("sample", 1.5)
