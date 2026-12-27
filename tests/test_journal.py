"""Synthetic, local review workflows; no experiments or optional backends."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from polymermcp.design import Campaign
from polymermcp.domain import Problem
from polymermcp.journal import CampaignJournal


def config(**changes):
    return {
        "campaign_id": "synthetic",
        "candidates": [
            {"id": str(i), "values": {"x": i / 10 + 0.01}, "cost": 2.5} for i in range(1, 10)
        ],
        "parameters": {"x": {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"}},
        "objective": "response",
        "direction": "minimize",
        "unit": "score",
        "cost_unit": "credits",
        "seed": 17,
    } | changes


def review(revision, request):
    return {"expected_revision": revision, "request_id": request, "reviewer": "reviewer_1"}


def test_restart_after_tell_and_lost_replies(tmp_path):
    path = tmp_path / "run.sqlite"
    first = CampaignJournal(path, **config())
    offer = first.propose(expected_revision=0, request_id="offer")
    assert offer["revision"] == 1 and offer["version"] == 0 and offer["review_only"] is True
    assert first.snapshot()["pending"] == []
    assert first.pending(offer, **review(1, "accept")) == 2
    candidate = offer["candidate_id"]
    assert first.record(candidate, 0.42, unit="score", **review(2, "result")) == 3
    state = first.snapshot()
    again = CampaignJournal(path, **config())
    assert again.snapshot() == state
    assert state["revision"] == 3 and state["version"] == 2 and not state["pending"]
    (done,) = state["completed"]
    assert (done["candidate_id"], done["value"], done["reviewer"]) == (
        candidate,
        0.42,
        "reviewer_1",
    )
    assert again.propose(expected_revision=0, request_id="offer") == offer
    assert again.pending(offer, **review(1, "accept")) == 2
    assert again.record(candidate, 0.42, unit="score", **review(2, "result")) == 3
    for attempt in (
        lambda: again.record(candidate, 0.43, unit="score", **review(2, "result")),
        lambda: again.propose(expected_revision=3, request_id="offer"),
        lambda: again.release(candidate, **review(2, "result")),
    ):
        with pytest.raises(Problem) as error:
            attempt()
        assert error.value.detail["code"] == "request_conflict"
    history = again.events()
    assert [e["operation"] for e in history] == ["propose", "pending", "record"]
    assert [e["expected_revision"] for e in history] == [0, 1, 2]
    assert {e["journal_id"] for e in history} == {offer["journal_id"]}
    assert {e["campaign_id"] for e in history} == {"synthetic"}
    assert len({e["header_digest"] for e in history}) == 1
    assert len({e["digest"] for e in history}) == 3
    assert again.snapshot() == state
    assert again.propose(expected_revision=3, request_id="next")["candidate_id"] != candidate
    assert first.snapshot() == again.snapshot()


def test_competing_instances_and_exact_retry(tmp_path):
    path = tmp_path / "race.sqlite"
    gate = Barrier(4)

    def writer(i):
        journal = CampaignJournal(path, **config())
        gate.wait(timeout=10)
        offer = journal.propose(expected_revision=0, request_id="same")
        gate.wait(timeout=10)
        try:
            return journal.pending(offer, **review(1, f"accept_{i}"))
        except Problem as exc:
            return exc.detail["code"]

    def measure(i):
        journal = CampaignJournal(path, **config())
        (item,) = journal.snapshot()["pending"]
        gate.wait(timeout=10)
        try:
            return journal.record(item["candidate_id"], i, unit="score", **review(2, f"tell_{i}"))
        except Problem as exc:
            return exc.detail["code"]

    with ThreadPoolExecutor(4) as pool:
        for call, revision in ((writer, 2), (measure, 3)):
            results = list(pool.map(call, range(4)))
            assert results.count(revision) == 1 and results.count("stale") == 3
    journal = CampaignJournal(path, **config())
    assert len(journal.events()) == 3
    assert len(journal.snapshot()["completed"]) == 1


def test_interrupted_append_rolls_back_after_tell(tmp_path, monkeypatch):
    path = tmp_path / "run.sqlite"
    journal = CampaignJournal(path, **config())
    offer = journal.propose(expected_revision=0, request_id="offer")
    journal.pending(offer, **review(1, "accept"))
    before = journal.snapshot()
    connect = sqlite3.connect

    class Interrupted(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql.lstrip().upper().startswith("INSERT"):
                raise KeyboardInterrupt
            return cursor

    def record(j):
        return j.record(offer["candidate_id"], 4, unit="score", **review(2, "tell"))

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=Interrupted))
        with pytest.raises(KeyboardInterrupt):
            record(journal)
    restarted = CampaignJournal(path, **config())
    assert journal.snapshot() == restarted.snapshot() == before
    assert record(restarted) == record(journal) == 3


@pytest.mark.parametrize("preset", ["random", "maximin", "optimizer"])
def test_preset_matches_campaign_across_restarts(tmp_path, preset):
    reference = Campaign(**config())
    path = tmp_path / "run.sqlite"
    for i in range(5):
        journal = CampaignJournal(path, **config())
        offer = journal.propose(preset, expected_revision=i * 3, request_id=f"ask_{i}")
        direct = reference.ask(preset)
        assert {k: offer[k] for k in direct} == direct
        assert offer["candidate_id"] not in {
            m["candidate_id"] for m in journal.snapshot()["completed"]
        }
        version = reference.reserve(direct)
        revision = journal.pending(offer, **review(i * 3 + 1, f"accept_{i}"))
        key, value = offer["candidate_id"], offer["values"]["x"] ** 2
        reference.tell(key, value, unit="score", reviewer="reviewer_1", version=version)
        journal.record(key, value, unit="score", **review(revision, f"result_{i}"))
        assert journal.snapshot()["completed"] == reference.snapshot()["completed"]


def test_release_reopens_reject_excludes(tmp_path):
    path = tmp_path / "run.sqlite"
    cfg = config(candidates=config()["candidates"][:1])
    journal = CampaignJournal(path, **cfg)
    offer = journal.propose(expected_revision=0, request_id="one")
    journal.pending(offer, **review(1, "accept"))
    key = offer["candidate_id"]
    with pytest.raises(Problem, match="exhausted"):
        journal.propose(expected_revision=2, request_id="two")
    assert journal.release(key, **review(2, "cancel")) == 3
    again = CampaignJournal(path, **cfg)
    assert again.release(key, **review(2, "cancel")) == 3
    with pytest.raises(Problem):
        again.record(key, 2, unit="score", **review(3, "invalid"))
    second = again.propose(expected_revision=3, request_id="two")
    assert second["candidate_id"] == key
    with pytest.raises(Problem):
        again.pending(offer, **review(4, "stale"))
    assert again.reject(second, **review(4, "decline")) == 5
    assert journal.reject(second, **review(4, "decline")) == 5
    state = CampaignJournal(path, **cfg).snapshot()
    assert state["rejected"] == [key] and not state["completed"] and not state["pending"]
    with pytest.raises(Problem, match="exhausted"):
        journal.propose(expected_revision=5, request_id="three")


def test_pinned_identity_constraints_and_append_only_history(tmp_path, monkeypatch):
    path = tmp_path / "run.sqlite"
    options = config(feasible=lambda v: v["x"] <= 0.9, constraint_id="limit_v1")
    journal = CampaignJournal(path, **options)
    offer = journal.propose(expected_revision=0, request_id="one")
    for change in (
        {"campaign_id": "different"},
        {"unit": "new"},
        {"seed": 18},
        {"constraint_id": "v2"},
        {"feasible": lambda v: v["x"] < 0.9},
    ):
        with pytest.raises(Problem):
            CampaignJournal(path, **(options | change))
    with monkeypatch.context() as patch:
        patch.setattr("polymermcp.journal.__version__", "different")
        with pytest.raises(Problem):
            CampaignJournal(path, **options)
    other = CampaignJournal(tmp_path / "other.sqlite", **options)
    other.propose(expected_revision=0, request_id="one")
    with pytest.raises(Problem):
        other.pending(offer, **review(1, "foreign"))
    with closing(sqlite3.connect(path)) as db:
        for sql in ("DELETE FROM events", "UPDATE events SET revision=9 WHERE revision=1"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(sql)
    assert journal.snapshot()["revision"] == 1


def test_replaced_journal_and_broken_event_chain_fail_closed(tmp_path):
    path = tmp_path / "one.sqlite"
    original = CampaignJournal(path, **config())
    replacement = tmp_path / "two.sqlite"
    other = CampaignJournal(replacement, **config())
    other.propose(expected_revision=0, request_id="ask")
    replacement.replace(path)
    with pytest.raises(Problem) as error:
        original.propose(expected_revision=1, request_id="wrong_file")
    assert error.value.detail["code"] == "journal_changed"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO events VALUES (2, 'broken', '{}', 'bad')")
    with pytest.raises(Problem) as error:
        CampaignJournal(path, **config())
    assert error.value.detail["code"] == "corrupt"


def test_review_cannot_change_string_parameter_name_to_integer(tmp_path):
    cfg = config(
        parameters={"1": config()["parameters"]["x"]},
        candidates=[{"id": "a", "values": {"1": 0.5}, "cost": 1}],
    )
    journal = CampaignJournal(tmp_path / "run.sqlite", **cfg)
    offer = journal.propose(expected_revision=0, request_id="ask")
    changed = offer | {"values": {1: 0.5}}
    with pytest.raises(Problem):
        journal.pending(changed, **review(1, "accept"))
    assert journal.pending(offer, **review(1, "accept")) == 2
    with pytest.raises(Problem):
        journal.pending(changed, **review(1, "accept"))


def test_invalid_input_does_not_append_or_consume_request(tmp_path):
    journal = CampaignJournal(tmp_path / "run.sqlite", **config())
    for revision, request, preset in (
        (False, "ok", "random"),
        (0, " ", "random"),
        (0, "ok", "baybe"),
    ):
        with pytest.raises(Problem):
            journal.propose(preset, expected_revision=revision, request_id=request)
    offer = journal.propose(expected_revision=0, request_id="ok")
    for changed in ({"review_only": 1}, {"values": {"x": True}}, {"revision": True}, {"seed": 9}):
        with pytest.raises(Problem):
            journal.pending(offer | changed, **review(1, "accept"))
    with pytest.raises(Problem):
        journal.reject(offer, **(review(1, "accept") | {"reviewer": ""}))
    journal.pending(offer, **review(1, "accept"))
    key = offer["candidate_id"]
    for value, unit in ((False, "score"), (float("nan"), "score"), (1, "other"), ("1", "score")):
        with pytest.raises(Problem):
            journal.record(key, value, unit=unit, **review(2, "tell"))
    assert len(journal.events()) == 2
    assert journal.record(key, 1, unit="score", **review(2, "tell")) == 3
