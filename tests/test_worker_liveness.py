"""Deterministic worker handoffs, using only temporary synthetic projects."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from polymermcp import jobs, service
from polymermcp.domain import Problem
from polymermcp.store import Project, restore


@pytest.fixture
def study(tmp_path, monkeypatch):
    project = Project(tmp_path / "study", create=True)
    root = project.root
    launches = []
    monkeypatch.setattr(service, "start", launches.append)
    csv = (Path(__file__).parents[1] / "examples/synthetic.csv").read_text(encoding="utf8")
    source = service.call(
        root,
        "poly_stage",
        {"request_id": "source", "csv": csv, "standard": True, "evidence": "synthetic"},
    )["result"]
    table = service.call(
        root, "poly_ingest", {"request_id": "table", "format": "iupac_v1", **source}
    )

    def submit(key):
        args = {
            "request_id": key,
            "table_id": table["run_id"],
            "pair": {"m1_id": "A", "m2_id": "B"},
            "weighting": "uniform",
            "bootstrap": 1,
            "seed": 1,
        }
        return service.call(root, "poly_fit", args)["result"]["job_id"]

    return project, submit, launches


@pytest.mark.parametrize("cancel", [True, False])
def test_second_worker_waits_for_dead_owner(study, monkeypatch, cancel):
    project, submit, launches = study
    root = project.root
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    queue = jobs.Queue(root)
    first = submit("first")
    assert queue._claim()["job_id"] == first  # process died before starting its heartbeat
    now += 7
    second = submit("second")
    waits = []

    def wait(delay):
        nonlocal now
        assert not waits and delay == jobs._LEASE_SECONDS - 7
        waits.append(delay)
        if cancel:
            status = service.call(root, "poly_cancel", {"request_id": "stop", "job_id": first})
            assert status["result"]["state"] == "running"
        for _ in range(3):
            status = service.call(root, "poly_job", {"job_id": second})
            assert status["result"]["state"] == "queued"
        assert queue.get(second)["attempt"] == 0
        now += delay

    monkeypatch.setattr(service, "sleep", wait, raising=False)
    assert service.work(root) == (1 if cancel else 2)
    assert waits and launches == [root, root]
    assert queue.get(first)["state"] == ("cancelled" if cancel else "succeeded")
    assert queue.get(first)["attempt"] == (1 if cancel else 2)
    assert queue.get(second)["state"] == "succeeded"
    assert queue.get(second)["attempt"] == 1


@pytest.mark.parametrize("expired_at_cancel", [False, True])
def test_renewed_owner_bounds_wait_and_late_polls_recover_once(
    study, monkeypatch, expired_at_cancel
):
    project, submit, launches = study
    root = project.root
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    queue = jobs.Queue(root)
    first = submit("first")
    assert queue._claim()["job_id"] == first
    second = submit("second")
    waits = []

    def renew(delay):
        nonlocal now
        assert not waits and delay == jobs._LEASE_SECONDS
        waits.append(delay)
        with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
            db.execute("UPDATE jobs SET lease_until=lease_until+5 WHERE job_id=?", (first,))
        now += delay

    monkeypatch.setattr(service, "sleep", renew, raising=False)
    assert service.work(root) == 0
    assert waits and queue.get(first)["state"] == "running"
    if expired_at_cancel:
        now += 5
    service.call(root, "poly_cancel", {"request_id": "stop", "job_id": first})
    if not expired_at_cancel:
        assert launches == [root, root]
        now += 5
    for _ in range(4):
        service.call(root, "poly_job", {"job_id": second})
    assert launches == [root, root, root]
    assert queue.get(first)["state"] == "cancelled"
    assert service.work(root) == 1
    assert queue.get(second)["state"] == "succeeded"


def test_worker_sleeps_through_retry_backoff(study, monkeypatch):
    project, submit, launches = study
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    job = submit("retry")
    attempts, waits = [], []
    calculate = service.calculate

    def transient(*args):
        attempts.append(now)
        if len(attempts) < 3:
            raise Problem("busy", "Try later", retryable=True)
        return calculate(*args)

    def wait(delay):
        nonlocal now
        assert delay == (1, 2)[len(waits)]
        waits.append(delay)
        now += delay

    monkeypatch.setattr(service, "calculate", transient)
    monkeypatch.setattr(service, "sleep", wait, raising=False)
    assert service.work(project.root) == 3
    assert attempts == [1000, 1001, 1003]
    assert jobs.Queue(project.root).get(job)["state"] == "succeeded"
    assert launches == [project.root]


@pytest.mark.parametrize("queued", [True, False])
def test_restore_between_project_and_queue_open_leaves_catalog_untouched(
    study, tmp_path, monkeypatch, queued
):
    project, submit, _ = study
    if queued:
        submit("pending")
    snapshot = tmp_path / "snapshot"
    project.backup(snapshot)
    root = project.root
    catalog = root / "catalog.sqlite3"
    restored = []

    def open_then_restore(path):
        stale = Project(path)
        root.rename(tmp_path / "old")
        restore(snapshot, root)
        restored.append(catalog.read_bytes())
        return stale

    monkeypatch.setattr(service, "Project", open_then_restore)
    assert service.work(root) == 0
    assert restored == [catalog.read_bytes()]  # no claim, failure record or lazy queue DDL
    assert not (root / "jobs.sqlite").exists()


def test_replay_rejects_wrong_pin_before_publishing(study, monkeypatch):
    project, submit, _ = study
    jid = submit("replay")
    assert service.work(project.root) == 1
    pin = dict(service.pin(), implementation="different")
    monkeypatch.setattr(service, "pin", lambda: pin.copy())
    with pytest.raises(Problem) as exc:
        service.call(project.root, "poly_replay", {"job_id": jid})
    assert exc.value.detail["code"] == "environment_mismatch"
    assert not project.list("analysis")


def test_replay_publishes_only_a_match(study):
    project, submit, _ = study
    root = project.root
    jid = submit("replay")
    assert service.work(root) == 1
    job = {"job_id": jid}
    fit = jobs.Queue(root).get(jid)["result"]
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE jobs SET result=json_set(result,'$.r1',99)")
    mismatch = service.call(root, "poly_replay", job)
    assert mismatch["result"] == {"matched": False, "r1": fit["r1"], "r2": fit["r2"]}
    assert not project.list("analysis")

    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE jobs SET result=?", (service.encode(fit).decode(),))
    match = service.call(root, "poly_replay", job)
    assert match["result"] == {**mismatch["result"], "matched": True}
    assert project.get(match["run_id"])["data"]["fit"] == fit
    assert service.call(root, "poly_result", job)["run_id"] == match["run_id"]
