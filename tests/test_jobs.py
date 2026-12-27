import json
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event

import pytest

from polymermcp import jobs
from polymermcp.domain import Problem


def unexpected(*args):
    pytest.fail("No job should be eligible")


def test_round_trip(tmp_path):
    queue = jobs.Queue(tmp_path)
    assert not queue.run_one(unexpected)
    payload = {"n": 1, "labels": ["α", None]}
    job = queue.submit("fit", payload, "r1")
    payload.clear()
    assert (tmp_path / "jobs.sqlite").is_file()
    other = jobs.Queue(tmp_path)
    assert other.get(job)["state"] == "queued"
    assert other.submit("fit", {"labels": ["α", None], "n": 1}, "r1") == job
    for kind, data in [("fit", {}), ("other", other.get(job)["payload"])]:
        with pytest.raises(Problem) as err:
            other.submit(kind, data, "r1")
        assert err.value.detail["code"] == "request_conflict"

    def handle(kind, data, cancelled):
        assert kind == "fit" and data == {"n": 1, "labels": ["α", None]}
        assert not cancelled() and cancelled.checkpoint is None
        data.clear()
        return {"value": [1.5, True]}

    assert other.run_one(handle) is True
    queue.cancel(job)
    row = queue.get(job)
    assert row["job_id"] == job and row["kind"] == "fit"
    assert row["state"] == "succeeded" and row["progress"] == 1
    assert row["payload"]["n"] == 1 and row["result"] == {"value": [1.5, True]}
    assert row["error"] is None
    assert queue.submit("fit", row["payload"], "r1") == job
    assert queue.run_one(unexpected) is False


def test_input_boundaries(tmp_path):
    with pytest.raises(Problem):
        jobs.Queue(tmp_path / "absent")
    q = jobs.Queue(tmp_path)
    for method in (q.get, q.cancel):
        with pytest.raises(Problem) as err:
            method("missing")
        assert err.value.detail["code"] == "job_not_found"
    for data in [[], {"x": float("nan")}, {1: "a"}, {"x": (1,)}, {"bad": "\ud800"}]:
        with pytest.raises(Problem):
            q.submit("fit", data, "req")  # type: ignore[arg-type]
    for kind, request in [("echo hi", "a"), ("fit", ""), ("fit", "a" * 97)]:
        with pytest.raises(Problem):
            q.submit(kind, {}, request)
    assert not q.run_one(unexpected)


def test_concurrent_submit_and_claim(tmp_path):
    workers = 6
    barrier = Barrier(workers)

    def submit(_):
        barrier.wait(5)
        return jobs.Queue(tmp_path).submit("fit", {}, "same")

    def claim(_):
        q = jobs.Queue(tmp_path)
        barrier.wait(5)
        return q.run_one(lambda *args: {})

    with ThreadPoolExecutor(workers) as pool:
        ids = set(pool.map(submit, range(workers)))
        assert len(ids) == 1
        assert sum(pool.map(claim, range(workers))) == 1
    assert jobs.Queue(tmp_path).get(ids.pop())["attempt"] == 1


def test_cancellation_holds_slot_and_beats_late_result(tmp_path):
    q = jobs.Queue(tmp_path)
    runner = jobs.Queue(tmp_path)
    first, skip, last = [q.submit("fit", {}, name) for name in ("first", "skip", "last")]
    q.cancel(skip)
    q.cancel(skip)
    assert q.get(skip)["state"] == "cancelled"
    started, release = Event(), Event()
    observed = []

    def handle(kind, payload, cancelled):
        cancelled.report(0.25, {"index": 4})
        started.set()
        if release.wait(5):
            observed.append(cancelled())
            observed.append(cancelled.report(0.75, {"index": 8}))
        return {"late": True}

    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(runner.run_one, handle)
        try:
            assert started.wait(5)
            assert q.get(first)["progress"] == 0.25
            assert not q.run_one(unexpected)
            q.cancel(first)
            assert q.get(first)["cancel_requested"]
            assert q.get(first)["state"] == "running"
            assert not q.run_one(unexpected)
        finally:
            release.set()
        assert running.result()
    assert observed == [True, False]
    row = q.get(first)
    assert row["state"] == "cancelled" and row["result"] is row["error"] is None
    assert row["checkpoint"] == {"index": 4}
    assert q.run_one(lambda *args: {})
    assert q.get(last)["state"] == "succeeded"


def test_retry_backoff_resume_and_limit(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")
    checkpoints = []

    def transient(kind, data, cancelled):
        checkpoints.append(cancelled.checkpoint)
        cancelled.report(0.5, {"step": 10})
        cancelled.report(0.6)
        raise Problem("busy", "Try later", retryable=True)

    for attempt in (1, 2, 3):
        assert q.run_one(transient)
        row = q.get(job)
        assert row["attempt"] == attempt and row["error"]["code"] == "busy"
        assert row["state"] == ("failed" if attempt == 3 else "queued")
        assert not q.run_one(unexpected)
        now += 60
    assert checkpoints == [None, {"step": 10}, {"step": 10}]
    assert not q.run_one(unexpected)


@pytest.mark.parametrize(
    "failure",
    [Problem("bad", "Bad input"), RuntimeError("internal detail"), {"bad": float("inf")}, None],
)
def test_permanent_errors(tmp_path, failure):
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")

    def fail(*args):
        if isinstance(failure, Exception):
            raise failure
        return failure

    assert q.run_one(fail)
    row = q.get(job)
    assert row["state"] == "failed" and row["result"] is None
    assert row["error"]["retryable"] is False
    assert "internal detail" not in json.dumps(row)
    assert not q.run_one(unexpected)


def expire(root):
    with closing(sqlite3.connect(root / "jobs.sqlite")) as db, db:
        assert db.execute("UPDATE jobs SET lease_until=0 WHERE state='running'").rowcount == 1


def test_expiry_alone_fences_completion_and_bounds_recovery(tmp_path):
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")
    seen = []

    def stalled(kind, data, cancelled):
        expire(tmp_path)
        seen.append((cancelled(), cancelled.report(0.5)))
        return {"late": True}

    for attempt in (1, 2, 3):
        assert q.run_one(stalled)
        row = q.get(job)
        assert row["attempt"] == attempt and row["result"] is None
    assert seen == [(True, False)] * 3
    assert not q.run_one(unexpected)
    row = q.get(job)
    assert row["state"] == "failed" and row["error"]["code"] == "lease_expired"


def test_backoff_does_not_block_other_jobs_and_cancel_beats_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_now", lambda: 1000)
    q = jobs.Queue(tmp_path)
    one, two = [q.submit("fit", {"index": i}, f"req{i}") for i in (1, 2)]

    def handle(kind, data, cancelled):
        if data["index"] == 2:
            q.cancel(two)
        raise Problem("busy", "Try later", retryable=True)

    assert q.run_one(handle)
    assert q.run_one(handle)
    assert q.get(one)["state"] == "queued"
    assert q.get(two)["state"] == "cancelled" and q.get(two)["error"] is None
    q.cancel(one)
    assert q.get(one)["state"] == "cancelled" and q.get(one)["error"] is None


def test_invalid_report_does_not_corrupt_checkpoint(tmp_path):
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")

    def handle(kind, data, cancelled):
        assert cancelled.report(0.25, {"step": 1})
        for bad in (float("nan"), True, -1, 1.1):
            with pytest.raises(Problem):
                cancelled.report(bad, {"step": 2})
        with pytest.raises(Problem):
            cancelled.report(0.5, {"step": float("inf")})
        return {}

    assert q.run_one(handle)
    row = q.get(job)
    assert row["state"] == "succeeded" and row["checkpoint"] == {"step": 1}


def test_heartbeat_independent_of_handler_polling(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_HEARTBEAT_SECONDS", 0.02)
    q = jobs.Queue(tmp_path)
    q.submit("fit", {}, "req")
    started, release = Event(), Event()

    def handle(*args):
        started.set()
        release.wait(5)
        return {}

    with ThreadPoolExecutor(1) as pool, closing(sqlite3.connect(tmp_path / "jobs.sqlite")) as db:
        running = pool.submit(q.run_one, handle)
        try:
            assert started.wait(5)
            initial = db.execute("SELECT lease_until FROM jobs").fetchone()[0]
            deadline = time.monotonic() + 3
            while db.execute("SELECT lease_until FROM jobs").fetchone()[0] <= initial:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert not q.run_one(unexpected)
        finally:
            release.set()
        assert running.result()


def test_fenced_worker_cannot_write_into_new_attempt(tmp_path):
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")
    started, release, reclaimed, finish = Event(), Event(), Event(), Event()
    observed = []

    def old(kind, data, cancelled):
        started.set()
        release.wait(5)
        observed.extend([cancelled(), cancelled.report(0.9, {"old": True})])
        return {"old": True}

    def new(kind, data, cancelled):
        cancelled.report(0.3, {"new": True})
        reclaimed.set()
        finish.wait(5)
        return {"new": True}

    with ThreadPoolExecutor(2) as pool:
        stale = pool.submit(q.run_one, old)
        try:
            assert started.wait(5)
            expire(tmp_path)
            current = pool.submit(q.run_one, new)
            assert reclaimed.wait(5)
            release.set()
            assert stale.result()
            assert observed == [True, False]
            row = q.get(job)
            assert row["state"] == "running" and row["attempt"] == 2
            assert row["checkpoint"] == {"new": True} and row["result"] is None
        finally:
            release.set()
            finish.set()
        assert current.result()
    assert q.get(job)["result"] == {"new": True}


@pytest.mark.parametrize("cancel", [True, False])
def test_process_death(tmp_path, cancel):
    q = jobs.Queue(tmp_path)
    job = q.submit("fit", {}, "req")
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from polymermcp.jobs import Queue
def crash(kind, data, cancelled):
    cancelled.report(0.2, {"index": 1})
    os._exit(7)
Queue(Path(sys.argv[1])).run_one(crash)
"""
    src = Path(jobs.__file__).parents[1]
    child = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(src)], check=False, timeout=15
    )
    assert child.returncode == 7
    if cancel:
        q.cancel(job)
    assert not q.run_one(unexpected)
    expire(tmp_path)
    assert q.run_one(lambda k, p, c: c.checkpoint) is not cancel
    row = q.get(job)
    assert row["state"] == ("cancelled" if cancel else "succeeded")
    assert row["result"] == (None if cancel else {"index": 1})


PROTOCOL = {
    "preset": "density_v1",
    "protocol_id": "synthetic",
    "material_id": "test",
    "seed": 5,
    "cores": 1,
    "ram_mib": 512,
    "wall_minutes": 10,
}


def test_queue_validates_density_before_claim(tmp_path):
    q = jobs.Queue(tmp_path)
    with pytest.raises(Problem):
        q.submit("density_v1", PROTOCOL | {"command": "run"}, "req")
    job = q.submit("density_v1", PROTOCOL, "req")
    assert q.run_one(lambda k, p, c: jobs.density_bundle(p, [1.1] * 21))
    assert q.get(job)["result"]["stationarity"]["passed"]


def test_density_bundle():
    samples = [1.0, 1.001] * 20
    bundle = jobs.density_bundle(PROTOCOL, samples)
    samples.clear()
    assert json.loads(json.dumps(bundle, allow_nan=False)) == bundle
    assert bundle["protocol"] == PROTOCOL and len(bundle["density_g_cm3"]) == 40
    assert bundle["stationarity"]["passed"]
    assert "converged" not in bundle
    for trace in [
        [1.0] * 20 + [1.2] * 20,
        [1.0 + i / 1000 for i in range(40)],
        [1.0] * 10 + [1.4] * 20 + [1.0] * 10,
        [1.0] * 20 + [0.95, 1.05] * 10,
    ]:
        assert not jobs.density_bundle(PROTOCOL, trace)["stationarity"]["passed"]


@pytest.mark.parametrize(
    "change",
    [
        {"preset": "tg_v1"},
        {"command": "run"},
        {"protocol_id": "../x"},
        {"seed": True},
        {"cores": 129},
        {"ram_mib": 0},
        {"wall_minutes": 10081},
    ],
)
def test_density_protocol_rejects(change):
    with pytest.raises(Problem):
        jobs.validate_density_protocol(PROTOCOL | change)


@pytest.mark.parametrize(
    "trace",
    [[1.0] * 3, [1.0] * 100_001, [True] * 40, [0] * 40, [float("nan")] * 40, [float("inf")] * 40],
)
def test_density_trace_rejects(trace):
    with pytest.raises(Problem):
        jobs.density_bundle(PROTOCOL, trace)
