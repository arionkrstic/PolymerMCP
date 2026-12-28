from threading import Thread

import pytest

from polymermcp import jobs
from polymermcp.domain import Problem


def test_interrupted_heartbeat_start_does_not_renew_forever(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    monkeypatch.setattr(jobs, "_HEARTBEAT_SECONDS", 0.02)
    threads: list[Thread] = []

    class InterruptedStart(Thread):
        def start(self):
            super().start()
            threads.append(self)
            raise KeyboardInterrupt

    queue = jobs.Queue(tmp_path)
    job = queue.submit("count", {}, "request")
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "Thread", InterruptedStart)
        with pytest.raises(KeyboardInterrupt):
            queue.run_one(lambda *args: pytest.fail("Handler must not start"))

    try:
        threads[0].join(timeout=2)
        assert not threads[0].is_alive()
    finally:
        now += 30
        threads[0].join(timeout=2)
    restarted = jobs.Queue(tmp_path)
    assert restarted.run_one(lambda *args: {"done": True})
    assert restarted.get(job)["result"] == {"done": True}


def test_interrupted_control_cannot_change_resume_point(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    queue = jobs.Queue(tmp_path)
    job = queue.submit("count", {}, "request")
    controls: list[jobs.JobControl] = []

    def interrupt(kind, payload, control):
        controls.append(control)
        control.report(0.25, {"step": 1})
        control.report(0.4)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        queue.run_one(interrupt)
    old = controls[0]
    assert old()
    assert not old.report(0.9, {"step": 9})
    restarted = jobs.Queue(tmp_path)
    assert restarted.get(job)["progress"] == 0.4
    assert not restarted.run_one(lambda *args: pytest.fail("Lease is still live"))
    now += 30
    assert restarted.submit("count", {}, "request") == job
    assert restarted.run_one(lambda kind, payload, control: control.checkpoint)
    row = restarted.get(job)
    assert row["state"] == "succeeded" and row["attempt"] == 2
    assert row["result"] == row["checkpoint"] == {"step": 1}
    assert row["error"] is None and row["progress"] == 1


def test_replayed_interruptions_exhaust_attempts_across_restarts(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    job = jobs.Queue(tmp_path).submit("count", {}, "request")

    def interrupt(kind, payload, control):
        step = (control.checkpoint or {"step": 0})["step"] + 1
        control.report(step / 4, {"step": step})
        raise KeyboardInterrupt

    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            jobs.Queue(tmp_path).run_one(interrupt)
        now += 30
    restarted = jobs.Queue(tmp_path)
    assert restarted.submit("count", {}, "request") == job
    row = restarted.get(job)
    assert row["state"] == "failed" and row["attempt"] == 3
    assert row["checkpoint"] == {"step": 3} and row["progress"] == 0.75
    assert row["result"] is None and row["error"]["code"] == "lease_expired"
    restarted.cancel(job)
    assert not restarted.run_one(lambda *args: pytest.fail("Fourth attempt"))
    assert restarted.get(job) == row


@pytest.mark.parametrize("expired", [False, True])
def test_cancel_at_interruption_or_expiry_is_terminal(tmp_path, monkeypatch, expired):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    queue = jobs.Queue(tmp_path)
    job = queue.submit("count", {}, "request")
    other = jobs.Queue(tmp_path)

    def interrupt(kind, payload, control):
        control.report(0.5, {"step": 2})
        if not expired:
            other.cancel(job)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        queue.run_one(interrupt)
    if expired:
        now += 30
        other.cancel(job)
    restarted = jobs.Queue(tmp_path)
    row = restarted.get(job)
    assert row["state"] == "cancelled" and row["cancel_requested"]
    assert row["attempt"] == 1 and row["progress"] == 0.5
    assert row["checkpoint"] == {"step": 2}
    assert row["result"] is row["error"] is None
    restarted.cancel(job)
    assert restarted.submit("count", {}, "request") == job
    assert not restarted.run_one(lambda *args: pytest.fail("Cancelled job replayed"))
    assert restarted.get(job) == row


def test_late_retry_cannot_reopen_recovered_job(tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    queue = jobs.Queue(tmp_path)
    job = queue.submit("count", {}, "request")
    observations: list[object] = []

    def replacement(kind, payload, control):
        observations.append(control.checkpoint)
        control.report(0.75, {"step": 3})
        return {"owner": "replacement"}

    def original(kind, payload, control):
        nonlocal now
        control.report(0.25, {"step": 1})
        now += 30
        jobs.Queue(tmp_path).run_one(replacement)
        observations.extend([control(), control.report(1, {"step": 4})])
        raise Problem("busy", "Try later", retryable=True)

    assert queue.run_one(original)
    assert observations == [{"step": 1}, True, False]
    row = jobs.Queue(tmp_path).get(job)
    assert row["state"] == "succeeded" and row["attempt"] == 2
    assert row["checkpoint"] == {"step": 3} and row["progress"] == 1
    assert row["result"] == {"owner": "replacement"} and row["error"] is None
