from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from polymermcp.domain import Problem
from polymermcp.jobs import Queue
from polymermcp.store import Project, restore


def test_restore_at_same_path_fences_old_worker(tmp_path):
    root = tmp_path / "project"
    project = Project(root, create=True)
    old = Queue(root)
    job = old.submit("fit", {}, "request")
    project.backup(tmp_path / "snapshot")
    started, release = Event(), Event()
    observed = []

    def stale(kind, payload, control):
        started.set()
        release.wait(10)
        observed.extend([control(), control.report(0.9, {"owner": "old"})])
        return {"owner": "old"}

    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(old.run_one, stale)
        try:
            assert started.wait(5)
            root.rename(tmp_path / "original")
            restore(tmp_path / "snapshot", root)
            restored = Queue(root)

            def current(kind, payload, control):
                # Same job ID and attempt number, but in a different catalog.
                control.report(0.5, {"owner": "new"})
                release.set()
                running.result(timeout=5)
                return {"owner": "new"}

            assert restored.run_one(current)
        finally:
            release.set()
        assert running.result(timeout=5)

    row = restored.get(job)
    assert observed == [True, False]
    assert row["state"] == "succeeded" and row["attempt"] == 1
    assert row["checkpoint"] == row["result"] == {"owner": "new"}

    # A worker loop using the old handle must also leave subsequent jobs alone.
    next_job = restored.submit("fit", {}, "next")
    assert not old.run_one(stale)
    with pytest.raises(Problem) as error:
        old.cancel(next_job)
    assert error.value.detail["code"] == "project_changed"
    assert restored.get(next_job)["state"] == "queued"


def test_lost_worker_does_not_recreate_missing_catalog(tmp_path):
    project = Project(tmp_path / "project", create=True)
    queue = Queue(project.root)
    queue.submit("fit", {}, "request")
    catalog = project.root / "catalog.sqlite3"

    def interrupted(kind, payload, control):
        catalog.rename(tmp_path / "original.sqlite3")
        return {"late": True}

    assert queue.run_one(interrupted)
    assert not catalog.exists()
