import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from polymermcp import store
from polymermcp.demo import demo
from polymermcp.domain import Problem
from polymermcp.history import recent
from polymermcp.jobs import Queue


def contents(root):
    return {p.name: p.read_bytes() for p in root.iterdir()}


def test_missing_project_is_not_created(tmp_path):
    root = tmp_path / "missing"
    with pytest.raises(Problem) as exc:
        recent(root)
    assert exc.value.detail["code"] == "not_found"
    assert str(root) not in str(exc.value.detail)
    assert not root.exists()


def test_demo_recovers_ids_in_append_order_even_with_identical_times(tmp_path, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 1, 1, tzinfo=tz)

    monkeypatch.setattr(store, "datetime", FixedTime)
    root = tmp_path / "synthetic #1"
    result = demo(root)
    queue = Queue(root)
    expected = []
    for job in (result["refit_job"], result["original_job"]):
        payload = queue.get(job)["payload"]
        table = payload["table_id"]
        expected.append(
            {
                "type": "fit",
                "run_id": payload["request"],
                "table_id": table,
                "job_id": job,
                "state": "succeeded",
                "evidence": "synthetic",
            }
        )
        expected.append(
            {"type": "import", "run_id": table, "table_id": table, "evidence": "synthetic"}
        )
    before = contents(root)
    assert recent(root) == {"items": expected, "next_offset": None}
    first = recent(root, limit=2)
    assert first == {"items": expected[:2], "next_offset": 2}
    assert recent(root, 2, first["next_offset"]) == {"items": expected[2:], "next_offset": None}
    assert recent(root, offset=4) == {"items": [], "next_offset": None}
    assert contents(root) == before


def test_no_queue_initialization_and_live_job_state(tmp_path):
    project = store.Project(tmp_path, create=True)
    before = contents(tmp_path)
    assert recent(tmp_path) == {"items": [], "next_offset": None}
    assert contents(tmp_path) == before

    table = project.put("table", {"rows": ["synthetic input"]}, evidence="synthetic")
    params = {"table_id": table, "evidence": "synthetic"}
    request = project.put("fit_request", params, parents=[table])
    fit = {"type": "fit", "run_id": request, "table_id": table, "evidence": "synthetic"}
    before = contents(tmp_path)
    assert recent(tmp_path, 1) == {"items": [fit], "next_offset": 1}
    assert contents(tmp_path) == before

    queue = Queue(tmp_path)
    job = queue.submit("fit", {**params, "request": request}, request)
    assert recent(tmp_path)["items"][0] == {**fit, "job_id": job, "state": "queued"}
    queue.cancel(job)
    assert recent(tmp_path)["items"][0] == {**fit, "job_id": job, "state": "cancelled"}


@pytest.mark.parametrize(
    "limit,offset", [(0, 0), (101, 0), (True, 0), (1, -1), (1, 2**63), (1, 0.5)]
)
def test_invalid_pages(tmp_path, limit, offset):
    store.Project(tmp_path, create=True)
    with pytest.raises(Problem) as exc:
        recent(tmp_path, limit, offset)
    assert exc.value.detail["code"] == "invalid_page"


def test_closed_wal_does_not_create_sidecars(tmp_path):
    store.Project(tmp_path, create=True)
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = contents(tmp_path)
    assert set(before) == {"catalog.sqlite3"}
    try:
        assert recent(tmp_path) == {"items": [], "next_offset": None}
    except Problem as exc:
        # Some SQLite builds cannot read a closed WAL without creating sidecars.
        assert exc.detail["retryable"] and "read-only" in str(exc)
    assert contents(tmp_path) == before


@pytest.mark.parametrize("field", ["table_id", "evidence"])
def test_do_not_echo_arbitrary_request_fields(tmp_path, field):
    project = store.Project(tmp_path, create=True)
    table = project.put("table", {}, evidence="synthetic")
    params = {"table_id": table, "evidence": "synthetic"}
    params[field] = "synthetic/input.csv"
    project.put("fit_request", params, parents=[table])
    with pytest.raises(Problem) as exc:
        recent(tmp_path)
    assert exc.value.detail["code"] == "corrupt"
    assert params[field] not in str(exc.value.detail)


def test_never_migrates(tmp_path):
    store.Project(tmp_path, create=True)
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite3")) as db, db:
        db.execute("DROP TABLE runs")
        db.execute("PRAGMA user_version = 1")
    before = contents(tmp_path)
    with pytest.raises(Problem) as exc:
        recent(tmp_path)
    assert exc.value.detail["code"] == "unsupported_schema"
    assert contents(tmp_path) == before
