import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime

import pytest

from polymermcp import __version__, store
from polymermcp.domain import Problem


@pytest.fixture
def project(tmp_path):
    return store.Project(tmp_path / "synthetic #1", create=True)


def sql(root, statement):
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        return db.execute(statement).fetchall()


def test_open_and_migrate(tmp_path):
    root = tmp_path / "project"
    with pytest.raises(FileNotFoundError):
        store.Project(root)
    assert not root.exists()
    root.mkdir()
    p = store.Project(root, create=True)
    artifact = p.stage(b"revision one")
    # A v1 catalog held staged bytes, but no runs yet.
    sql(root, "DROP TABLE runs")
    sql(root, "PRAGMA user_version = 1")
    migrated = store.Project(root)
    assert migrated.read(artifact) == b"revision one"
    run = migrated.put("ingest", {}, parents=[artifact])
    assert store.Project(root, create=True).get(run)["parents"] == [artifact]
    assert sql(root, "PRAGMA user_version") == [(2,)]
    sql(root, "PRAGMA user_version = 999")
    with pytest.raises(Problem):
        store.Project(root, create=True)
    assert sql(root, "PRAGMA user_version") == [(999,)]
    with pytest.raises(Problem):
        migrated.put("fit", {})


def test_failed_migration_rolls_back_ddl(project):
    root = project.root
    sql(root, "DROP TABLE runs")
    sql(root, "PRAGMA user_version = 1")
    # Force the final index creation to fail after the runs table is created.
    sql(root, "CREATE INDEX runs_by_kind ON artifacts(id)")
    with pytest.raises(Problem):
        store.Project(root)
    assert sql(root, "PRAGMA user_version") == [(1,)]
    assert not sql(root, "SELECT name FROM sqlite_master WHERE name = 'runs'")
    sql(root, "DROP INDEX runs_by_kind")
    assert store.Project(root).list("table") == []


def test_incomplete_catalog_not_accepted_or_recreated(project):
    sql(project.root, "DROP TABLE artifacts")
    with pytest.raises(Problem):
        store.Project(project.root, create=True)
    assert not sql(project.root, "SELECT name FROM sqlite_master WHERE name = 'artifacts'")


def test_immutable_provenance_and_paging(project):
    p = project
    raw = b"\x00synthetic\xff"
    artifact = p.stage(raw)
    assert p.stage(raw) == artifact
    assert p.read(p.stage(b"")) == b""
    parent = p.put("table", {}, parents=(artifact,), evidence="synthetic")
    data = {"units": "mol", "seed": 42, "method": ["α", 1.25]}
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    run = p.put("fit", data, parents=[parent, artifact], request_id="abc")
    data["method"].clear()
    record = p.get(run)
    assert record["id"] == run
    assert record["data"] == json.loads(canonical)
    assert record["kind"] == "fit" and record["evidence"] == "derived"
    assert record["parents"] == [parent, artifact]
    meta = record["metadata"]
    assert meta["request_id"] == "abc"
    assert meta["version"] == __version__ and meta["schema_version"] == 2
    assert meta["actor"] == "local" and meta["environment"]["python"]
    assert datetime.fromisoformat(meta["created_at"]).utcoffset().total_seconds() == 0
    assert meta["data_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert meta["artifacts"] == {artifact: hashlib.sha256(raw).hexdigest()}
    record["parents"].clear()
    meta.clear()
    second = p.put("fit", {})
    assert p.list("fit", limit=1) == [p.get(second)]
    assert p.list("fit", offset=1) == [p.get(run)]
    assert p.get(run)["parents"] == [parent, artifact]
    assert p.get(parent)["evidence"] == "synthetic"
    assert p.list("other") == []
    for kwargs in ({"limit": -1}, {"offset": -1}, {"limit": True}):
        with pytest.raises(Problem):
            p.list("fit", **kwargs)


def test_request_is_atomic_and_scoped_to_whole_intent(project):
    p = project
    a, b = p.put("source", {}), p.put("source", {})
    intent = {"kind": "fit", "data": {"a": 1, "b": 2}, "parents": [a, b], "request_id": "repeat"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: p.put(**intent), range(8)))
    assert len(set(ids)) == 1
    again = store.Project(p.root)
    assert again.put(**(intent | {"data": {"b": 2, "a": 1}})) == ids[0]
    for change in (
        {"kind": "predict"},
        {"data": {"a": True, "b": 2}},
        {"parents": [b, a]},
        {"evidence": "predicted"},
    ):
        with pytest.raises(Problem) as exc:
            again.put(**(intent | change))
        assert exc.value.detail["code"] == "request_conflict"
    assert again.list("fit") == [p.get(ids[0])]


def test_failed_write_rolls_back_even_after_insert(project):
    sql(
        project.root,
        """CREATE TRIGGER inject AFTER INSERT ON runs
        BEGIN SELECT RAISE(FAIL, 'synthetic failure'); END""",
    )
    with pytest.raises(Problem):
        project.put("fit", {}, request_id="retry")
    assert project.list("fit") == []
    sql(project.root, "DROP TRIGGER inject")
    assert project.put("fit", {"valid": True}, request_id="retry")


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {1: "key"},
        {"nested": [{2: 0}]},
        {"x": (1,)},
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": b""},
    ],
)
def test_reject_lossy_json(project, bad):
    with pytest.raises(Problem):
        project.put("table", bad, request_id="test")
    assert not project.list("table")


def test_no_cross_project_resolution(tmp_path, project):
    other = store.Project(tmp_path / "other", create=True)
    raw = b"same bytes"
    artifact = project.stage(raw)
    run = project.put("table", {}, request_id="a")
    assert other.stage(raw) != artifact
    assert other.put("table", {}, request_id="a") != run
    for foreign in (artifact, run, "../catalog.sqlite3"):
        with pytest.raises(Problem):
            other.read(foreign)
        with pytest.raises(Problem):
            other.get(foreign)
        with pytest.raises(Problem):
            other.put("fit", {}, parents=[foreign], request_id="failed")
    assert not other.list("fit")
    # An open handle must not silently follow a replacement catalog.
    (project.root / "catalog.sqlite3").replace(other.root / "catalog.sqlite3")
    with pytest.raises(Problem):
        other.read(artifact)
    with pytest.raises(Problem):
        other.put("fit", {})


def test_blob_corruption_is_never_silently_repaired(project, tmp_path):
    artifact = project.stage(b"input")
    sql(project.root, "UPDATE artifacts SET raw = x'00'")
    with pytest.raises(Problem):
        project.read(artifact)
    with pytest.raises(Problem):
        project.stage(b"input")
    with pytest.raises(Problem):
        project.put("table", {}, parents=[artifact])
    with pytest.raises(Problem):
        project.backup(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_json_corruption(project):
    run = project.put("fit", {"value": 1}, request_id="r")
    sql(project.root, "UPDATE runs SET document = replace(document, 'derived', 'measured')")
    with pytest.raises(Problem):
        project.get(run)
    with pytest.raises(Problem):
        project.list("fit")
    with pytest.raises(Problem):
        project.put("fit", {"value": 1}, request_id="r")


def test_publication_failure_removes_partial_backup(project, tmp_path, monkeypatch):
    destination = tmp_path / "interrupted"
    path_type = type(destination)
    rename = path_type.rename

    def fail_catalog(path, target):
        if target == destination / "catalog.sqlite3":
            raise OSError("synthetic failure")
        return rename(path, target)

    monkeypatch.setattr(path_type, "rename", fail_catalog)
    with pytest.raises(OSError):
        project.backup(destination)
    assert not destination.exists()


def test_snapshot_restore_and_no_clobber(tmp_path, project):
    backup, dest = tmp_path / "snapshot", tmp_path / "restored"
    artifact = project.stage(b"first")
    run = project.put("table", {}, parents=[artifact], request_id="r1")
    project.backup(backup)
    project.put("table", {"later": True})
    with pytest.raises(FileExistsError):
        project.backup(backup)
    store.restore(backup, dest)
    recovered = store.Project(dest)
    assert recovered.read(artifact) == b"first"
    assert recovered.list("table") == [project.get(run)]
    assert recovered.put("table", {}, parents=[artifact], request_id="r1") == run
    with pytest.raises(FileExistsError):
        store.restore(backup, dest)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileExistsError):
        store.restore(backup, empty)
    sql(backup, "DELETE FROM runs")
    with pytest.raises(Problem):
        store.restore(backup, tmp_path / "broken")
    assert not (tmp_path / "broken").exists()
    assert recovered.get(run) == project.get(run)
