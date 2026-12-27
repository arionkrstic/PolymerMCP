import shutil
import sqlite3
from contextlib import closing, contextmanager

import pytest

from polymermcp import store
from polymermcp.domain import Problem
from polymermcp.jobs import Queue


def test_queue_only_project_is_not_empty_after_restore(tmp_path):
    project = store.Project(tmp_path / "project", create=True)
    queue = Queue(project.root)
    assert project.is_empty()
    job = queue.submit("count", {"n": 1}, "request")
    project.backup(tmp_path / "backup")
    store.restore(tmp_path / "backup", tmp_path / "restored")
    restored = store.Project(tmp_path / "restored")
    assert Queue(restored.root).get(job) == queue.get(job)
    # The demo runs the project worker if this check incorrectly returns True.
    assert not restored.is_empty()


def test_init_does_not_hide_standalone_jobs(tmp_path):
    job = Queue(tmp_path).submit("count", {}, "first")
    with pytest.raises(Problem):
        store.Project(tmp_path, create=True)
    assert not (tmp_path / "catalog.sqlite3").exists()
    assert Queue(tmp_path).get(job)["state"] == "queued"


def test_restore_does_not_hide_a_queue_created_during_publication(tmp_path, monkeypatch):
    store.Project(tmp_path / "project", create=True).backup(tmp_path / "backup")
    destination = tmp_path / "restored"
    mkdir = type(destination).mkdir
    submitted = []

    def interleave(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        if path == destination:
            submitted.append(Queue(path).submit("count", {}, "first"))

    monkeypatch.setattr(type(destination), "mkdir", interleave)
    with pytest.raises(FileExistsError):
        store.restore(tmp_path / "backup", destination)
    assert not (destination / "catalog.sqlite3").exists()
    assert Queue(destination).get(submitted[0])["state"] == "queued"


def test_old_handle_cannot_reuse_request_after_restore_at_same_path(tmp_path):
    project = store.Project(tmp_path / "project", create=True)
    first = project.put("table", {"rows": [1]}, request_id="original")
    project.backup(tmp_path / "backup")
    second = project.put("table", {"rows": [1, 2]}, parents=[first], request_id="append")
    project.root.rename(tmp_path / "retired")
    store.restore(tmp_path / "backup", project.root)
    with pytest.raises(Problem) as exc:
        project.put("table", {"rows": [1, 3]}, parents=[first], request_id="append")
    assert exc.value.detail["code"] == "project_changed"
    restored = store.Project(project.root)
    assert restored.put("table", {"rows": [1]}, request_id="original") == first
    assert restored.list("table") == [restored.get(first)]
    assert store.Project(tmp_path / "retired").get(second)["data"] == {"rows": [1, 2]}


def test_two_initializers_never_observe_half_created_catalog(tmp_path, monkeypatch):
    connect = store._connect
    other = []

    @contextmanager
    def interleave(path, mode):
        with connect(path, mode) as db:
            # Pause the first creator after SQLite opens the file but before BEGIN.
            monkeypatch.setattr(store, "_connect", connect)
            peer = store.Project(tmp_path, create=True)
            other.append(peer.put("table", {}, request_id="same"))
            yield db

    monkeypatch.setattr(store, "_connect", interleave)
    project = store.Project(tmp_path, create=True)
    assert other == [project.put("table", {}, request_id="same")]
    assert len(project.list("table")) == 1


def test_init_preserves_orphaned_wal_in_incomplete_project(tmp_path):
    project = store.Project(tmp_path / "project", create=True)
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    wal = incomplete / "catalog.sqlite3-wal"
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as reader:
        reader.execute("PRAGMA journal_mode=WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM runs").fetchall()
        project.put("table", {"original": 1})
        shutil.copyfile(project.root / wal.name, wal)
    original = wal.read_bytes()
    with pytest.raises(Problem) as exc:
        store.Project(incomplete, create=True)
    assert exc.value.detail["code"] == "invalid_project"
    assert not (incomplete / "catalog.sqlite3").exists()
    assert wal.read_bytes() == original


def test_restore_rejects_uncheckpointed_backup_changes(tmp_path):
    project = store.Project(tmp_path / "project", create=True)
    backup = tmp_path / "backup"
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        original = project.put("table", {})
        project.backup(backup)
    store.restore(backup, tmp_path / "clean")
    assert store.Project(tmp_path / "clean").get(original) == project.get(original)
    # Holding a reader open leaves committed edits outside the checksummed file.
    with closing(sqlite3.connect(backup / "catalog.sqlite3")) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM runs").fetchall()
        store.Project(backup).put("table", {"later": True})
        with pytest.raises(Problem) as exc:
            store.restore(backup, tmp_path / "stale")
        assert exc.value.detail["code"] == "corrupt"
    assert not (tmp_path / "stale").exists()


def test_unordered_parents_cannot_consume_a_request_id(tmp_path):
    project = store.Project(tmp_path, create=True)
    a, b = project.stage(b"a"), project.stage(b"b")
    with pytest.raises(Problem):
        project.put("table", {}, parents=frozenset([a, b]), request_id="first")
    run = project.put("table", {}, parents=[a, b], request_id="first")
    assert project.get(run)["parents"] == [a, b]
