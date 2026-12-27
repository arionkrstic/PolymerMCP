import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from polymermcp import store
from polymermcp.audit import audit_project
from polymermcp.domain import Problem
from polymermcp.jobs import Queue


@pytest.fixture
def project(tmp_path):
    return store.Project(tmp_path / "synthetic #1", create=True)


def contents(root):
    return {p.name: p.read_bytes() for p in root.iterdir()}


def test_missing_project_is_not_created(tmp_path):
    root = tmp_path / "missing"
    with pytest.raises(Problem, match="Project not found") as exc:
        audit_project(root)
    assert str(root) not in str(exc.value.detail)
    assert not root.exists()


@pytest.mark.parametrize("version", [1, 999])
def test_never_migrates(project, version):
    project.stage(b"synthetic")
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute("DROP TABLE runs")
        db.execute(f"PRAGMA user_version = {version}")
    before = contents(project.root)
    with pytest.raises(Problem) as exc:
        audit_project(project.root)
    assert exc.value.detail["code"] == "unsupported_schema"
    assert contents(project.root) == before


@pytest.mark.parametrize("raw", [b"", b"synthetic invalid catalog"])
def test_truncated_or_invalid_file_is_corrupt(project, raw):
    catalog = project.root / "catalog.sqlite3"
    catalog.write_bytes(raw)
    with pytest.raises(Problem) as exc:
        audit_project(project.root)
    assert exc.value.detail["code"] == "corrupt"
    assert catalog.read_bytes() == raw


def test_empty_catalog_stays_empty(project):
    before = contents(project.root)
    assert audit_project(project.root)["counts"] == {"runs": 0, "artifacts": 0, "jobs": 0}
    assert contents(project.root) == before


def test_summary_survives_restore_without_disclosing_records(project, tmp_path):
    artifact = project.stage(b"synthetic-private-bytes")
    project.stage(b"")  # Unreferenced artifacts count too.
    source = project.put("private_kind", {"private": "synthetic"}, parents=[artifact])
    project.put("fit", {"label": "run_not_a_link"}, parents=[source, artifact, artifact])
    Queue(project.root).submit("count", {"private": 1}, "private_request")
    before = contents(project.root)
    result = audit_project(project.root)
    assert result["ok"] is True and result["schema_version"] == 2
    assert result["counts"] == {"runs": 2, "artifacts": 2, "jobs": 1}
    assert result["limits"]
    project_id = project.get(source)["metadata"]["project_id"]
    for marker in ("private", "synthetic", source, artifact, project_id):
        assert marker not in json.dumps(result)
    assert contents(project.root) == before

    backup, restored = tmp_path / "backup", tmp_path / "restored"
    project.backup(backup)
    project.put("later", {})
    store.restore(backup, restored)
    assert audit_project(restored) == result
    assert audit_project(project.root)["counts"]["runs"] == 3


@pytest.mark.parametrize(
    "damage",
    [
        "UPDATE artifacts SET raw = x'00'",
        "DELETE FROM artifacts",
        "UPDATE runs SET document = '{}'",
        "UPDATE runs SET document = CAST(x'616263ff' AS TEXT)",
        "DELETE FROM runs WHERE kind = 'source'",
        "UPDATE runs SET rowid = 3 WHERE kind = 'source'",
        "DROP TABLE runs",
    ],
)
def test_corruption_is_not_repaired(project, damage):
    artifact = project.stage(b"synthetic")
    source = project.put("source", {}, parents=[artifact])
    project.put("fit", {}, parents=[source])
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute(damage)
    before = contents(project.root)
    with pytest.raises(Problem) as exc:
        audit_project(project.root)
    assert exc.value.detail["code"] == "corrupt"
    assert contents(project.root) == before


@pytest.mark.parametrize("damage", ["wrong_digest", "bad_parents", "missing_metadata"])
def test_invalid_manifest_even_with_matching_run_digest(project, damage):
    artifact = project.stage(b"synthetic")
    run = project.put("source", {"label": "private_value"}, parents=[artifact])
    record = project.get(run)
    del record["id"]
    if damage == "wrong_digest":
        record["metadata"]["artifacts"][artifact] = "0" * 64
    elif damage == "bad_parents":
        record["parents"] = {artifact: "private_value"}
    else:
        del record["metadata"]
    document = json.dumps(record, sort_keys=True, separators=(",", ":"))
    changed_id = "run_" + hashlib.sha256(document.encode()).hexdigest()
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE runs SET id=?, document=?", (changed_id, document))
    with pytest.raises(Problem) as exc:
        audit_project(project.root)
    assert exc.value.detail["code"] == "corrupt"
    assert "private_value" not in str(exc.value.detail)


def test_broken_sqlite_foreign_key(project):
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("CREATE TABLE links (parent TEXT REFERENCES runs(id))")
        db.execute("INSERT INTO links VALUES ('absent')")
    with pytest.raises(Problem, match="foreign key"):
        audit_project(project.root)


def test_closed_wal_does_not_acquire_new_sidecars(project):
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = contents(project.root)
    assert set(before) == {"catalog.sqlite3"}
    try:
        audit_project(project.root)
    except Problem as exc:
        # Some SQLite builds cannot open a closed WAL read-only without writing.
        assert exc.detail["retryable"] and "read-only" in str(exc)
    assert contents(project.root) == before


def test_uncommitted_damage_is_invisible_then_commit_is_checked(project):
    project.stage(b"unreferenced")
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as writer:
        writer.execute("UPDATE artifacts SET raw = x'00'")
        assert audit_project(project.root)["counts"]["artifacts"] == 1
        writer.commit()
    with pytest.raises(Problem, match="Artifact digest mismatch"):
        audit_project(project.root)


def test_write_between_verification_and_counts_uses_one_snapshot(project, monkeypatch):
    verify = store.Project._verify
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as reader:
        reader.execute("PRAGMA journal_mode=WAL")
        reader.execute("BEGIN")
        # Keep the first commit in the WAL, not the main database file.
        assert reader.execute("SELECT count(*) FROM runs").fetchone() == (0,)
        project.put("first", {})

        def interleave(self):
            verify(self)
            project.put("second", {})

        monkeypatch.setattr(store.Project, "_verify", interleave)
        assert audit_project(project.root)["counts"]["runs"] == 1
        assert len(project.list("second")) == 1
