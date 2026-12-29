import hashlib
import json
import sqlite3
from contextlib import closing
from importlib.resources import files
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from polymermcp.domain import Problem
from polymermcp.lineage import trace
from polymermcp.service import call
from polymermcp.store import Project, restore


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path / "synthetic #1", create=True)


def contents(root):
    return {p.name: p.read_bytes() for p in root.iterdir()}


def test_guide_example():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        project = Project(root, create=True)
        raw = project.stage(b"synthetic input")
        run = project.put("source", {}, parents=[raw], evidence="synthetic")
        graph = trace(root, run)
        assert graph["complete"]
        assert [node["id"] for node in graph["nodes"]] == [raw, run]
        assert graph["nodes"][0]["path"] == [run, raw]


def test_import_fit_result_export_and_restore(project, tmp_path):
    root = project.root
    csv = files("polymermcp").joinpath("synthetic.csv").read_text(encoding="utf8")
    inputs = {"csv": csv, "evidence": "synthetic", "standard": True}
    source = call(root, "stage", inputs)["result"]
    table = call(root, "ingest", {**source, "format": "iupac_v1"})["run_id"]
    fit = call(
        root,
        "fit",
        {
            "table_id": table,
            "pair": {"m1_id": "A", "m2_id": "B"},
            "weighting": "inverse_variance",
            "bootstrap": 5,
            "seed": 42,
        },
        background=False,
    )
    args = {"job_id": fit["result"]["job_id"]}
    result = call(root, "result", args)["run_id"]
    report = call(root, "export", args)
    rid = report["run_id"]
    assets = list(report["result"]["artifacts"].values())
    raw, manifest = source["artifact_id"], source["manifest_id"]
    chain = [raw, manifest, table, fit["run_id"], result]
    before = contents(root)
    for target, expected in [(table, chain[:3]), (result, chain), (rid, [*chain, *assets, rid])]:
        graph = trace(root, target)
        assert graph["complete"] and graph["issues"] == []
        nodes = {node["id"]: node for node in graph["nodes"]}
        assert len(nodes) == len(graph["nodes"]) == len(set(expected))
        assert set(nodes) == set(expected)
        seen = set()
        for node in graph["nodes"]:
            assert seen.issuperset(node["parents"])
            seen.add(node["id"])
            path = node["path"]
            assert path[0] == target and path[-1] == node["id"]
            assert all(b in nodes[a]["parents"] for a, b in pairwise(path))
        assert nodes[table]["parents"] == [manifest, raw]
        assert nodes[manifest]["evidence"] == nodes[table]["evidence"] == "synthetic"
        assert nodes[raw]["kind"] == "artifact" and nodes[raw]["evidence"] is None
        assert nodes[raw]["size_bytes"] == len(csv.encode())
    assert nodes[rid]["parents"] == [result, *assets]
    assert nodes[result]["kind"] == "analysis" and nodes[result]["evidence"] == "derived"
    assert nodes[table]["path"] == [rid, result, fit["run_id"], table]
    assert contents(root) == before
    backup, restored = tmp_path / "backup", tmp_path / "restored"
    project.backup(backup)
    restore(backup, restored)
    assert trace(restored, rid) == graph == trace(root, rid)


def test_shared_nodes_are_read_once_and_private_fields_stay_private(project, monkeypatch):
    raw = project.stage(b"private_bytes")
    ancestor = project.put("private_kind", {}, parents=[raw], evidence="private_label")
    left = project.put("table", {}, parents=[ancestor])
    right = project.put("table", {}, parents=[ancestor, raw])
    unrelated = project.put("source", {})
    root = project.put(
        "report",
        {"private": str(project.root), "id": unrelated},
        parents=[left, right, left],
        request_id="private_request",
    )
    reads = []
    get, read = Project.get, Project.read

    def get_once(self, identifier):
        reads.append(identifier)
        return get(self, identifier)

    def read_once(self, identifier):
        reads.append(identifier)
        return read(self, identifier)

    monkeypatch.setattr(Project, "get", get_once)
    monkeypatch.setattr(Project, "read", read_once)
    graph = trace(project.root, root, max_nodes=5)
    assert graph["complete"]
    assert len(reads) == 5 and set(reads) == {root, left, right, ancestor, raw}
    assert graph["nodes"][-1]["parents"] == [left, right, left]
    nodes = {node["id"]: node for node in graph["nodes"]}
    assert nodes[ancestor]["path"] == [root, left, ancestor]
    assert nodes[raw]["path"] == [root, right, raw]
    assert nodes[ancestor]["kind"] == nodes[ancestor]["evidence"] == "other"
    encoded = json.dumps(graph, allow_nan=False)
    for marker in ("private", project.root.name, unrelated):
        assert marker not in encoded


def test_node_budget_reports_first_unread_path(project, monkeypatch):
    raw = project.stage(b"input")
    source = project.put("source", {}, parents=[raw])
    root = project.put("table", {}, parents=[source])
    monkeypatch.setattr(Project, "read", lambda *_: pytest.fail("over budget"))
    graph = trace(project.root, root, max_nodes=2)
    assert not graph["complete"] and graph["status"] == "incomplete"
    assert [node["id"] for node in graph["nodes"]] == [source, root]
    issue = graph["issues"][0]
    assert issue["code"] == "node_limit" and issue["path"] == [root, source, raw]
    assert issue["recovery"]


def test_duplicate_links_are_bounded_too(project):
    raw = project.stage(b"input")
    root = project.put("source", {}, parents=[raw] * 4097)
    graph = trace(project.root, root)
    assert not graph["complete"] and graph["issues"][0]["code"] == "link_limit"
    assert graph["nodes"] == []


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "2", 257])
def test_invalid_budget_before_open(tmp_path, limit):
    with pytest.raises(Problem) as exc:
        trace(tmp_path, "run_" + "a" * 64, max_nodes=limit)
    assert exc.value.detail["fields"] == ["max_nodes"]


@pytest.mark.parametrize("bad", [None, "../private", "run_short", "art_" + "1" * 64])
def test_invalid_root_id_before_open(tmp_path, bad):
    with pytest.raises(Problem) as exc:
        trace(tmp_path, bad)
    assert exc.value.detail["fields"] == ["run_id"]
    assert "private" not in str(exc.value.detail)


def test_foreign_id_does_not_resolve(project, tmp_path):
    other = Project(tmp_path / "other", create=True)
    foreign = other.put("source", {}, parents=[other.stage(b"input")])
    graph = trace(project.root, foreign)
    assert not graph["complete"] and not graph["nodes"]
    assert graph["issues"][0]["code"] == "not_found"


@pytest.mark.parametrize(
    "damage, code, artifact",
    [
        ("DELETE FROM artifacts", "not_found", True),
        ("UPDATE artifacts SET raw = x'00'", "corrupt", True),
        ("DELETE FROM runs WHERE kind='source'", "not_found", False),
        ("UPDATE runs SET document='private' WHERE kind='source'", "corrupt", False),
    ],
)
def test_broken_chain_is_not_repaired(project, damage, code, artifact):
    raw = project.stage(b"private")
    source = project.put("source", {}, parents=[raw])
    root = project.put("table", {}, parents=[source])
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute(damage)
    before = contents(project.root)
    graph = trace(project.root, root)
    assert not graph["complete"] and graph["status"] == "incomplete"
    issue = graph["issues"][0]
    assert issue["code"] == code and issue["recovery"]
    assert issue["path"] == ([root, source, raw] if artifact else [root, source])
    assert "private" not in json.dumps(graph)
    assert contents(project.root) == before


@pytest.mark.parametrize("damage", ["digest", "extra", "parent", "project", "id"])
def test_rehashed_broken_manifest(project, damage):
    raw = project.stage(b"input")
    root = project.put("source", {}, parents=[raw])
    record = project.get(root)
    del record["id"]
    if damage == "digest":
        record["metadata"]["artifacts"][raw] = "0" * 64
    elif damage == "extra":
        record["metadata"]["artifacts"]["private"] = "0" * 64
    elif damage == "parent":
        record["parents"].append("../private")
    elif damage == "project":
        record["metadata"]["project_id"] = "0" * 32
    else:
        record["id"] = "private"
    document = json.dumps(record, sort_keys=True, separators=(",", ":"))
    changed = "run_" + hashlib.sha256(document.encode()).hexdigest()
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE runs SET id=?, document=?", (changed, document))
    graph = trace(project.root, changed)
    assert not graph["complete"] and graph["issues"][0]["code"] == "corrupt"
    assert "private" not in json.dumps(graph)


def test_one_committed_snapshot_across_public_reads(project, monkeypatch):
    raw = project.stage(b"input")
    run = project.put("source", {}, parents=[raw])
    get = Project.get
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("DELETE FROM artifacts")

        def interleave(self, identifier):
            record = get(self, identifier)
            writer.commit()
            return record

        monkeypatch.setattr(Project, "get", interleave)
        assert trace(project.root, run)["complete"]
        assert trace(project.root, run)["issues"][0]["code"] == "not_found"


def test_closed_wal_does_not_create_sidecars(project):
    run = project.put("source", {})
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = contents(project.root)
    try:
        assert trace(project.root, run)["complete"]
    except Problem as exc:
        # Some SQLite builds require an already-open WAL connection.
        assert exc.detail["retryable"] and "read-only" in str(exc)
    assert contents(project.root) == before


def test_no_creation_or_migration(project, tmp_path):
    root = project.put("source", {})
    missing = tmp_path / "missing"
    with pytest.raises(Problem) as exc:
        trace(missing, root)
    assert exc.value.detail["code"] == "not_found" and not missing.exists()
    with closing(sqlite3.connect(project.root / "catalog.sqlite3")) as db, db:
        db.execute("DROP TABLE runs")
        db.execute("PRAGMA user_version=1")
    before = contents(project.root)
    with pytest.raises(Problem) as exc:
        trace(project.root, root)
    assert exc.value.detail["code"] == "unsupported_schema"
    assert contents(project.root) == before
