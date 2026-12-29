"""Synthetic CSV imports, including synthetic examples of each evidence label."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS
from polymermcp.measurement_summary import summarize
from polymermcp.service import call
from polymermcp.store import Project

SEC = "p,10,20,kg/mol,SEC,conventional,PS"
DSC = "p,25,degC,2,10,midpoint,quenched"


@pytest.fixture
def root(tmp_path):
    return Project(tmp_path, create=True).root


def ingest(root, fmt, *rows, evidence="synthetic", previous=None):
    csv = "\n".join((COLUMNS[fmt], *rows)) + "\n"
    source = call(root, "stage", {"csv": csv, "evidence": evidence, "standard": False})["result"]
    args = {**source, "format": fmt}
    if previous:
        args["previous"] = previous
    return call(root, "append" if previous else "ingest", args)["result"]["table_id"]


def test_guide_example():
    with TemporaryDirectory() as directory:
        root = Project(Path(directory), create=True).root
        csv = (
            "sample_id,Tg,units,cycle,rate,criterion,history\n"
            "p,25,degC,2,10,midpoint,quenched\n"
            "p,300.15,K,2,10,midpoint,quenched\n"
        )
        source = call(root, "stage", {"csv": csv, "evidence": "synthetic", "standard": False})
        table = call(root, "ingest", {**source["result"], "format": "dsc_v1"})
        (group,) = summarize(root, [table["result"]["table_id"]])["groups"]
        assert group["replicate_count"] == 2
        assert group["statistics"]["Tg"]["range"] == 2.0


def test_sec_normalized_across_tables_with_row_provenance(root):
    first = ingest(root, "sec_v1", SEC, "p,12000,36000,Da,SEC,conventional,PS")
    second = ingest(root, "sec_v1", "p,14,14,kDa,SEC,conventional,PS")
    before = {f.name: f.read_bytes() for f in root.iterdir()}
    result = summarize(root, [first, second])
    assert before == {f.name: f.read_bytes() for f in root.iterdir()}
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert [t["table_id"] for t in result["tables"]] == [first, second]
    assert result["tables"][0]["artifact_id"] == Project(root).get(first)["parents"][1]
    (group,) = result["groups"]
    assert (group["format"], group["sample_id"], group["evidence"]) == ("sec_v1", "p", "synthetic")
    assert group["protocol"] == {"method": "SEC", "calibration": "conventional", "standard": "PS"}
    assert group["replicate_count"] == 3
    stats = group["statistics"]
    assert stats["Mn"]["units"] == stats["Mw"]["units"] == "g/mol"
    assert stats["Mn"]["mean"] == 12000
    assert stats["Mw"]["range"] == 22000
    # Mean of the three individual Mw/Mn values (2, 3, 1), not a ratio of means.
    assert stats["dispersity"]["mean"] == stats["dispersity"]["range"] == 2
    assert stats["dispersity"]["units"] == "1"
    assert group["observations"][1]["values"]["Mw"] == 36000
    assert [o["sources"][0] for o in group["observations"]] == [
        {"table_id": first, "row": 1, "units": "kg/mol"},
        {"table_id": first, "row": 2, "units": "Da"},
        {"table_id": second, "row": 1, "units": "kDa"},
    ]


def test_group_boundaries_and_singletons(root):
    sec = ingest(
        root,
        "sec_v1",
        SEC,
        SEC.replace("PS", "PMMA"),
        SEC.replace("SEC", "GPC"),
        SEC.replace("conventional", "absolute"),
        SEC.replace("p,", "q,"),
    )
    dsc = ingest(
        root,
        "dsc_v1",
        DSC,
        DSC.replace("midpoint", "onset"),
        DSC.replace("quenched", "annealed"),
        DSC.replace(",2,", ",1,"),
        DSC.replace(",10,", ",20,"),
        "p,27,°C,2,10,midpoint,quenched",
    )
    other = [ingest(root, "dsc_v1", DSC, evidence=e) for e in ("measured", "simulated")]
    groups = summarize(root, [sec, dsc, *other])["groups"]
    assert len(groups) == 12
    assert {g["evidence"] for g in groups} == {"synthetic", "measured", "simulated"}
    (repeat,) = [g for g in groups if g["replicate_count"] == 2]
    assert repeat["evidence"] == "synthetic"
    assert repeat["protocol"] == {
        "cycle": 2,
        "rate": 10,
        "rate_units": "K/min",
        "criterion": "midpoint",
        "history": "quenched",
    }
    tg = repeat["statistics"]["Tg"]
    assert tg["units"] == "K"
    assert tg["mean"] == pytest.approx(299.15, abs=1e-12)
    for group in groups:
        if group is not repeat:
            assert group["replicate_count"] == 1
            assert all(s["range"] is None for s in group["statistics"].values())


@pytest.mark.parametrize(
    "fmt,row,field",
    [
        ("sec_v1", SEC.replace("PS", "N/A"), "standard"),
        ("sec_v1", SEC.replace("SEC", "unknown"), "method"),
        ("dsc_v1", DSC.replace("quenched", "not reported"), "history"),
    ],
)
def test_unknowns_do_not_establish_comparability(root, fmt, row, field):
    table = ingest(root, fmt, row, row)
    result = summarize(root, [table])
    assert "missing_metadata" in result["warnings"]
    assert len(result["groups"]) == 2
    for group in result["groups"]:
        assert group["missing_metadata"] == [field]
        assert group["replicate_count"] == 1


def test_absolute_calibration_can_explicitly_omit_a_standard(root):
    row = "p,10,20,kg/mol,SEC,absolute,none"
    table = ingest(root, "sec_v1", row, row)
    (group,) = summarize(root, [table])["groups"]
    assert group["missing_metadata"] == []
    assert group["replicate_count"] == 2


def test_reimports_and_shared_revision_prefix_count_once(root):
    old = ingest(root, "dsc_v1", DSC)
    copy = ingest(root, "dsc_v1", DSC)
    new = ingest(root, "dsc_v1", DSC, DSC, previous=old)
    result = summarize(root, [new, old, old, copy])
    assert "duplicate_import" in result["warnings"]
    (group,) = result["groups"]
    assert group["replicate_count"] == 2  # Same value, distinct source row positions.
    assert group["statistics"]["Tg"]["range"] == 0
    first, second = group["observations"]
    assert {s["table_id"] for s in first["sources"]} == {new, old, copy}
    assert len(first["sources"]) == 3
    assert second["sources"] == [{"table_id": new, "row": 2, "units": "degC"}]


def test_conflicting_evidence_in_inherited_rows(root):
    prior = ingest(root, "dsc_v1", DSC, evidence="measured")
    new = ingest(root, "dsc_v1", DSC, DSC.replace("25", "27"), evidence="measured", previous=prior)
    copy = ingest(root, "dsc_v1", DSC, evidence="simulated")
    result = summarize(root, [new, copy])
    assert result["warnings"] == ["conflicting_evidence"]
    assert [t["table_id"] for t in result["tables"]] == [new, copy]
    assert [(g["evidence"], g["replicate_count"]) for g in result["groups"]] == [
        ("measured", 2),
        ("simulated", 1),
    ]

    unrelated = ingest(root, "dsc_v1", DSC.replace("25", "25.0"), evidence="simulated")
    assert "conflicting_evidence" not in summarize(root, [new, unrelated])["warnings"]


def test_equal_normalized_tables_are_flagged_not_assumed_identical(root):
    first = ingest(root, "sec_v1", SEC)
    second = ingest(root, "sec_v1", "p,10000,20000,g/mol,SEC,conventional,PS")
    third = ingest(root, "sec_v1", SEC, evidence="simulated")
    result = summarize(root, [first, second, third])
    assert "possible_duplicate_import" in result["warnings"]
    assert "conflicting_evidence" in result["warnings"]
    assert [g["replicate_count"] for g in result["groups"]] == [2, 1]


def test_logical_row_numbers_and_finite_extreme_mean(root):
    row = 'p,1e308,K,2,10,onset,"cooled, then\nheld"'
    table = ingest(root, "dsc_v1", row, "", row)
    result = summarize(root, [table])
    json.dumps(result, allow_nan=False)
    (group,) = result["groups"]
    assert group["protocol"]["history"] == "cooled, then\nheld"
    assert group["observations"][1]["sources"][0]["row"] == 2
    assert group["statistics"]["Tg"]["mean"] == 1e308


def test_unsupported_profile_and_malformed_table(root):
    campaign = ingest(root, "campaign_v1", "c,r,pending,g,x,,K,")
    broken = Project(root).put("table", {"format": "sec_v1", "rows": []}, evidence="synthetic")
    for table in (campaign, broken):
        with pytest.raises(Problem) as exc:
            summarize(root, [table])
        assert exc.value.detail["code"] == "wrong_source"


def test_stale_source_or_evidence_is_not_a_measurement(root):
    project = Project(root)
    original = project.get(ingest(root, "sec_v1", SEC))
    data, parents = original["data"], original["parents"]
    forged = project.put("table", data, parents=parents, evidence="measured")
    data["rows"][0]["dispersity"] = 1.5
    stale = project.put("table", data, parents=parents, evidence="synthetic")
    for table in (forged, stale):
        with pytest.raises(Problem) as exc:
            summarize(root, [original["id"], table])
        assert exc.value.detail["code"] == "wrong_source"
    with pytest.raises(Problem) as exc:
        summarize(root, [parents[0]])
    assert exc.value.detail["code"] == "wrong_kind"


def test_verifies_unselected_revision_bytes(root):
    prior = ingest(root, "sec_v1", SEC)
    new = ingest(root, "sec_v1", SEC, SEC, previous=prior)
    artifact = Project(root).get(prior)["parents"][1]
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE artifacts SET raw=? WHERE id=?", (b"broken", artifact))
    with pytest.raises(Problem) as exc:
        summarize(root, [new])
    assert exc.value.detail["code"] == "corrupt"


def test_bounds_and_foreign_table(root, tmp_path):
    table = ingest(root, "dsc_v1", DSC)
    for ids in ([], table, [None], ["../other"], [table] * 33):
        with pytest.raises(Problem) as exc:
            summarize(root, ids)
        assert exc.value.detail["fields"] == ["table_ids"]
    other = Project(tmp_path / "other", create=True)
    with pytest.raises(Problem) as exc:
        summarize(other.root, [table])
    assert exc.value.detail["code"] == "not_found"
    huge = ingest(root, "dsc_v1", *([DSC] * 5001))
    with pytest.raises(Problem) as exc:
        summarize(root, [huge])
    assert exc.value.detail["code"] == "too_large"


def test_closed_wal_does_not_create_sidecars(root):
    table = ingest(root, "dsc_v1", DSC)
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = {f.name: f.read_bytes() for f in root.iterdir()}
    try:
        assert summarize(root, [table])["groups"][0]["replicate_count"] == 1
    except Problem as exc:
        assert exc.detail["code"] == "store_error"
        assert exc.detail["retryable"] and "read-only" in str(exc)
    assert {f.name: f.read_bytes() for f in root.iterdir()} == before


def test_one_snapshot_across_table_and_artifact_reads(root, monkeypatch):
    table = ingest(root, "dsc_v1", DSC)
    get = Project.get
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("DELETE FROM artifacts")

        def interleave(self, identifier):
            record = get(self, identifier)
            if identifier == table:
                writer.commit()
            return record

        monkeypatch.setattr(Project, "get", interleave)
        assert summarize(root, [table])["groups"][0]["replicate_count"] == 1
        with pytest.raises(Problem) as exc:
            summarize(root, [table])
        assert exc.value.detail["code"] == "not_found"


def test_does_not_create_or_migrate(tmp_path):
    ids = ["run_" + "0" * 64]
    with pytest.raises(Problem):
        summarize(tmp_path / "absent", ids)
    assert not list(tmp_path.iterdir())
    path = tmp_path / "catalog.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version=1")
    before = path.read_bytes()
    with pytest.raises(Problem) as exc:
        summarize(tmp_path, ids)
    assert exc.value.detail["code"] == "unsupported_schema"
    assert path.read_bytes() == before
