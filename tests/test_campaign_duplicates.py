import pytest

from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS, parse_csv
from polymermcp.service import call
from polymermcp.store import Project

HEADER = COLUMNS["campaign_v1"] + "\n"
FIRST = "A,r1,completed,g,x=1,300,K,\n"
CONFLICT = "B,r1,failed,h,x=2,,K,spill\n"
REPLICATE = "A,r2,completed,g,x=1,300,K,\n"


def test_campaign_reports_each_duplicate_against_first_record():
    raw = HEADER + FIRST + "\n" + FIRST + CONFLICT
    with pytest.raises(Problem) as exc:
        parse_csv(raw.encode(), "campaign_v1")
    assert exc.value.detail["code"] == "validation"
    assert exc.value.detail["fields"] == [
        "4: Duplicate run_id from row 2",
        "5: Duplicate run_id from row 2",
    ]


def test_campaign_append_checks_entire_revision_before_writing(tmp_path):
    project = Project(tmp_path / "project", create=True)

    def stage(rows):
        args = {"csv": HEADER + rows, "evidence": "synthetic", "standard": False}
        source = call(project.root, "stage", args)["result"]
        return {**source, "format": "campaign_v1"}

    previous = call(project.root, "ingest", stage(FIRST))["result"]["table_id"]
    original = project.list("table")
    for duplicate in (FIRST, CONFLICT):
        revision = stage(FIRST + REPLICATE + duplicate)
        with pytest.raises(Problem) as exc:
            call(project.root, "append", {**revision, "previous": previous})
        assert exc.value.detail["code"] == "validation"
        assert exc.value.detail["fields"] == ["4: Duplicate run_id from row 2"]
        assert project.list("table") == original

    revision = stage(FIRST + REPLICATE)
    result = call(project.root, "append", {**revision, "previous": previous})["result"]
    rows = project.get(result["table_id"])["data"]["rows"]
    assert [(row["candidate_id"], row["run_id"]) for row in rows] == [("A", "r1"), ("A", "r2")]
