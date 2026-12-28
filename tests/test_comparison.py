"""Compare real fits of the packaged synthetic observations and a perturbed holdout."""

import sqlite3
from contextlib import closing
from importlib.resources import files

import pytest

from polymermcp import service
from polymermcp.comparison import compare
from polymermcp.domain import Problem
from polymermcp.jobs import Queue
from polymermcp.service import call
from polymermcp.store import Project

CSV = files("polymermcp").joinpath("synthetic.csv").read_text(encoding="utf8").rstrip() + "\n"
EXTENDED = CSV + "run6,g6,A,B,standard,0.5,0.4,0.64,0.01\n"


def fit(root, csv, previous=None, evidence="synthetic", **settings):
    source = call(root, "stage", {"csv": csv, "standard": True, "evidence": evidence})["result"]
    table = call(root, "ingest", dict(source, format="iupac_v1", previous=previous))["run_id"]
    pair = Project(root).get(table)["data"]["pair"]
    args = {
        "table_id": table,
        "pair": pair,
        "weighting": "inverse_variance",
        "bootstrap": 2,
        "seed": 42,
    }
    job = call(root, "fit", args | settings, background=False)["result"]
    assert job["state"] == "succeeded"
    return table, job["job_id"]


@pytest.fixture
def original(tmp_path):
    Project(tmp_path, create=True)
    return fit(tmp_path, CSV)


def test_compare_before_result_does_not_publish_analysis(tmp_path, original):
    table, first = original
    revision, second = fit(tmp_path, EXTENDED, table)
    catalog = tmp_path / "catalog.sqlite3"
    before = catalog.read_bytes()
    comparison = compare(tmp_path, first, second)
    assert catalog.read_bytes() == before
    assert comparison["pair"] == {"m1_id": "A", "m2_id": "B"}
    assert comparison["conditions"] == "standard"
    assert comparison["evidence"] == "synthetic"
    assert "descriptive_only" in comparison["warnings"]
    for side, job, source in (("first", first, table), ("second", second, revision)):
        summary = comparison[side]
        assert (summary["job_id"], summary["table_id"]) == (job, source)
        recorded = call(tmp_path, "result", {"job_id": job})["result"]
        for key in ("r1", "r2", "status", "diagnostics", "warnings"):
            assert summary[key] == recorded[key]
        assert "points" not in summary and "draws" not in summary
    a, b = comparison["first"], comparison["second"]
    assert b["diagnostics"]["n"] == a["diagnostics"]["n"] + 1
    assert b["diagnostics"]["rmse"] > a["diagnostics"]["rmse"]
    assert comparison["delta"] == {k: b[k] - a[k] for k in ("r1", "r2")}
    assert all(comparison["delta"].values())
    assert compare(tmp_path, first, second) == comparison


@pytest.mark.parametrize(
    "csv, settings, field",
    [
        (EXTENDED.replace(",A,B,", ",B,A,"), {}, "pair"),
        (EXTENDED.replace("standard", "other"), {}, "conditions"),
        (EXTENDED, {"evidence": "simulated"}, "evidence"),
        (EXTENDED, {"weighting": "uniform"}, "weighting"),
        (EXTENDED, {"bootstrap": 3}, "bootstrap"),
        (EXTENDED, {"seed": 1}, "seed"),
    ],
)
def test_incompatible_fits(tmp_path, original, csv, settings, field):
    table, first = original
    previous = table if field in ("weighting", "bootstrap", "seed") else None
    _, second = fit(tmp_path, csv, previous, **settings)
    with pytest.raises(Problem, match=field):
        compare(tmp_path, first, second)


def test_different_method_pin(tmp_path, original, monkeypatch):
    table, first = original
    pin = service.pin()
    monkeypatch.setattr(service, "pin", lambda: {**pin, "estimator": "other"})
    _, second = fit(tmp_path, EXTENDED, table)
    with pytest.raises(Problem, match="method"):
        compare(tmp_path, first, second)


def test_requires_forward_revision_not_just_similar_rows(tmp_path, original):
    table, first = original
    _, unrelated = fit(tmp_path, EXTENDED)
    _, second = fit(tmp_path, EXTENDED, table)
    for a, b in ((first, first), (first, unrelated), (second, first)):
        with pytest.raises(Problem, match="revision"):
            compare(tmp_path, a, b)


def test_succeeded_is_not_identified(tmp_path):
    Project(tmp_path, create=True)
    table, first = fit(tmp_path, "\n".join(CSV.splitlines()[:4]))
    _, second = fit(tmp_path, CSV, table)
    assert Queue(tmp_path).get(first)["result"]["status"] == "inconclusive"
    with pytest.raises(Problem, match="inconclusive"):
        compare(tmp_path, first, second)


def test_unknown_unfinished_and_non_fit(tmp_path, original):
    _, first = original
    queue = Queue(tmp_path)
    params = dict(queue.get(first)["payload"], seed=43)
    params.pop("request")
    rid = Project(tmp_path).put(
        "fit_request", params, parents=[params["table_id"]], evidence="synthetic"
    )
    pending = queue.submit("fit", dict(params, request=rid), rid)
    other = queue.submit("other", {}, "other")
    for job, code in (("unknown", "job_not_found"), (pending, "queued"), (other, "wrong_kind")):
        with pytest.raises(Problem) as exc:
            compare(tmp_path, first, job)
        assert exc.value.detail["code"] == code


def test_empty_project_does_not_initialize_queue(tmp_path):
    Project(tmp_path, create=True)
    catalog = tmp_path / "catalog.sqlite3"
    before = catalog.read_bytes()
    with pytest.raises(Problem):
        compare(tmp_path, "missing", "other")
    assert catalog.read_bytes() == before


@pytest.mark.parametrize(
    "change, code",
    [
        ("UPDATE jobs SET payload=json_set(payload,'$.seed',99)", "request_conflict"),
        ("UPDATE jobs SET result=json_set(result,'$.r1',99)", "replay_mismatch"),
        ("UPDATE artifacts SET raw=x'00'", "corrupt"),
    ],
)
def test_verify_records(tmp_path, original, change, code):
    table, first = original
    _, second = fit(tmp_path, EXTENDED, table)
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite3")) as db, db:
        db.execute(change)
    with pytest.raises(Problem) as exc:
        compare(tmp_path, first, second)
    assert exc.value.detail["code"] == code
    assert not Project(tmp_path).list("analysis")
