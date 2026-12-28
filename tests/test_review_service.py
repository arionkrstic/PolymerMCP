"""Service-boundary checks with synthetic data only (including evidence labels)."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from polymermcp import service
from polymermcp.domain import Problem
from polymermcp.jobs import Queue
from polymermcp.service import call
from polymermcp.store import Project

CSV = (Path(__file__).parents[1] / "examples/synthetic.csv").read_text(encoding="utf8")
FIRST = "\n".join(CSV.splitlines()[:4]) + "\n"


@pytest.fixture
def root(tmp_path):
    return Project(tmp_path, create=True).root


def stage(root, key, csv, evidence="synthetic"):
    args = {"request_id": key, "csv": csv, "evidence": evidence, "standard": True}
    return call(root, "poly_stage", args)["result"]


def ingest(root, key, source, **kwargs):
    args = dict(request_id=key, format="iupac_v1", **source, **kwargs)
    return call(root, "poly_append" if kwargs else "poly_ingest", args)["run_id"]


def request(table):
    return {
        "request_id": "fit",
        "pair": {"m1_id": "A", "m2_id": "B"},
        "table_id": table,
        "bootstrap": 2,
        "seed": 1,
        "weighting": "inverse_variance",
    }


def test_measured_lookup_needs_an_observed_endpoint(root):
    missing = FIRST.replace(",0.01\n", ",\n")
    ingest(root, "missing", stage(root, "missing", missing, "measured"))
    ingest(root, "sim", stage(root, "sim", CSV, "simulated"))
    ingest(root, "syn", stage(root, "syn", CSV))
    query = {"evidence": "measured", "endpoint": "dF", "conditions": "standard", "limit": 10}
    assert call(root, "poly_lookup", query)["result"]["records"] == []
    zero = CSV.splitlines()[0] + "\nr,g,A,B,standard,0,0.5,0,0.01\n"
    table = ingest(root, "zero", stage(root, "zero", zero, "measured"))
    assert call(root, "poly_lookup", query)["result"]["records"] == [table]
    assert table in call(root, "poly_lookup", dict(query, endpoint="F"))["result"]["records"]


def test_measured_lookup_rejects_conflicting_source(root):
    # The generic store checks IDs and hashes but does not enforce scientific labels.
    p = Project(root)
    original = p.get(ingest(root, "table", stage(root, "table", CSV)))
    p.put("table", original["data"], parents=original["parents"], evidence="measured")
    with pytest.raises(Problem, match="evidence"):
        call(root, "poly_lookup", {"evidence": "measured", "limit": 10})


def test_fit_cannot_upgrade_uncertainties_without_source_declaration(root):
    p = Project(root)
    source = stage(root, "table", CSV)
    table = p.get(ingest(root, "table", source))
    raw = source["artifact_id"]
    manifest = p.put("source", {"standard": False}, parents=[raw], evidence="synthetic")
    conflicting = p.put("table", table["data"], parents=[manifest, raw], evidence="synthetic")
    fit = call(root, "poly_fit", request(conflicting), background=False)
    assert fit["result"]["state"] == "failed"


def test_append_cannot_silently_drop_ancestry(root):
    source = stage(root, "new", CSV, "measured")
    args = dict(request_id="new", format="iupac_v1", **source)
    with pytest.raises(Problem):
        call(root, "poly_append", args)
    prior = ingest(root, "old", stage(root, "old", FIRST))
    with pytest.raises(Problem, match="evidence"):
        call(root, "poly_append", dict(args, previous=prior))
    assert call(root, "poly_lookup", {"evidence": "measured"})["result"]["records"] == []


def test_inconclusive_fit_not_silent_at_completion(root):
    table = ingest(root, "one", stage(root, "one", FIRST))
    done = call(root, "poly_fit", request(table), background=False)
    job = {"job_id": done["result"]["job_id"]}
    fit = call(root, "poly_result", job)
    assert fit["result"]["status"] == "inconclusive"
    for response in (done, call(root, "poly_job", job)):
        assert response["result"]["state"] == "succeeded"  # execution, not identification
        assert "weak_identification" in response["warnings"]


def test_worker_launch_pins_the_submitting_package(root, monkeypatch):
    table = ingest(root, "table", stage(root, "table", CSV))
    launches = []
    monkeypatch.setattr(service.subprocess, "Popen", lambda argv, **kw: launches.append(argv))
    call(root, "poly_fit", request(table))
    (argv,) = launches
    assert "-I" in argv
    assert str(Path(service.__file__).resolve().parents[1]) in argv


def test_disconnect_and_reconnect(root):
    args = request(ingest(root, "table", stage(root, "table", CSV)))
    # The submitting process exits without waiting for the worker or polling its job.
    client = """
import json, sys
from pathlib import Path
from polymermcp.service import call
print(json.dumps(call(Path.cwd(), "poly_fit", json.loads(sys.argv[1]))))
"""
    output = subprocess.check_output(
        [sys.executable, "-P", "-B", "-c", client, json.dumps(args)],
        env={**os.environ, "PYTHONPATH": str(Path(service.__file__).resolve().parents[1])},
        cwd=root,
        timeout=30,
    )
    job = {"job_id": json.loads(output)["result"]["job_id"]}
    deadline = time.monotonic() + 45
    while (status := call(root, "poly_job", job)["result"])["state"] in ("queued", "running"):
        assert time.monotonic() < deadline, status
        time.sleep(0.1)
    assert status["state"] == "succeeded", status
    assert call(root, "poly_fit", args)["result"]["job_id"] == job["job_id"]
    assert call(root, "poly_replay", job)["result"]["matched"]
    export = dict(job, request_id="report")
    report = call(root, "poly_export", export)
    assert call(root, "poly_export", export) == report
    artifact = report["result"]["artifacts"]["manifest.json"]
    text = call(root, "poly_artifact", {"artifact_id": artifact})["result"]["text"]
    assert json.loads(text)["data"]["inputs"]["evidence"] == "synthetic"


def test_worker_checks_request_evidence_against_table(root):
    table = ingest(root, "table", stage(root, "table", CSV))
    # A stored request and its queue copy agree with each other, but not their parent.
    params = request(table)
    del params["request_id"]
    params.update(method=service.pin(), evidence="measured", conditions="standard")
    rid = Project(root).put("fit_request", params, parents=[table])
    jid = Queue(root).submit("fit", dict(params, request=rid), rid)
    assert service.work(root) == 1
    assert call(root, "poly_job", {"job_id": jid})["result"]["state"] == "failed"


def test_worker_rejects_stale_request(root, monkeypatch):
    table = ingest(root, "table", stage(root, "table", CSV))
    monkeypatch.setattr(service, "start", lambda _: None)
    submitted = call(root, "poly_fit", request(table))
    job = {"job_id": submitted["result"]["job_id"]}
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE jobs SET payload=json_set(payload,'$.seed',2)")
    assert service.work(root) == 1
    assert call(root, "poly_job", job)["result"]["state"] == "failed"


def test_stale_queue_payload_cannot_relabel_a_fit(root):
    table = ingest(root, "table", stage(root, "table", CSV))
    args = request(table)
    submitted = call(root, "poly_fit", args, background=False)
    assert call(root, "poly_fit", args, background=False) == submitted
    with pytest.raises(Problem, match="Request ID"):
        call(root, "poly_fit", dict(args, seed=2), background=False)
    job = {"job_id": submitted["result"]["job_id"]}
    # Simulate a stale queue copy; leave the immutable fit request intact.
    payload = Queue(root).get(job["job_id"])["payload"]
    payload["evidence"] = "measured"
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE jobs SET payload=? WHERE job_id=?", (json.dumps(payload), job["job_id"]))
    for op in ("poly_result", "poly_replay", "poly_export"):
        with pytest.raises(Problem):
            call(root, op, dict(job, request_id="export") if op == "poly_export" else job)
    assert not Project(root).list("analysis")


def test_replay_checks_source_bytes_of_prior_revision(root):
    old = stage(root, "old", FIRST)
    previous = ingest(root, "old", old)
    table = ingest(root, "revision", stage(root, "revision", CSV), previous=previous)
    fit = call(root, "poly_fit", request(table), background=False)
    job = {"job_id": fit["result"]["job_id"]}
    analysis = call(root, "poly_result", job)
    assert analysis["result"]["r1"] == pytest.approx(2, rel=0.001)
    assert analysis["result"]["r2"] == pytest.approx(0.5, rel=0.001)
    assert call(root, "poly_replay", job)["result"]["matched"]

    def provenance(run_id):
        return call(root, "poly_provenance", {"run_id": run_id})["result"]

    assert provenance(analysis["run_id"])["parents"] == [fit["run_id"]]
    assert provenance(fit["run_id"])["parents"] == [table]
    assert previous in provenance(table)["parents"]
    assert provenance(previous)["artifacts"] == [old["artifact_id"]]
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("UPDATE artifacts SET raw=? WHERE id=?", (b"broken", old["artifact_id"]))
    with pytest.raises(Problem) as exc:
        call(root, "poly_replay", job)
    assert exc.value.detail["code"] == "corrupt"


def test_no_silent_draw_truncation(root):
    raw = CSV.replace("0.17494221876386", "0.19494221876386").replace(
        "0.45162476716528", "0.43962476716528"
    )
    table = ingest(root, "table", stage(root, "source", raw))
    params = dict(request(table), bootstrap=120, weighting="uniform")
    job = call(root, "fit", params, background=False)["result"]["job_id"]
    grid = [{"f0": 0.2, "X": 0.2, "dF": 0.01}, {"f0": 0.8, "X": 0.2, "dF": 0.006429}]
    result = call(root, "information", {"job_id": job, "grid": grid})["result"]
    assert result["ranked"][0]["robustness"]["draw_count"] == 120
    assert result["ranked"][0]["f0"] == 0.8


def test_inputs_and_resampling_warning(root):
    table = ingest(root, "table", stage(root, "source", CSV))
    job = call(root, "fit", request(table), background=False)["result"]["job_id"]
    result = call(root, "result", {"job_id": job})
    assert "few_bootstrap_draws" in result["warnings"]
    assert "collapsed_bootstrap" in result["warnings"]
    assert call(root, "describe", {"table_id": table})["result"]["standard"] is True


def test_reject_table_divergent_from_its_csv(root):
    p = Project(root)
    table = p.get(ingest(root, "table", stage(root, "source", CSV)))
    table["data"]["rows"][0]["F"] += 0.01
    p.put("table", table["data"], parents=table["parents"], evidence="synthetic")
    with pytest.raises(Problem, match="source"):
        call(root, "lookup", {"evidence": "synthetic", "endpoint": "F"})


def test_ambiguous_aliquot(root):
    raw = CSV.rstrip() + "\nrun1,g1,A,B,standard,0.1,0.1,0.2,0.01\n"
    with pytest.raises(Problem) as exc:
        ingest(root, "table", stage(root, "source", raw))
    assert any("Duplicate" in field and "17" in field for field in exc.value.detail["fields"])


def test_queue_request_must_match_payload(root):
    from polymermcp.history import recent

    queue = Queue(root)
    project = Project(root)
    table = ingest(root, "table", stage(root, "source", CSV))
    payload = {"table_id": table, "evidence": "synthetic"}
    rid = project.put("fit_request", payload, parents=[table])
    with pytest.raises(Problem):
        queue.submit("fit", dict(payload, request="other"), rid)
    queue.submit("fit", dict(payload, request=rid), rid)
    with queue._db(write=True) as db:
        db.execute("UPDATE jobs SET payload='{}' WHERE request_id=?", (rid,))
    with pytest.raises(Problem):
        recent(root)


def test_failed_campaign_has_no_measured_response(root):
    raw = (
        "candidate_id,run_id,status,group,factors,responses,units,reason,detection_limit\n"
        "a,r1,failed,g,x,0,K,interrupted,\n"
    )
    source = stage(root, "source", raw, "measured")
    call(root, "ingest", dict(request_id="campaign", format="campaign_v1", **source))
    assert not call(root, "lookup", {"evidence": "measured", "endpoint": "responses"})["result"][
        "records"
    ]
