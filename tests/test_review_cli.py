"""Exercise the module entry point from outside the checkout, using synthetic projects."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from polymermcp.jobs import Queue
from polymermcp.store import Project

ROOT = Path(__file__).resolve().parents[1]


def run(*args, error=False):
    proc = subprocess.run(
        [sys.executable, "-P", "-m", "polymermcp", *map(str, args), "--json"],
        cwd=ROOT.parent,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert proc.returncode == (2 if error else 0), proc.stderr
    if not error:
        assert not proc.stderr
        return json.loads(proc.stdout)
    assert not proc.stdout
    detail = json.loads(proc.stderr)
    assert set(detail) == {"code", "message", "fields", "retryable"}
    return detail


@pytest.mark.parametrize(
    "args, missing",
    [
        (("job",), "job_id"),
        (("export", "job1"), "--out"),
        (("job", "job1", "--project"), "--project"),
        (("fit", "table1", "--seed", "bad"), "--seed"),
    ],
)
def test_json_argument_errors(args, missing):
    detail = run(*args, error=True)
    assert detail["code"] == "invalid_input"
    assert missing in detail["message"]


@pytest.mark.parametrize("args", [("register",), ("suggest", "job1", "--grid")])
def test_excessive_json_nesting(tmp_path, args):
    src = tmp_path / "nested.json"
    src.write_text("[" * 5000 + "]" * 5000, encoding="utf8")
    assert run(*args, src, "--project", tmp_path, error=True)["code"] == "invalid_input"


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        {
            "architecture": "linear_homo",
            "units": [{"psmiles": "*CC*", "mole_fraction": 1}],
            "stereo": "unknown",
            "background": True,
        },
    ],
)
def test_material_requires_a_declaration(tmp_path, value):
    project = Project(tmp_path, create=True)
    src = tmp_path / "material.json"
    src.write_text(json.dumps(value), encoding="utf8")
    detail = run("register", src, "--project", tmp_path, error=True)
    assert all(key in detail["message"] for key in ("architecture", "units", "stereo"))
    assert not project.list("material")


def test_missing_project_is_actionable(tmp_path):
    detail = run("job", "job1", "--project", tmp_path, error=True)
    assert "init" in detail["message"] and "--project" in detail["message"]


@pytest.fixture
def study(tmp_path):
    p = Project(tmp_path / "synthetic study", create=True)
    data = run(
        "ingest", ROOT / "examples/synthetic.csv", "--evidence", "synthetic", "--project", p.root
    )
    return p, data["result"]["table_id"]


def test_export_rejects_unusable_destination_before_recording_report(study, tmp_path):
    p, table = study
    job = run("fit", table, "--bootstrap", 1, "--project", p.root)["result"]["job_id"]
    dest = tmp_path / "report"
    dest.mkdir()
    marker = dest / "manifest.json"
    marker.write_bytes(b"existing")
    for target in (dest, marker / "child"):
        detail = run("export", job, "--project", p.root, "--out", target, error=True)
        assert not p.list("report")
        assert "--out" in detail["message"]
    assert marker.read_bytes() == b"existing"


def test_cancelled_job_is_terminal_but_status_query_succeeds(study, tmp_path):
    p, table = study
    rid = p.put("fit_request", {"table_id": table}, parents=[table], evidence="synthetic")
    jid = Queue(p.root).submit("fit", {"request": rid, "table_id": table}, rid)
    for command in ("cancel", "job"):
        assert run(command, jid, "--project", p.root)["result"]["state"] == "cancelled"
    dest = tmp_path / "new" / "report"
    for args in (("result", jid), ("export", jid, "--out", dest)):
        detail = run(*args, "--project", p.root, error=True)
        assert detail["code"] == "cancelled" and "cancelled" in detail["message"].lower()
        assert not dest.parent.exists()


def test_busy_foreground_fit_identifies_submitted_job(study):
    p, table = study
    queue = Queue(p.root)
    rid = p.put("fit_request", {"table_id": table}, parents=[table], evidence="synthetic")
    queue.submit("fit", {"request": rid, "table_id": table}, rid)
    errors = []

    def occupy(*_):
        errors.append(run("fit", table, "--bootstrap", 1, "--project", p.root, error=True))
        return {}

    assert queue.run_one(occupy)
    (detail,) = errors
    assert detail["code"] == "queued"
    job = re.search(r"\b[0-9a-f]{32}\b", detail["message"])
    assert job, detail
    assert run("job", job.group(), "--project", p.root)["result"]["state"] == "queued"
