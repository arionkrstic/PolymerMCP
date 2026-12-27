import json
import subprocess
import sys
from pathlib import Path

import pytest


def cli(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-m", "polymermcp", *map(str, args), "--json"],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert (proc.returncode == 0) == ok, proc.stderr
    return json.loads(proc.stdout if ok else proc.stderr)


def test_instant_cli():
    data = cli("instant", "--f1", 0.4, "--r1", 2, "--r2", 0.5)
    assert data["result"]["F1"] == pytest.approx(4 / 7, abs=1e-10)
    assert cli("instant", "--f1", "nan", "--r1", 2, "--r2", 1, ok=False)["code"]


def test_research(tmp_path):
    p = tmp_path / "é portable project"
    cli("init", "--project", p)

    def call(*args, **kw):
        return cli(*args, "--project", p, **kw)

    raw = Path("examples/synthetic.csv")
    preview = call("ingest", raw, "--dry-run")
    assert preview["accepted"] == 15
    ingest = call("ingest", raw, "--standard", "--evidence", "synthetic")["result"]
    jid = call("fit", ingest["table_id"], "--bootstrap", 3)["result"]["job_id"]
    fit = call("result", jid)["result"]
    assert fit["r1"] == pytest.approx(2, rel=0.001)
    assert fit["r2"] == pytest.approx(0.5, rel=0.001)
    assert call("replay", jid)["result"]["matched"]
    assert call("predict", jid, "--f0", 0.4, "--X", 0.5)["result"]["F1_cumulative"] > 0.4
    report = tmp_path / "report"
    call("export", jid, "--out", report)
    assert "synthetic" in (report / "report.html").read_text(encoding="utf8")
    assert (report / "manifest.json").is_file()
    assert (report / "points.csv").is_file()
    assert call("lookup", "--evidence", "measured")["result"]["records"] == []


def test_demo(tmp_path):
    cli("init", "--project", tmp_path / "demo")
    data = cli("demo", "--offline", "--project", tmp_path / "demo")
    assert cli("demo", "--offline", "--project", tmp_path / "demo", ok=False)["code"] == "exists"
    assert data["matched"] and data["original_job"] != data["refit_job"]
    assert data["evidence"] == "synthetic"
