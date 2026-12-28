"""Run the researcher-facing command path without shell or service mocks."""

import json
import sys
from pathlib import Path

import pytest

from polymermcp.cli import main, parser


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    def invoke(*args, code=0, human=False):
        argv = ["polymermcp", "--project", tmp_path / "study", *args]
        argv.append("--human" if human else "--json")
        monkeypatch.setattr(sys, "argv", list(map(str, argv)))
        result = main()
        out, err = capsys.readouterr()
        assert result == code, err or out
        return out if human else json.loads(err if code else out)

    return invoke


def test_crosscheck_keeps_whole_feeds_and_labels(cli):
    cli("init")
    table = cli("ingest", Path("examples/synthetic.csv"), "--evidence", "synthetic")["result"][
        "table_id"
    ]
    before = cli("history")
    args = ("crosscheck", table, "--bootstrap", 2, "--seed", 41)
    result = cli(*args)
    assert result["counts"]["folds"] == 5 and result["metrics"]["scored_rows"] == 15
    assert result["metrics"]["mae"] < 1e-5 < result["metrics"]["baseline_mae"]
    assert result["metrics"]["prediction_coverage_95"]["denominator"] == 0
    assert result["seed"] == 41 and result["method"] and result["table_id"] == table
    assert result["evidence"] == "synthetic" and not result["experimental_pass"]
    summary = cli(*args, human=True)
    assert all(s in summary for s in ("synthetic", "15/15", "feed alone", "unavailable"))
    assert "uncertainty" in str(cli(*args, "--weighting", "inverse_variance", code=2))
    assert "uncertainty" in str(cli(*args, "--measurement-error", "independent_normal", code=2))
    assert cli("history") == before


def test_crosscheck_declared_error_needs_enough_draws(cli):
    cli("init")
    table = cli("ingest", Path("examples/synthetic.csv"), "--evidence", "synthetic", "--standard")[
        "result"
    ]["table_id"]
    result = cli(
        "crosscheck",
        table,
        "--weighting",
        "inverse_variance",
        "--bootstrap",
        3,
        "--measurement-error",
        "independent_normal",
    )
    assert result["standard"] and result["measurement_error"] == "independent_normal"
    assert all(f["prediction_abstention"] for f in result["folds"])
    assert result["metrics"]["prediction_coverage_95"]["fraction"] is None


def test_crosscheck_no_usable_fold(cli, tmp_path):
    cli("init")
    csv = tmp_path / "one.csv"
    csv.write_text(
        "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\na,g,A,B,s,0.5,0.2,0.6,0.01\na,g,A,B,s,0.5,0.21,0.4,0.01\n"
    )
    table = cli("ingest", csv, "--evidence", "synthetic")["result"]["table_id"]
    result = cli("crosscheck", table)
    assert result["status"] == "inconclusive" and result["metrics"]["mae"] is None
    text = cli("crosscheck", table, human=True)
    assert "0/2" in text and "inconclusive" in text and "decreases" in text
    assert "feed alone" not in text


def test_commands_are_discoverable():
    text = parser().format_help()
    assert "--human" in text and "--project" in text
    assert all(text.count(name) == 1 for name in ("history", "holdout", "compare"))


def test_demo_to_report_and_back(cli, tmp_path):
    out = tmp_path / "report folder"
    demo = cli("demo", "--offline", "--out", out)
    assert {p.name for p in out.iterdir()} == {"manifest.json", "points.csv", "report.html"}
    ids = [demo["original_job"], demo["refit_job"]]
    history = cli("history")
    assert {i["job_id"] for i in history["items"] if i["type"] == "fit"} == set(ids)
    assert cli("history", "--limit", 1)["next_offset"] == 1
    assert ids[0] in cli("history", human=True)
    comparison = cli("compare", *ids)
    assert comparison["delta"]["r1"] == pytest.approx(0, abs=1e-6)
    summary = cli("compare", *ids, human=True)
    assert "r2" in summary and "descriptive_only" not in summary
    assert "synthetic" in summary and "precision" in summary
    assert history == cli("history")


def test_demo_reserves_output_before_start(cli, tmp_path):
    cli("demo", "--offline", "--out", tmp_path, code=2)
    assert not (tmp_path / "study").exists()


def test_score_whole_batch(cli):
    cli("init")
    source = Path(__file__).resolve().parents[1] / "examples" / "synthetic.csv"
    table = cli("ingest", source, "--evidence", "synthetic")["result"]["table_id"]
    args = ("holdout", table, "--group", "g3", "--bootstrap", 10)
    before = cli("history")
    result = cli(*args)
    assert result["counts"]["test_rows"] == 3 and result["counts"]["train_groups"] == 4
    assert result["evidence"] == "synthetic" and result["table_id"] == table
    assert result["metrics"]["mae"] < result["metrics"]["baseline_mae"]
    assert "feed" in cli(*args, human=True).lower()
    assert "uncertainty" in str(cli(*args, "--weighting", "inverse_variance", code=2))
    cli(*args, "--group", "missing", code=2)
    assert before == cli("history")


def test_report_cannot_contain_project(tmp_path, monkeypatch):
    out = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "polymermcp",
            "demo",
            "--offline",
            "--project",
            str(out / "study"),
            "--out",
            str(out),
            "--json",
        ],
    )
    assert main() == 2
    assert not out.exists()


def test_unicode_report_path_when_redirected(tmp_path):
    import os
    import subprocess

    out = tmp_path / "report-Δ"
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "polymermcp",
            "demo",
            "--offline",
            "--project",
            str(tmp_path / "study"),
            "--out",
            str(out),
            "--human",
        ],
        check=False,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        timeout=90,
    )
    assert p.returncode == 0, p.stderr
    assert "Δ".encode() in p.stdout and (out / "report.html").is_file()


def test_human_rollback_is_a_switch():
    from polymermcp.updater import _switch_command

    assert _switch_command(["--human", "rollback"])
    assert _switch_command(["--project", "study", "--human", "update"])
    assert not _switch_command(["--human", "history"])


def test_control_warning_and_last_page(cli, tmp_path):
    cli("init")
    csv = tmp_path / "control.csv"
    example = Path(__file__).resolve().parents[1] / "examples" / "synthetic.csv"
    csv.write_text(example.read_text().rstrip() + "\ncontrol,g6,A,B,standard,0,0.2,0,0.01\n")
    table = cli("ingest", csv, "--evidence", "synthetic")["result"]["table_id"]
    assert "Pure feed" in cli("holdout", table, "--group", "g6", "--bootstrap", 10, human=True)
    assert "ingest" not in cli("history", "--offset", 10, human=True)


def test_describe(cli):
    cli("init")
    example = Path(__file__).resolve().parents[1] / "examples" / "synthetic.csv"
    table = cli("ingest", example, "--evidence", "synthetic")["result"]["table_id"]
    data = cli("describe", table)["result"]
    assert data["rows"] == 15 and data["groups"] == 5
    assert data["evidence"] == "synthetic" and not data["eligible_inverse_variance"]
    assert "15 rows" in cli("describe", table, human=True)
