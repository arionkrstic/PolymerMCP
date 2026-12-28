"""Terminal summaries for synthetic CLI results."""

from copy import deepcopy
from pathlib import Path

from polymermcp.cli import dispatch, parser
from polymermcp.presentation import summarize

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_synthetic_workflow(tmp_path):
    cli = parser()

    def run(name, *args):
        options = vars(cli.parse_args([name, *map(str, args)]))
        data = dispatch(tmp_path, options.pop("command"), options)
        original = deepcopy(data)
        text = summarize(name, data)
        assert data == original
        assert text and text.isascii() and len(text) < 500
        return data, text

    dispatch(tmp_path, "init", {})
    csv = EXAMPLES / "synthetic.csv"
    _, dry = run("ingest", csv, "--dry-run")
    assert "15" in dry and "not saved" in dry.lower()
    data, imported = run("ingest", csv, "--standard", "--evidence", "synthetic")
    table = data["result"]["table_id"]
    assert table in imported and "15" in imported
    data, fit = run("fit", table, "--bootstrap", 4)
    job = data["result"]["job_id"]
    assert job in fit and "r1 = 2" in fit and "r2 = 0.5" in fit
    _, state = run("job", job)
    assert job in state and "succeeded" in state and "100%" in state
    data, result = run("result", job)
    assert data["run_id"] in result and "synthetic" in result and "RMSE" in result
    assert "Too few draws" in result and "95%" not in result + fit
    _, prediction = run("predict", job, "--f0", 0.3, "--X", 0.4)
    assert "0.416667" in prediction and "cumulative" in prediction.lower()
    data, suggestion = run("suggest", job, "--grid", EXAMPLES / "grid.json")
    assert "review required" in suggestion.lower()
    assert f"f0 = {data['result']['ranked'][0]['f0']}" in suggestion
    data, exported = run("export", job, "--out", tmp_path / "report")
    assert data["run_id"] in exported and "report.html" in exported
    _, replay = run("replay", job)
    assert "matched" in replay
    _, instant = run("instant", "--f1", 0.4, "--r1", 2, "--r2", 0.5)
    assert "0.571429" in instant
    _, drift = run("drift", "--f0", 0.3, "--r1", 2, "--r2", 0.5, "--X", 0.4, 0.1)
    assert drift.index("0.416667") < drift.index("0.451625")


def test_job_state_is_not_a_fit_verdict():
    job = {"job_id": "abc123", "state": "queued"}
    text = summarize("fit", {"result": job})
    assert "abc123" in text and "queued" in text and "r1" not in text
    job.update(state="failed", messages=["Job handler failed"])
    assert "Job handler failed" in summarize("job", {"result": job})
    job = {"job_id": "abc123", "state": "succeeded", "status": "inconclusive", "r1": 0, "r2": 1.2}
    warnings = ["weak_identification", "boundary", "bootstrap_incomplete"]
    text = summarize("fit", {"result": job, "warnings": warnings})
    assert "inconclusive" in text and "r1 = 0" in text
    assert "weak" in text.lower() and "boundary" in text and "bootstrap" in text.lower()


def test_unresolved_ratios_and_mismatch():
    data = {"run_id": "run_abc", "warnings": ["nonconvergence"]}
    data["result"] = {"status": "nonconverged", "r1": None, "r2": None}
    text = summarize("result", data)
    assert "converge" in text and "None" not in text and "r1 =" not in text
    data["result"] = {"matched": False, "r1": None, "r2": None}
    text = summarize("replay", data)
    assert "did not match" in text and "None" not in text


def test_singular_design():
    top = {"f0": 0.2, "X": 0.4, "dF": 0.01, "prediction": 0.3, "singular": True}
    data = {"result": {"ranked": [top], "review_required": True}, "warnings": ["model_mismatch"]}
    text = summarize("suggest", data)
    assert "gain unavailable" in text and "mismatch" in text


def test_long_drift_has_a_bounded_preview():
    point = {"X": 0.1, "f1": 0.5, "F1": 0.5, "F1_cumulative": 0.5}
    text = summarize("drift", {"result": {"points": [point] * 100}})
    assert "100" in text and "--json" in text and len(text) < 500


def test_unsupported_output_falls_back():
    assert summarize("lookup", {"result": {"records": []}}) is None
    assert summarize("predict", {"result": {}}) is None
