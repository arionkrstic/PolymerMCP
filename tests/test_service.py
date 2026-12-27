from pathlib import Path

import pytest

from polymermcp.domain import Problem
from polymermcp.service import call
from polymermcp.store import Project


def test_staging(tmp_path):
    Project(tmp_path, create=True)
    data = {
        "request_id": "k",
        "csv": Path("examples/synthetic.csv").read_text(),
        "standard": False,
        "evidence": "synthetic",
    }
    stage = call(tmp_path, "poly_stage", data)
    assert call(tmp_path, "poly_stage", data) == stage
    with pytest.raises(Problem, match="request|Request"):
        call(tmp_path, "poly_stage", dict(data, evidence="measured"))
    args = {"request_id": "k", **stage["result"], "format": "iupac_v1"}
    ingested = call(tmp_path, "poly_ingest", args)
    assert call(tmp_path, "poly_ingest", args) == ingested
    args = {
        "request_id": "f",
        "pair": {"m1_id": "A", "m2_id": "B"},
        "table_id": ingested["run_id"],
        "bootstrap": 1,
        "weighting": "inverse_variance",
        "seed": 1,
    }
    with pytest.raises(Problem, match="standard"):
        call(tmp_path, "poly_fit", args)
    with pytest.raises(Problem, match="pair"):
        call(tmp_path, "poly_fit", dict(args, pair={"m1_id": "B", "m2_id": "A"}))
    elsewhere = tmp_path / "other"
    Project(elsewhere, create=True)
    with pytest.raises(Problem):
        call(elsewhere, "poly_artifact", {"artifact_id": stage["result"]["artifact_id"]})
