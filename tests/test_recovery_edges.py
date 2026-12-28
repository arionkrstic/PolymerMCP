from pathlib import Path

import pytest

from polymermcp import jobs, service
from polymermcp.store import Project, restore


@pytest.mark.parametrize("cancel", [False, True])
def test_replay_fit_after_restoring_running_job(tmp_path, monkeypatch, cancel):
    now = 1000
    monkeypatch.setattr(jobs, "_now", lambda: now)
    monkeypatch.setattr(service, "start", lambda _: None)
    project = Project(tmp_path / "original", create=True)
    csv = (Path(__file__).parents[1] / "examples/synthetic.csv").read_text(encoding="utf8")
    source = service.call(
        project.root,
        "poly_stage",
        {"request_id": "source", "csv": csv, "standard": True, "evidence": "synthetic"},
    )["result"]
    table = service.call(
        project.root, "poly_ingest", {"request_id": "table", "format": "iupac_v1", **source}
    )
    args = {
        "request_id": "fit",
        "table_id": table["run_id"],
        "pair": {"m1_id": "A", "m2_id": "B"},
        "weighting": "uniform",
        "bootstrap": 1,
        "seed": 1,
    }
    job_id = service.call(project.root, "poly_fit", args)["result"]["job_id"]
    snapshot = tmp_path / "snapshot"

    def capture(kind, payload, control):
        control.report(0.05, {"step": "validated"})
        if cancel:
            service.call(project.root, "poly_cancel", {"request_id": "stop", "job_id": job_id})
        project.backup(snapshot)
        return {"warnings": []}

    assert jobs.Queue(project.root).run_one(capture)
    root = tmp_path / "restored"
    restore(snapshot, root)
    assert service.call(root, "poly_fit", args, background=False)["result"]["state"] == "running"

    now += jobs._LEASE_SECONDS
    replay = service.call(root, "poly_fit", args, background=False)["result"]
    assert replay == {"job_id": job_id, "state": "cancelled" if cancel else "succeeded"}
    row = jobs.Queue(root).get(job_id)
    assert row["attempt"] == (1 if cancel else 2)
    assert row["progress"] == (0.05 if cancel else 1)
