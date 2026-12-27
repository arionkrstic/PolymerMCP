"""End-to-end synthetic case; independent analytic data, never observations from a lab."""

from importlib.resources import files
from math import sqrt
from pathlib import Path

from .domain import Problem
from .service import call
from .store import Project


def demo(project: Path) -> dict:
    if not Project(project, create=True).is_empty():
        raise Problem("exists", "Choose a new project for the synthetic example")

    def run(op, **kw):
        return call(project, op, kw, background=False)["result"]

    def analyze(csv, label, previous=None):
        source = run("stage", csv=csv, evidence="synthetic", standard=True, request_id=label)
        table = run("ingest", **source, format="iupac_v1", previous=previous, request_id=label)[
            "table_id"
        ]
        job = run(
            "fit",
            table_id=table,
            pair={"m1_id": "A", "m2_id": "B"},
            weighting="inverse_variance",
            bootstrap=5,
            seed=42,
            request_id=label,
        )["job_id"]
        fit = run("result", job_id=job)
        if fit["status"] != "ok" or abs(fit["r1"] - 2) > 0.002 or abs(fit["r2"] - 0.5) > 0.0005:
            raise Problem("demo_failed", "Could not recover the analytic ratios")
        return table, job, fit

    csv = files("polymermcp").joinpath("synthetic.csv").read_text(encoding="utf8").rstrip() + "\n"
    table, job, fit = analyze(csv, "original")
    grid = [{"f0": f, "X": x, "dF": 0.01} for f in (0.2, 0.4, 0.6, 0.8) for x in (0.2, 0.5)]
    ranked = run("information", job_id=job, grid=grid)["ranked"]
    f = ranked[0]["f0"]
    x = ranked[0]["X"]
    held = run("predict", job_id=job, f0=f, X=x)
    z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
    synthetic = f * (1 - z * z) / x
    if abs(held["F1_cumulative"] - synthetic) > 1e-6:
        raise Problem("demo_failed", "Holdout prediction differs from analytic reference")
    _, new, refit = analyze(
        csv + f"run6,g6,A,B,standard,{f},{x},{synthetic},0.01\n", "revision", table
    )
    report = run("export", request_id="report", job_id=new)
    replay = run("replay", job_id=job)
    if not replay["matched"]:
        raise Problem("demo_failed", "Replayed fit changed")
    return {
        "ok": True,
        "evidence": "synthetic",
        "r1": fit["r1"],
        "r2": fit["r2"],
        "original_job": job,
        "refit_job": new,
        "matched": replay["matched"],
        "recommended": ranked[0],
        "holdout": held,
        "synthetic_F": synthetic,
        "refit": [refit["r1"], refit["r2"]],
        "report": report,
    }