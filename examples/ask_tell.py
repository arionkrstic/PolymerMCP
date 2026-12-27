"""Run `python examples/ask_tell.py` with polymermcp installed. Synthetic data only.

The grid is approved for this numerical exercise only. Rankings compare single
alternatives, not a batch or a safety assessment. No experiment is authorized or run.
"""

import json
from importlib.resources import files
from math import isclose, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from polymermcp.service import call
from polymermcp.store import Project


def synthetic_F(f: float, x: float) -> float:
    # Independent of the fit: for the fixture's r1=2, r2=1/2, the remaining
    # fractions of M1 and M2 are z² and z. Solve f*z² + (1-f)*z = 1-x.
    z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
    return f * (1 - z * z) / x


def run(root: Path) -> None:
    def request(operation, **args):
        return call(root, operation, args, background=False)["result"]

    def fit(csv, label, previous=None):
        source = request("stage", csv=csv, evidence="synthetic", standard=True, request_id=label)
        table = request(
            "append" if previous else "ingest",
            **source,
            format="iupac_v1",
            previous=previous,
            request_id=label,
        )["table_id"]
        job = request(
            "fit",
            table_id=table,
            pair={"m1_id": "A", "m2_id": "B"},
            weighting="inverse_variance",
            bootstrap=5,
            seed=42,
            request_id=label,
        )["job_id"]
        result = request("result", job_id=job)
        r1, r2 = result["r1"], result["r2"]
        if result["status"] != "ok" or not (
            isclose(r1, 2, rel_tol=1e-3) and isclose(r2, 0.5, rel_tol=1e-3)
        ):
            raise RuntimeError(f"{label}: failed to recover the synthetic ratios")
        print(f"{label}: r1={r1:.5g}, r2={r2:.5g}")
        return table, job

    csv = files("polymermcp").joinpath("synthetic.csv").read_text(encoding="utf8").rstrip() + "\n"
    table, original = fit(csv, "original")
    grid = json.loads(Path(__file__).with_name("grid.json").read_text(encoding="utf8"))
    ask = request("information", job_id=original, grid=grid)
    options = [{k: p[k] for k in ("f0", "X", "dF")} for p in ask["ranked"]]
    print("Ranked alternatives for review:", options)

    # Emulate a reviewer choosing the higher conversion, not automatically taking rank 1.
    choice = {"f0": 0.4, "X": 0.5, "dF": 0.01}
    if not ask["review_required"] or choice not in grid or choice not in options:
        raise RuntimeError("Expected a reviewed choice from the approved grid")
    f, x = choice["f0"], choice["X"]
    observed = synthetic_F(f, x)
    print(f"Reviewed choice: {choice}; synthetic F={observed:.8g}")
    row = f"run6,g6,A,B,standard,{f},{x},{observed},{choice['dF']}\n"
    revision, refit = fit(csv + row, "refit", previous=table)

    if table not in request("provenance", run_id=revision)["parents"]:
        raise RuntimeError("Missing original table in revision history")
    for job in (original, refit):
        if not request("replay", job_id=job)["matched"]:
            raise RuntimeError(f"Replay mismatch for {job}")
    print("Verified table ancestry; original and refit replays matched.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Project(Path(tmp), create=True).root)
