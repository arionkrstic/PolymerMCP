import json
from pathlib import Path
from runpy import run_path

import pytest

from polymermcp import service
from polymermcp.store import Project

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_synthetic_ask_tell(monkeypatch):
    call = service.call
    fits, replays = {}, {}
    alternatives = []

    def observe(root, name, args, **kwargs):
        response = call(root, name, args, **kwargs)
        result = response["result"]
        if name == "information":
            assert result["review_required"]
            assert args["grid"] == json.loads((EXAMPLES / "grid.json").read_text(encoding="utf8"))
            for point in result["ranked"]:
                alternatives.append((point["f0"], point["X"], point["dF"]))
                point["prediction"] = 0.123  # A copied prediction must fail even on noiseless data.
        elif name == "result":
            assert result["status"] == "ok" and result["inputs"]["evidence"] == "synthetic"
            assert (result["r1"], result["r2"]) == pytest.approx((2, 0.5), rel=1e-3)
            fits[args["job_id"]] = Project(root).get(result["inputs"]["table_id"])
        elif name == "replay":
            replays[args["job_id"]] = result["matched"]
        return response

    monkeypatch.setattr(service, "call", observe)
    run_path(str(EXAMPLES / "ask_tell.py"), run_name="__main__")

    original, revision = fits.values()
    assert replays == {job: True for job in fits}
    assert original["id"] in revision["parents"]
    before, after = original["data"]["rows"], revision["data"]["rows"]
    assert len(before) == 15 and after[:-1] == before
    row = after[-1]
    assert row["run_id"] not in {r["run_id"] for r in before}
    assert row["group"] not in {r["group"] for r in before}
    assert (row["f0"], row["X"], row["dF"]) in alternatives[1:]
    # Independent mass balance: the fraction of M1 remaining is the square of M2's.
    f, x, observed = row["f0"], row["X"], row["F"]
    assert 1 - x * observed / f == pytest.approx((1 - x * (1 - observed) / (1 - f)) ** 2, abs=1e-12)
