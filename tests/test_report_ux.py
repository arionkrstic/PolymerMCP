import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import pytest

from polymermcp import inference
from polymermcp.report import render


@pytest.fixture
def rows():
    with (Path(__file__).parents[1] / "examples" / "synthetic.csv").open() as f:
        return [
            dict(
                run_id=r["run_id"],
                group=r["group"],
                **{k: float(r[k]) for k in ("f0", "X", "F", "dF")},
            )
            for r in csv.DictReader(f)
        ]


def export(fit):
    inputs = {
        "pair": {"m1_id": "A", "m2_id": "B"},
        "evidence": "synthetic",
        "conditions": "<script>&",
    }
    return render({"data": {"job_id": "job", "inputs": inputs, "fit": fit}})


def charts(page):
    return [ElementTree.fromstring(svg) for svg in re.findall(r"<svg.*?</svg>", page, re.DOTALL)]


def test_exact_fit_and_artifacts(rows):
    fit = inference.fit(rows, bootstrap=3)
    assets = export(fit)
    page = assets["report.html"].decode()
    assert "15 observations in 5 groups" in page and "RMSE &lt; 0.000001" in page
    assert "3 of 3" in page and "Too few" in page and "95%" not in page
    assert "&lt;script&gt;&amp;" in page and "<script" not in page and "https:" not in page
    assert "<details>" in page and "Closed binary batch" in page
    parity, residual = charts(page)
    assert len(parity.findall(".//rect")) == 15
    marks = residual.findall(".//rect")
    assert len(marks) == 15 and len({m.get("y") for m in marks}) == 1
    assert {"+0.001", "−0.001"} <= set(residual.itertext())
    manifest = json.loads(assets["manifest.json"])
    assert manifest["data"]["fit"] == fit
    assert manifest["replay"] == "polymermcp replay job --project ." in page
    points = list(csv.DictReader(assets["points.csv"].decode().splitlines()))
    assert [float(p["residual"]) for p in points] == [p["residual"] for p in fit["points"]]


def test_signed_residuals_and_no_bootstrap():
    # Symmetric deviations at the same conversion give residuals +0.2, -0.2 and 0.
    rows = [
        {"run_id": str(i), "group": "g", "f0": 0.5, "X": x, "F": y}
        for i, (x, y) in enumerate([(0.6, 0.7), (0.6, 0.3), (0.2, 0.5)])
    ]
    page = export(inference.fit(rows, bootstrap=0))["report.html"].decode()
    assert "Bootstrap was not requested" in page and "Too few" not in page
    assert "3 observations in 1 group." in page and "Errors are larger than expected" in page
    assert "RMSE 0.163" in page and "maximum absolute error 0.2" in page
    _, residual = charts(page)
    labels = list(residual.itertext())
    assert "Observed − fitted (mole fraction)" in labels and "Conversion (mole fraction)" in labels
    positive, negative, zero = residual.findall(".//rect")
    assert float(positive.get("y")) < float(zero.get("y")) < float(negative.get("y"))
    assert float(zero.get("x")) < float(positive.get("x")) == float(negative.get("x"))


def test_single_observation(rows):
    page = export(inference.fit(rows[:1], bootstrap=3))["report.html"].decode()
    assert "inconclusive" in page and "exploratory" in page and "0 of 3" in page
    assert "1 observation in 1 group" in page and "weak identification" not in page
    assert [len(svg.findall(".//rect")) for svg in charts(page)] == [1, 1]


def test_bootstrap_precision(rows):
    fit = inference.fit(rows, bootstrap=0)
    fit["draws"] = [[1.9, 0.4], [2.1, 0.6]] * 50
    fit["diagnostics"].update(bootstrap_requested=100, bootstrap_accepted=100)
    fit["joint_uncertainty"]["percentiles_95"] = [[1.9, 2.1], [0.4, 0.6]]
    assert "Marginal 95%" in export(fit)["report.html"].decode()
    fit["draws"].pop()
    fit["diagnostics"]["bootstrap_accepted"] = 99
    assert "95%" not in export(fit)["report.html"].decode()
    fit["draws"].append([2.1, 0.6])
    fit["diagnostics"]["bootstrap_accepted"] = 100
    fit["joint_uncertainty"]["percentiles_95"][0] = [2, 2.000001]
    page = export(fit)["report.html"].decode()
    assert "spread" in page and "95%" not in page


def test_nonconvergence(rows, monkeypatch):
    monkeypatch.setattr(inference, "_solve", lambda *args: None)
    page = export(inference.fit(rows))["report.html"].decode()
    assert "15 observations in 5 groups" in page and "did not converge" in page
    assert "<svg" not in page and "RMSE" not in page and "95%" not in page
