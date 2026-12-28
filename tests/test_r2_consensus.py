"""Synthetic closed-batch checks; no optional dependency required for the core tests."""

import json
import math
from copy import deepcopy
from importlib import metadata

import pytest

from polymermcp import design, engines, kinetics
from polymermcp import engine_consensus as consensus
from polymermcp.domain import Problem


def _ideal() -> dict:
    return {
        "r1": 1,
        "r2": 1,
        "weighting": "uniform",
        "include_polykin": False,
        "rows": [
            {"f0": 0.25, "X": 0.2, "F": 0.27},
            {"f0": 0.75, "X": 0.1, "F": 0.75},
            {"f0": 0.25, "X": 0.1, "F": 0.25},
            {"f0": 0.25, "X": 0.2, "F": 0.24},
        ],
    }


def test_analytic_example_keeps_failed_coarse_check() -> None:
    payload = consensus.example()
    original = deepcopy(payload)
    result = consensus.run(payload)
    assert payload == original
    payload["rows"].clear()
    payload["grid"].clear()
    assert consensus.example() == original
    json.dumps(result, allow_nan=False)
    assert result["evidence"] == "numerical_comparison"
    assert result["polykin"] == {"status": "not_requested"}
    assert result["r1"] == 2 and result["r2"] == 0.5
    for i, row in enumerate(result["rows"]):
        # Relative consumption rates 2:1 give remaining inventories f*z² and (1-f)*z.
        f, x = row["f0"], row["X"]
        z = (math.sqrt((1 - f) ** 2 + 4 * f * (1 - x)) - (1 - f)) / (2 * f)
        expected = f * (1 - z**2) / x
        assert row["index"] == i
        assert row["predictions"]["native"] == pytest.approx(expected, abs=1e-9)
        assert row["residuals"]["native"] == pytest.approx(expected - row["F"], abs=1e-9)
        assert row["polykin"] is None
    coarse = result["comparisons"]["iupac_0.001"]
    fine = result["comparisons"]["iupac_0.00001"]
    assert not coarse["agrees_fraction"] and not coarse["agrees_sse"]
    assert fine["agrees_fraction"] and fine["agrees_sse"]
    for name, check in result["comparisons"].items():
        worst = result["rows"][check["worst_fraction_index"]]
        assert abs(worst["native_minus_reference"][name]) == pytest.approx(
            check["max_abs_fraction_diff"], abs=1e-12
        )
        sse = sum((row["residuals"][name] / row["dF"]) ** 2 for row in result["rows"])
        assert check["reference_sse"] == pytest.approx(sse)
        assert check["sse_tolerance"] == pytest.approx(max(1e-8, 0.001 * sse))
    assert not result["all_agree"]


def test_grouped_drift_duplicates_and_independent_measurement_errors(monkeypatch) -> None:
    calls = []
    real_run = engines.run

    def dispatch(name, payload):
        if name == "iupac":
            assert set(payload) == {"r1", "r2", "rows", "weighting"}
            return real_run(name, payload)
        assert name == "polykin"
        calls.append(payload)
        f = payload["f0"]
        points = []
        for x in payload["X"]:
            native = {"f1": f, "F1": f, "F1_cumulative": f}
            # Deliberate discrepancy with conserved inventory, different at every X.
            other = {"f1": f - x * 0.01, "F1": f, "F1_cumulative": f + (1 - x) * 0.01}
            points.append({"X": x, "polykin": other, "polymermcp": native})
        return {
            **payload,
            "points": points,
            "engine": name,
            "engine_version": "0.8.0",
            "tolerance": 1e-6,
            "agrees": False,
            "max_abs_error": {"f1": max(payload["X"]) * 0.01, "F1": 0, "F1_cumulative": 0.009},
            "method": "RK45",
            "atol": 1e-12,
            "rtol": 1e-10,
        }

    monkeypatch.setattr(engines, "run", dispatch)
    payload = _ideal()
    baseline = consensus.run(payload)
    assert calls == [] and baseline["recommendations"] == []
    assert not baseline["comparisons"]["iupac_0.001"]["agrees_fraction"]
    assert baseline["comparisons"]["iupac_0.00001"]["agrees_fraction"]
    assert baseline["native_sse"] == pytest.approx(0.0005)
    assert baseline["largest_abs_residual"]["native"]["index"] == 0
    result = consensus.run({**payload, "include_polykin": True})
    assert sorted((c["f0"], c["X"]) for c in calls) == [(0.25, [0.1, 0.2]), (0.75, [0.1])]
    assert not result["all_agree"]
    assert result["polykin"]["status"] == "compared"
    assert not result["polykin"]["agrees"]
    assert result["polykin"]["max_abs_error"]["f1"] == pytest.approx(0.002)
    assert not result["comparisons"]["polykin"]["agrees_sse"]
    poly_sse = sum(r["residuals"]["polykin"] ** 2 for r in result["rows"])
    assert result["comparisons"]["polykin"]["reference_sse"] == pytest.approx(poly_sse)
    for i, row in enumerate(result["rows"]):
        obs = payload["rows"][i]
        assert (row["index"], row["F"]) == (i, obs["F"])
        assert row["native"]["F1"] == pytest.approx(obs["f0"])
        diff = 0.01 * (1 - obs["X"])
        assert row["native_minus_reference"]["polykin"] == pytest.approx(-diff)
        assert row["polykin_abs_error"]["F1_cumulative"] == pytest.approx(diff)
        assert row["residuals"]["polykin"] == pytest.approx(obs["f0"] + diff - obs["F"])
    assert result["rows"][0]["predictions"] == result["rows"][3]["predictions"]
    assert result["rows"][0]["residuals"] != result["rows"][3]["residuals"]
    spreads = [
        max(r["predictions"].values()) - min(r["predictions"].values()) for r in result["rows"]
    ]
    assert result["largest_numerical_spread"]["value"] == max(spreads)


def test_numerical_pass_does_not_require_zero_measured_residual() -> None:
    row = {"f0": 0.25, "X": 0.001, "F": 0.35}
    result = consensus.run({**_ideal(), "rows": [row]})
    assert result["all_agree"]
    assert result["largest_abs_residual"]["native"]["value"] == pytest.approx(0.1)
    assert result["rows"][0]["numerical_spread"] < 1e-4


def test_ranking_uses_standard_uncertainty_even_for_uniform_sse() -> None:
    payload = _ideal()
    payload["rows"] = [{**row, "dF": 0.02} for row in payload["rows"]]
    grid = [{"f0": 0.4, "X": 0.1234, "dF": sd} for sd in (0.04, 0.01)]
    result = consensus.run({**payload, "grid": grid})
    rows = [dict(row, run_id=str(i), group="g") for i, row in enumerate(payload["rows"])]
    assert result["recommendations"] == design.information(rows, 1, 1, grid)
    best = result["recommendations"][0]
    assert best["dF"] == 0.01
    assert best["logdet_gain"] == pytest.approx(math.log1p((best["uncertainty"] / 0.01) ** 2))
    assert result["native_sse"] == pytest.approx(0.0005)
    singular = consensus.run({**payload, "rows": payload["rows"][:1], "grid": grid})
    assert singular["recommendations"][0]["singular"]
    assert singular["recommendations"][0]["uncertainty"] is None


@pytest.mark.parametrize(
    "change, field",
    [
        ({"include_polykin": 1}, "include_polykin"),
        ({"path": "input.json"}, "payload"),
        ({"r1": True}, "r1"),
        ({"r2": math.inf}, "r2"),
        ({"rows": [{"f0": 0.4, "X": 0.2001, "F": 0.4}]}, "rows[0].X"),
        ({"rows": [{"f0": 0.1, "X": 0.9, "F": 0.8}]}, "rows[0].F"),
        ({"weighting": "inverse_variance"}, "rows[0].dF"),
        ({"grid": None}, "grid"),
        ({"grid": []}, "grid"),
        ({"grid": [{"f0": 0.2, "X": 0.3, "dF": 0.02}]}, "rows[0].dF"),
        ({"grid": [{"f0": 0.2, "X": 0.3, "dF": 0.02}] * 25}, "grid"),
        ({"rows": [{"f0": i / 10, "X": 0.1, "F": 0.5} for i in range(1, 10)]}, "rows"),
    ],
)
def test_refuse_before_optional_dispatch(change, field, monkeypatch) -> None:
    monkeypatch.setattr(engines, "run", lambda *_: pytest.fail("unexpected engine call"))
    with pytest.raises(Problem) as exc:
        consensus.run({**_ideal(), "include_polykin": True, **change})
    assert exc.value.detail["code"] == "invalid_input"
    assert field in exc.value.detail["fields"]


@pytest.mark.parametrize("change", [{"X": 1}, {"dF": False}, {"dF": 0}, {"path": "x"}])
def test_bad_candidate_never_runs_polykin(change, monkeypatch) -> None:
    payload = _ideal()
    payload["rows"] = [{**row, "dF": 0.01} for row in payload["rows"]]
    grid = [{"f0": 0.25, "X": 0.123, "dF": 0.01, **change}]
    monkeypatch.setattr(engines, "run", lambda *_: pytest.fail("unexpected engine call"))
    with pytest.raises(Problem) as exc:
        consensus.run({**payload, "grid": grid, "include_polykin": True})
    assert exc.value.detail["code"] == "invalid_input"
    assert exc.value.detail["fields"][0].startswith("grid")


def test_missing_opt_in_and_overflow_are_not_silently_accepted() -> None:
    payload = _ideal()
    del payload["include_polykin"]
    with pytest.raises(Problem) as exc:
        consensus.run(payload)
    assert exc.value.detail["fields"] == ["include_polykin"]
    row = {**payload["rows"][0], "dF": 1e-300}
    with pytest.raises(Problem) as exc:
        consensus.run({**_ideal(), "rows": [row], "weighting": "inverse_variance"})
    assert exc.value.detail["code"] == "numerical_failure"


@pytest.mark.parametrize("code", ["unavailable", "version_mismatch", "numerical_failure"])
def test_requested_engine_failure_is_not_an_agreement(code, monkeypatch) -> None:
    real_run = engines.run

    def dispatch(name, payload):
        if name == "polykin":
            raise Problem(code, "synthetic refusal", ["engine"])
        return real_run(name, payload)

    monkeypatch.setattr(engines, "run", dispatch)
    with pytest.raises(Problem) as exc:
        consensus.run({**_ideal(), "include_polykin": True})
    assert exc.value.detail["code"] == code


def test_documented_example() -> None:
    from polymermcp.engine_consensus import example, run

    report = run(example())
    assert not report["comparisons"]["iupac_0.001"]["agrees_sse"]
    assert report["comparisons"]["iupac_0.00001"]["agrees_sse"]
    assert report["recommendations"][0]["rank_after"] == 2


def test_optional_installed_polykin_parity() -> None:
    try:
        installed = metadata.version("polykin")
    except metadata.PackageNotFoundError:
        pytest.skip("PolyKin is not installed")
    if installed != "0.8.0":
        pytest.skip("Requires PolyKin 0.8.0")
    payload = _ideal()
    payload.update(r1=2, r2=0.5, include_polykin=True)
    result = consensus.run(payload)
    assert result["polykin"]["agrees"]
    for row in result["rows"]:
        expected = kinetics.drift(row["f0"], 2, 0.5, [row["X"]])[0]
        for key in ("f1", "F1", "F1_cumulative"):
            assert row["polykin"][key] == pytest.approx(expected[key], abs=1e-6)
