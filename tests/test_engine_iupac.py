import copy
import decimal
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from polymermcp import engine_iupac, kinetics
from polymermcp.domain import Problem


def _analytic_f(f0: float, x: float) -> float:
    """Closed-form cumulative M1 fraction for ideal pair r1=2, r2=0.5."""
    q = 1.0 - f0
    z = 2.0 * (1.0 - x) / (q + math.sqrt(q * q + 4.0 * f0 * (1.0 - x)))
    return f0 * (1.0 - z * z) / x


def _fraction_v15(f0: Fraction, r1: Fraction, r2: Fraction, milli: int) -> Fraction:
    """Independent exact-rational implementation of the pinned V15 Numint recurrence."""
    step = Fraction(1, 1000)

    def inst(f: Fraction) -> Fraction:
        q = 1 - f
        num = r1 * f * f + f * q
        den = r1 * f * f + 2 * f * q + r2 * q * q
        return num / den

    convs = Fraction(0)
    f1_tot_est = inst(f0)
    f1_av_est = Fraction(0)
    i_val = 0
    while i_val < milli:
        i_val += 1
        convs += step
        fnew = (f0 - (f1_tot_est / i_val) * convs) / (1 - convs)
        f1_tot_est += f1_av_est
        f1_av_est = inst(fnew)
    return f1_tot_est / milli


def _noisy_fixture() -> list[dict]:
    csv_path = Path(__file__).parents[1] / "examples" / "synthetic.csv"
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split(",")
    rows: list[dict] = []
    for i, line in enumerate(lines[1:]):
        record = dict(zip(header, line.split(","), strict=True))
        rows.append(
            {
                "f0": float(record["f0"]),
                "X": float(record["X"]),
                "F": float(record["F"]) + (i % 5 - 2) * 0.003,
                "dF": 0.005 * (1 + i % 3),
            }
        )
    return rows


def test_example_is_fresh_and_runs_cleanly():
    first = engine_iupac.example()
    second = engine_iupac.example()
    assert first == second
    assert first is not second
    assert first["rows"] is not second["rows"]
    assert first["rows"][0] is not second["rows"][0]
    assert set(first) == {"r1", "r2", "weighting", "rows"}
    assert 1 <= len(first["rows"]) <= 40
    first["rows"][0]["F"] = 0.123
    assert second["rows"][0]["F"] != 0.123

    payload = engine_iupac.example()
    snapshot = copy.deepcopy(payload)
    result = engine_iupac.run(payload)
    assert payload == snapshot
    encoded = json.dumps(result, allow_nan=False)
    note = result["note"].lower()
    assert "numerical comparison at fixed ratios" in note
    assert "no experimental data" not in note
    assert "not fitting, experimental validation, or endorsement" in note
    assert "endorse" not in note or "no " in note or "not " in note
    assert encoded

    ref = result["reference"]
    assert ref["license"] == "CC0-1.0"
    assert ref["url"] == (
        "https://raw.githubusercontent.com/IUPAC-Polymer-Division/Reactivity-Ratios/"
        "03f7e02c372c4e5c57ceb4b43d429eff7c813586/IUPAC%20f0XF%20method%20in%20PythonV15.py"
    )
    assert ref["sha256"] == "e354fea4df0b21c60185f21800d297265b91e6d7487d246cc2801de51b18ae5f"
    assert ref["lines"] == "61-94"
    assert isinstance(ref["changes"], list) and len(ref["changes"]) >= 3
    assert result["native_solver"] == kinetics.SOLVER_INFO
    assert result["evidence"] == "numerical_comparison"
    assert result["tolerances"] == {
        "fraction_abs": 1e-4,
        "sse_abs_floor": 1e-8,
        "sse_rel": 1e-3,
    }

    coarse = result["comparisons"]["0.001"]
    refined = result["comparisons"]["0.00001"]
    assert coarse["step"] == 0.001
    assert refined["step"] == 0.00001
    assert coarse["agrees_fraction"] is False
    assert coarse["agrees_sse"] is False
    assert refined["agrees_fraction"] is True
    assert refined["agrees_sse"] is True
    assert coarse["max_abs_fraction_diff"] > 1e-4
    assert coarse["sse_abs_diff"] > coarse["sse_tolerance"]
    assert refined["max_abs_fraction_diff"] <= 1e-4
    assert refined["sse_abs_diff"] <= refined["sse_tolerance"]


def test_independent_analytic_closed_form():
    rows = [
        {"f0": 0.5, "X": 0.5, "F": (math.sqrt(5.0) - 1.0) / 2.0},
        {"f0": 0.3, "X": 0.4, "F": 5.0 / 12.0},
        {"f0": 0.7, "X": 0.6, "F": _analytic_f(0.7, 0.6)},
    ]
    result = engine_iupac.run({"r1": 2.0, "r2": 0.5, "weighting": "uniform", "rows": rows})
    assert result["rows"][0]["native_F"] == pytest.approx((math.sqrt(5.0) - 1.0) / 2.0, abs=1e-12)
    assert result["rows"][1]["native_F"] == pytest.approx(5.0 / 12.0, abs=1e-12)
    assert result["rows"][2]["native_F"] == pytest.approx(_analytic_f(0.7, 0.6), abs=1e-12)
    assert result["native_sse"] < 1e-22

    # When observed F equals exact analytic predictions, fraction and SSE flags stay separate:
    # at step 0.00001 the fraction error is well under 1e-4 while SSE tol hits the 1e-8 floor.
    refined = result["comparisons"]["0.00001"]
    assert refined["agrees_fraction"] is True
    assert refined["sse_tolerance"] == max(1e-8, 1e-3 * abs(refined["reference_sse"]))
    assert refined["agrees_sse"] is (refined["sse_abs_diff"] <= refined["sse_tolerance"])

    coarse = result["comparisons"]["0.001"]
    assert coarse["agrees_fraction"] is False
    assert coarse["agrees_sse"] is False
    assert coarse["max_abs_fraction_diff"] > 1e-4


def test_pinned_nonneutral_v15_recurrence():
    # Exact hand-derived V15 recurrence values for r1=2, r2=0.5, f0=0.5, step=0.001:
    # k=1: F_0 = 2/3
    # k=2: (F_0 + F_1)/2 = 8989/13485
    # k=3: (F_0 + F_1 + F_2)/3 = 30289559/45430965 (> 2/3 due to V15's lagged update)
    expected_ideal = {
        0.001: 2 / 3,
        0.002: 8989 / 13485,
        0.003: 30289559 / 45430965,
    }
    rows_ideal = [{"f0": 0.5, "X": x, "F": _analytic_f(0.5, x)} for x in (0.003, 0.001, 0.002)]
    res_ideal = engine_iupac.run({"r1": 2.0, "r2": 0.5, "weighting": "uniform", "rows": rows_ideal})
    coarse_ideal = res_ideal["comparisons"]["0.001"]["rows"]
    assert [r["X"] for r in coarse_ideal] == [0.003, 0.001, 0.002]
    for row in coarse_ideal:
        assert row["reference_F"] == pytest.approx(expected_ideal[row["X"]], rel=0, abs=1e-14)
    # Confirm V15 lagged value at X=0.003 rises above 2/3 while native cumulative falls below 2/3.
    assert coarse_ideal[0]["reference_F"] > 2 / 3
    assert coarse_ideal[0]["native_F"] < 2 / 3

    # Non-ideal asymmetric pair r1=3, r2=0.4, f0=0.3: first step is exactly 240/443.
    r1_q, r2_q, f0_q = Fraction(3), Fraction(2, 5), Fraction(3, 10)
    assert float(_fraction_v15(f0_q, r1_q, r2_q, 1)) == pytest.approx(240 / 443, rel=0, abs=1e-15)
    millis = [5, 2, 1, 3]
    rows_asym = [{"f0": 0.3, "X": m / 1000, "F": 0.5} for m in millis]
    res_asym = engine_iupac.run({"r1": 3.0, "r2": 0.4, "weighting": "uniform", "rows": rows_asym})
    coarse_asym = res_asym["comparisons"]["0.001"]["rows"]
    for m, row in zip(millis, coarse_asym, strict=True):
        expected = float(_fraction_v15(f0_q, r1_q, r2_q, m))
        assert row["reference_F"] == pytest.approx(expected, rel=0, abs=1e-14)


def test_preserves_coarse_failure_like_inference_doc():
    rows = _noisy_fixture()
    result = engine_iupac.run(
        {"r1": 2.05344701, "r2": 0.51539590, "weighting": "inverse_variance", "rows": rows}
    )
    for key in ("0.001", "0.00001"):
        comp = result["comparisons"][key]
        assert comp["max_abs_fraction_diff"] == max(r["abs_fraction_diff"] for r in comp["rows"])
        assert comp["sse_tolerance"] == max(1e-8, 1e-3 * abs(comp["reference_sse"]))
        for row in comp["rows"]:
            assert row["agrees_fraction"] is (row["abs_fraction_diff"] <= 1e-4)
        assert comp["agrees_fraction"] is (comp["max_abs_fraction_diff"] <= 1e-4)
        assert comp["agrees_sse"] is (comp["sse_abs_diff"] <= comp["sse_tolerance"])

    coarse = result["comparisons"]["0.001"]
    refined = result["comparisons"]["0.00001"]
    assert coarse["agrees_fraction"] is False
    assert coarse["agrees_sse"] is False
    assert coarse["max_abs_fraction_diff"] > 7e-4
    assert coarse["sse_abs_diff"] > 0.09
    assert refined["agrees_fraction"] is True
    assert refined["agrees_sse"] is True
    assert refined["max_abs_fraction_diff"] < 1e-5
    assert refined["sse_abs_diff"] < 2e-4


def test_unsorted_and_duplicate_rows_restore_order():
    rows = [
        {"f0": 0.7, "X": 0.4, "F": _analytic_f(0.7, 0.4) + 0.002, "dF": 0.01},
        {"f0": 0.3, "X": 0.5, "F": _analytic_f(0.3, 0.5) - 0.003, "dF": 0.02},
        {"f0": 0.3, "X": 0.2, "F": _analytic_f(0.3, 0.2) + 0.004, "dF": 0.005},
        {"f0": 0.3, "X": 0.5, "F": _analytic_f(0.3, 0.5) + 0.005, "dF": 0.01},
        {"f0": 0.7, "X": 0.4, "F": _analytic_f(0.7, 0.4) - 0.001, "dF": 0.015},
        {"f0": 0.7, "X": 0.1, "F": _analytic_f(0.7, 0.1) + 0.001, "dF": 0.008},
    ]
    res = engine_iupac.run({"r1": 2.0, "r2": 0.5, "weighting": "inverse_variance", "rows": rows})
    for key in ("0.001", "0.00001"):
        comp_rows = res["comparisons"][key]["rows"]
        assert [r["index"] for r in comp_rows] == list(range(len(rows)))
        for orig, out in zip(rows, comp_rows, strict=True):
            assert (out["f0"], out["X"], out["F"], out["dF"]) == (
                orig["f0"],
                orig["X"],
                orig["F"],
                orig["dF"],
            )
        # Duplicate (f0, X) entries must share identical predictions (never zero/unset).
        assert comp_rows[1]["reference_F"] == comp_rows[3]["reference_F"]
        assert comp_rows[1]["native_F"] == comp_rows[3]["native_F"]
        assert comp_rows[0]["reference_F"] == comp_rows[4]["reference_F"]
        assert comp_rows[0]["native_F"] == comp_rows[4]["native_F"]
        expected_ref_sse = sum(((r["reference_F"] - r["F"]) / r["dF"]) ** 2 for r in comp_rows)
        assert res["comparisons"][key]["reference_sse"] == pytest.approx(
            expected_ref_sse, rel=1e-12
        )

    expected_native_sse = sum(((r["native_F"] - r["F"]) / r["dF"]) ** 2 for r in res["rows"])
    assert res["native_sse"] == pytest.approx(expected_native_sse, rel=1e-12)

    shuffled = [rows[4], rows[2], rows[5], rows[0], rows[3], rows[1]]
    res_shuffled = engine_iupac.run(
        {"r1": 2.0, "r2": 0.5, "weighting": "inverse_variance", "rows": shuffled}
    )
    assert res_shuffled["native_sse"] == pytest.approx(res["native_sse"], rel=1e-12)
    for key in ("0.001", "0.00001"):
        assert res_shuffled["comparisons"][key]["reference_sse"] == pytest.approx(
            res["comparisons"][key]["reference_sse"], rel=1e-12
        )
        assert res_shuffled["comparisons"][key]["max_abs_fraction_diff"] == pytest.approx(
            res["comparisons"][key]["max_abs_fraction_diff"], rel=0, abs=1e-15
        )


def test_boundaries_accepted():
    # Exact ratio bounds (0.01 and 100), single row, uniform with omitted and None dF.
    for r1, r2, f0, x in ((0.01, 100.0, 0.5, 0.001), (100.0, 0.01, 0.5, 0.001)):
        res = engine_iupac.run(
            {
                "r1": r1,
                "r2": r2,
                "weighting": "uniform",
                "rows": [{"f0": f0, "X": x, "F": 0.5}],
            }
        )
        assert len(res["rows"]) == 1
        assert res["rows"][0]["dF"] is None
    res_none = engine_iupac.run(
        {
            "r1": 2,
            "r2": 1,
            "weighting": "uniform",
            "rows": [{"f0": 0.5, "X": 0.95, "F": 0.5, "dF": None}],
        }
    )
    assert res_none["rows"][0]["dF"] is None

    # Maximum row count (40 rows).
    forty = [{"f0": 0.5, "X": (i + 1) / 1000, "F": 0.5} for i in range(40)]
    res_40 = engine_iupac.run({"r1": 2.0, "r2": 0.5, "weighting": "uniform", "rows": forty})
    assert len(res_40["rows"]) == 40


def test_decimal_context_independence():
    rows = [{"f0": 0.5, "X": 0.123, "F": _analytic_f(0.5, 0.123)}]
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        res = engine_iupac.run({"r1": 2.0, "r2": 0.5, "weighting": "uniform", "rows": rows})
        assert len(res["rows"]) == 1
        with pytest.raises(Problem):
            engine_iupac.run(
                {
                    "r1": 2.0,
                    "r2": 0.5,
                    "weighting": "uniform",
                    "rows": [{"f0": 0.5, "X": 0.1234, "F": 0.5}],
                }
            )


def _valid_base() -> dict:
    return {
        "r1": 2.0,
        "r2": 0.5,
        "weighting": "uniform",
        "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6}],
    }


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"r1": 2.0, "r2": 0.5, "weighting": "uniform"},
        {**_valid_base(), "extra": 1},
        {**_valid_base(), "r1": 0.0},
        {**_valid_base(), "r1": 0.009},
        {**_valid_base(), "r1": 100.01},
        {**_valid_base(), "r2": -1.0},
        {**_valid_base(), "r1": True},
        {**_valid_base(), "r2": False},
        {**_valid_base(), "r1": "2.0"},
        {**_valid_base(), "r1": math.nan},
        {**_valid_base(), "r2": math.inf},
        {**_valid_base(), "r1": decimal.Decimal("2.0")},
        {**_valid_base(), "r1": np.float64(2.0)},
        {**_valid_base(), "r1": 10**400},
        {**_valid_base(), "weighting": "ols"},
        {**_valid_base(), "weighting": None},
        {**_valid_base(), "weighting": 1},
        {**_valid_base(), "rows": ()},
        {**_valid_base(), "rows": []},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6}] * 41},
        {**_valid_base(), "rows": ["bad"]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "extra": 0}]},
        {**_valid_base(), "rows": [{"f0": 0.0, "X": 0.1, "F": 0.0}]},
        {**_valid_base(), "rows": [{"f0": 1.0, "X": 0.1, "F": 1.0}]},
        {**_valid_base(), "rows": [{"f0": True, "X": 0.1, "F": 0.6}]},
        {**_valid_base(), "rows": [{"f0": "0.5", "X": 0.1, "F": 0.6}]},
        {**_valid_base(), "rows": [{"f0": math.nan, "X": 0.1, "F": 0.6}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.0, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.0009, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.951, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 1.0, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1005, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.10000001, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1 + 0.2, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": math.nextafter(0.1, 1.0), "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": False, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": "0.1", "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": math.nan, "F": 0.5}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": -0.01}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 1.01}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": True}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": "0.6"}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": math.inf}]},
        # Cumulative mass-balance violations (M1 and M2 overconsumption).
        {**_valid_base(), "rows": [{"f0": 0.1, "X": 0.7, "F": 0.2}]},
        {**_valid_base(), "rows": [{"f0": 0.9, "X": 0.7, "F": 0.1}]},
        # Invalid dF under uniform and inverse_variance.
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": 0.0}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": -0.01}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": True}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": "0.01"}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": math.nan}]},
        {**_valid_base(), "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": math.inf}]},
        {
            **_valid_base(),
            "weighting": "inverse_variance",
            "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6}],
        },
        {
            **_valid_base(),
            "weighting": "inverse_variance",
            "rows": [{"f0": 0.5, "X": 0.1, "F": 0.6, "dF": None}],
        },
    ],
)
def test_rejects_invalid_inputs(payload):
    with pytest.raises(Problem):
        engine_iupac.run(payload)


def test_rejects_unsafe_intermediates_and_sse_overflow(monkeypatch):
    # Lagged V15 update overshoots physical mole fraction bounds [0, 1] at extreme ratios.
    with pytest.raises(Problem):
        engine_iupac.run(
            {
                "r1": 100.0,
                "r2": 0.01,
                "weighting": "uniform",
                "rows": [{"f0": 0.8, "X": 0.95, "F": 0.8}],
            }
        )
    with pytest.raises(Problem):
        engine_iupac.run(
            {
                "r1": 0.01,
                "r2": 100.0,
                "weighting": "uniform",
                "rows": [{"f0": 0.2, "X": 0.95, "F": 0.2}],
            }
        )
    # Valid tiny dF that overflows standardized residual squared.
    with pytest.raises(Problem):
        engine_iupac.run(
            {
                "r1": 2.0,
                "r2": 0.5,
                "weighting": "inverse_variance",
                "rows": [{"f0": 0.3, "X": 0.4, "F": 0.5, "dF": 1e-200}],
            }
        )

    def bad_drift(f0, r1, r2, xs):
        return [{"X": xs[0], "f1": 0.5, "F1": 0.5, "F1_cumulative": math.nan}]

    monkeypatch.setattr(kinetics, "drift", bad_drift)
    with pytest.raises(Problem):
        engine_iupac.run(_valid_base())


@pytest.mark.parametrize("key", ("f1", "F1", "F1_cumulative"))
def test_native_drift_overflow_raises_problem(monkeypatch, key):
    def overflow_drift(f0, r1, r2, xs):
        point: dict[str, int | float] = {
            "X": xs[0],
            "f1": 0.5,
            "F1": 0.5,
            "F1_cumulative": 0.5,
        }
        point[key] = 10**400
        return [point]

    monkeypatch.setattr(kinetics, "drift", overflow_drift)
    with pytest.raises(Problem) as exc_info:
        engine_iupac.run(_valid_base())
    assert exc_info.value.detail["code"] == "numerical_failure"
