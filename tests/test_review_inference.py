"""Independent synthetic controls for the public cumulative estimator."""

from math import sqrt

import pytest

from polymermcp.domain import Problem
from polymermcp.inference import fit


def row(i, f, x=0.25, y=None, sigma=0.01):
    return {
        "run_id": f"r{i}",
        "group": f"g{i}",
        "f0": f,
        "X": x,
        "F": f if y is None else y,
        "dF": sigma,
    }


def ideal(f, x=0.25):
    # (2, 1/2): remaining inventories are f*z**2, (1-f)*z.
    z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
    return f * (1 - z**2) / x


@pytest.fixture
def series():
    return [row(i, f, y=ideal(f)) for i, f in enumerate((0.1, 0.3, 0.5, 0.6, 0.7))]


@pytest.mark.parametrize("change", [{"group": "other"}, {"f0": 0.4}])
def test_one_run_cannot_change_independent_unit_or_initial_feed(series, change):
    aliquot = dict(series[0], X=0.4, F=ideal(0.1, 0.4), **change)
    with pytest.raises(Problem) as error:
        fit([*series, aliquot], bootstrap=0)
    assert error.value.detail["code"] == "invalid_input"


def test_pure_controls_cannot_create_independent_replication(series):
    rows = [dict(r, group="one") for r in series] + [row(10, 0), row(11, 1)]
    result = fit(rows, bootstrap=6)
    assert result["diagnostics"]["n_groups"] == 3  # still report the submitted groups
    assert result["diagnostics"]["rank"] == 2
    assert result["status"] == "inconclusive" and "weak_identification" in result["warnings"]
    assert not result["draws"] and result["joint_uncertainty"]["covariance"] is None


def test_only_pure_controls_have_no_ratio_information():
    result = fit([row(i, i % 2) for i in range(4)], "inverse_variance", bootstrap=3)
    assert result["diagnostics"]["rank"] == 0
    assert result["status"] == "inconclusive" and not result["draws"]


def test_pure_control_cannot_widen_feed_design():
    rows = [row(i, f, y=ideal(f)) for i, f in enumerate((0.30, 0.31, 0.32, 0.33, 0.34))]
    result = fit([*rows, row(10, 0)], bootstrap=0)
    assert result["status"] == "inconclusive" and "weak_identification" in result["warnings"]


def test_pure_controls_cannot_hide_model_mismatch(series):
    series[0]["F"] += 0.08
    result = fit(series + [row(10 + i, i % 2) for i in range(10)], bootstrap=0)
    assert result["status"] == "inconclusive" and "model_mismatch" in result["warnings"]


def test_precise_pure_control_cannot_change_weighted_solution(series):
    result = fit([*series, row(10, 0, sigma=1e-8)], "inverse_variance", bootstrap=0)
    assert len(result["points"]) == 6 and result["points"][-1]["predicted"] == 0
    assert (result["r1"], result["r2"]) == pytest.approx((2, 0.5), abs=1e-8)
    assert result["status"] == "ok"


@pytest.mark.parametrize("sigma", [1e-7, 1e-8, 1e-9])
def test_disparate_weights_do_not_stop_at_false_mismatch(series, sigma):
    series[2]["dF"] = sigma
    result = fit(series, "inverse_variance", bootstrap=0)
    assert result["diagnostics"]["objective"] < 1e-6
    assert "weak_identification" in result["warnings"]
    assert "model_mismatch" not in result["warnings"]


@pytest.mark.parametrize("swap", [False, True])
def test_feasible_zero_despite_exhaustion_at_fixed_axis_starts(swap):
    # For (0, 1/2), dM2/dM1 = 1 + M2/(2*M1). With M1=f*z**2,
    # M2=2*f*z**2 + (1-3*f)*z. Solve M1+M2=1-X independently.
    x = 0.55
    rows = []
    for i, f in enumerate((0.1, 0.3, 0.5, 0.6, 0.7)):
        z = (3 * f - 1 + sqrt((1 - 3 * f) ** 2 + 12 * f * (1 - x))) / (6 * f)
        y = f * (1 - z**2) / x
        rows.append(row(i, 1 - f if swap else f, x, 1 - y if swap else y, 1e-8))
    result = fit(rows, bootstrap=0)
    assert "boundary" in result["warnings"] and result["status"] == "ok"
    assert result["r2" if swap else "r1"] == 0
    assert result["r1" if swap else "r2"] == pytest.approx(0.5, abs=1e-10)


def test_forbidden_zero_is_not_a_well_determined_interior_solution():
    # Perfect alternation on mixed feeds would require (0, 0), which cannot
    # self-propagate in the pure control. The infimum is not attained.
    rows = [row(i, f, y=0.5) for i, f in enumerate((0.2, 0.3, 0.5, 0.7, 0.8))]
    result = fit([*rows, row(10, 1)], bootstrap=0)
    assert result["r1"] > 0
    assert result["status"] == "inconclusive"


@pytest.mark.parametrize("weighting", ["uniform", "inverse_variance"])
def test_exact_bootstrap_does_not_override_measurement_resolution(weighting):
    rows = [row(i, f, sigma=0.25) for i, f in enumerate((0.25, 0.5, 0.75))]
    # (1, 1) fits exactly but even (2, 1/2) lies within one combined sigma.
    assert sum(((ideal(r["f0"]) - r["F"]) / r["dF"]) ** 2 for r in rows) < 1
    result = fit(rows, weighting, bootstrap=6)
    assert result["diagnostics"]["rank"] == 2
    assert result["status"] == "inconclusive" and "weak_identification" in result["warnings"]


def test_roundoff_near_axis_is_rechecked_on_feasible_face(monkeypatch):
    from polymermcp import inference

    solve = inference.least_squares

    def perturbed(*args, **kwargs):
        fit_result = solve(*args, **kwargs)
        # An exact zero may return a few hundredths of a unit-scale ulp
        # above its bound, depending on the linear algebra backend.
        fit_result.x[fit_result.x == 0] = 3.01e-17
        return fit_result

    monkeypatch.setattr(inference, "least_squares", perturbed)
    test_feasible_zero_despite_exhaustion_at_fixed_axis_starts(False)
    test_feasible_zero_despite_exhaustion_at_fixed_axis_starts(True)
