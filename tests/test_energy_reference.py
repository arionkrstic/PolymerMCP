"""Synthetic energy-reference shifts on the same six density records."""

import pytest
from test_density_analysis import series

from polymermcp.density_analysis import assess_density


def assess_trace(trace):
    return assess_density([run | {"energy_kj_mol": trace.copy()} for run in series()])


@pytest.mark.parametrize("slope", [-1, 1])
@pytest.mark.parametrize("offset", [0, -9900, 9900])
def test_resolved_energy_drift_survives_reference_shift(slope, offset):
    report = assess_trace([-100 + slope * i + offset for i in range(40)])
    assert report["status"] == "inconclusive"
    assert report["diagnostics"] == [
        {
            "code": "stationarity_failed",
            "chain_count": run["chain_count"],
            "seed": run["protocol"]["seed"],
            "observable": "energy_kj_mol",
        }
        for run in report["runs"]
    ]
    # Unit slope gives 39 end-to-end; the old relative metric still uses |mean| here.
    for run in report["runs"]:
        screen = run["energy_kj_mol"]["stationarity"]
        assert not screen["passed"]
        assert screen["relative_linear_drift"] == pytest.approx(
            39 / abs(-100 + 19.5 * slope + offset), rel=1e-12
        )


@pytest.mark.parametrize("offset", [0, -9900, 9900])
def test_constant_energy_survives_reference_shift(offset):
    report = assess_trace([-100 + offset] * 40)
    assert report["status"] == "screen_passed"
    assert report["diagnostics"] == []
    assert not report["quantitative_validation"]


def test_small_fitted_drift_still_subject_to_relative_screen():
    # Repeated ramps: fitted change ~0.59 is smaller than each block's SD (sqrt(2)).
    fluctuations = [-2, -1, 0, 1, 2] * 8
    report = assess_trace([x - 40 for x in fluctuations])
    assert {d["code"] for d in report["diagnostics"]} == {"stationarity_failed"}
    assert assess_trace([x - 10000 for x in fluctuations])["status"] == "screen_passed"
