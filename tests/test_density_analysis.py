"""Deterministic synthetic production records; no engine or measured data."""

import json
import math

import pytest

from polymermcp.density_analysis import assess_density
from polymermcp.domain import Problem
from polymermcp.exchange import read_result, request_bundle
from polymermcp.jobs import density_bundle


def run(seed, chains, density=1.0, energy=-100.0, n=40):
    return {
        "protocol": {
            "preset": "density_v1",
            "material_id": "synthetic",
            "protocol_id": "npt",
            "seed": seed,
            "cores": 1,
            "ram_mib": 512,
            "wall_minutes": 10,
        },
        "chain_count": chains,
        "packing_id": f"pack-{seed}",
        "temperature_k": 300.0,
        "pressure_bar": 1.0,
        "density_g_cm3": [density] * n,
        "energy_kj_mol": [energy] * n,
    }


def series():
    return [run(i, 10 if i <= 3 else 20) for i in range(1, 7)]


def codes(report):
    assert report["status"] == "inconclusive"
    return {item["code"] for item in report["diagnostics"]}


def test_seed_weighted_statistics_and_all_larger_systems():
    runs = series() + [run(i, 40, 0.998) for i in range(7, 10)]
    runs[0] = run(1, 10, 0.999, -100.1, 81)
    runs[2] = run(3, 10, 1.001, -99.9, 21)
    report = assess_density(runs[::-1])
    assert report["status"] == "screen_passed"
    assert report["diagnostics"] == []
    assert report["evidence"] == "simulated" and not report["quantitative_validation"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    small, medium, large = report["sizes"]
    assert [s["chain_count"] for s in (small, medium, large)] == [10, 20, 40]
    # Three seed means centred on 1 with offsets -0.001, 0, +0.001; sample divisor 2.
    assert small["n_replicates"] == 3
    assert small["density_g_cm3"]["mean"] == pytest.approx(1, abs=1e-14)
    assert small["density_g_cm3"]["sample_stddev"] == pytest.approx(0.001, rel=1e-12)
    assert small["energy_kj_mol"]["sample_stddev"] == pytest.approx(0.1, rel=1e-12)
    _, effect = report["size_effects"]
    assert effect["reference_chain_count"] == 10 and effect["chain_count"] == 40
    assert effect["density_g_cm3"]["difference"] == pytest.approx(-0.002, rel=1e-12)
    assert effect["density_g_cm3"]["standard_error"] == pytest.approx(0.001 / math.sqrt(3))


def test_jobs_and_exchange_bundles_recompute_screens_and_check_identity():
    runs = series()
    first, second = runs[:2]
    first.update(density_bundle(first["protocol"], first["density_g_cm3"]))
    request = request_bundle(second["protocol"])
    response = json.loads(request) | {
        "format": "density_result_v1",
        "density_g_cm3": second["density_g_cm3"],
    }
    second.update(read_result(request, json.dumps(response).encode()))
    assert assess_density(runs)["status"] == "screen_passed"
    first["density_g_cm3"][-20:] = [1.1] * 20
    assert "stationarity_failed" in codes(assess_density(runs))
    assert first["stationarity"]["passed"]  # stale input not trusted or overwritten
    second["density_g_cm3"][0] = 1.01
    with pytest.raises(Problem):
        assess_density(runs)


def test_missing_evidence_does_not_become_zero_error_or_an_imputed_trace():
    runs = series()
    assert "missing_larger_system" in codes(assess_density(runs[:3]))
    report = assess_density(runs[:4])
    assert "insufficient_packings" in codes(report)
    assert report["sizes"][1]["density_g_cm3"]["standard_error"] is None
    assert report["size_effects"][0]["density_g_cm3"]["standard_error"] is None
    assert "insufficient_packings" in codes(assess_density(runs[:5]))
    item = runs[0]
    item.update(density_bundle(item["protocol"], item["density_g_cm3"]))
    del item["energy_kj_mol"]
    report = assess_density(runs)
    assert "missing_energy" in codes(report)
    assert report["sizes"][0]["energy_kj_mol"] is None
    assert report["size_effects"][0]["energy_kj_mol"] is None


@pytest.mark.parametrize("key", ["density_g_cm3", "energy_kj_mol"])
def test_linear_drift_block_means_and_high_noise_with_no_drift(key):
    runs = series()
    # In hundredths: four blocks of ten, slope 1, mean 119.5, end-to-end change 39.
    runs[0][key] = [(100 + i) / 100 for i in range(40)]
    report = assess_density(runs)
    assert "stationarity_failed" in codes(report)
    screen = report["runs"][0][key]["stationarity"]
    units = key.split("_", 1)[1]
    assert screen[f"block_means_{units}"] == pytest.approx([1.045, 1.145, 1.245, 1.345])
    assert screen["relative_linear_drift"] == pytest.approx(39 / 119.5, rel=1e-12)
    # Identical block means and variances, zero slope, but 20% within-block SD.
    scale = runs[1][key][0]
    runs[0][key] = [scale * x for x in [0.8, 1.2, 1.2, 0.8] * 20]
    other = "density_g_cm3" if key == "energy_kj_mol" else "energy_kj_mol"
    runs[0][other] *= 2
    report = assess_density(runs)
    assert report["runs"][0][key]["stationarity"]["passed"]
    assert codes(report) == {"excess_noise"}


@pytest.mark.parametrize("key", ["density_g_cm3", "energy_kj_mol"])
def test_replicate_disagreement_and_systematic_size_shift_are_distinct(key):
    runs = series()
    for i, factor in enumerate([0.95, 1, 1.05]):
        runs[i][key] = [runs[i][key][0] * factor] * 40
    assert "replicate_spread" in codes(assess_density(runs))
    runs = series()
    for item in runs[3:]:
        item[key] = [item[key][0] * 1.04] * 40
    assert codes(assess_density(runs)) == {"size_sensitivity"}


def test_size_comparison_accounts_for_seed_uncertainty():
    runs = series()
    for item, mean in zip(runs, [0.996, 1, 1.004, 1.004, 1.008, 1.012], strict=True):
        item["density_g_cm3"] = [mean] * 40
    # Mean shift and within-size ranges are each <1%, but shift + 2 SE exceeds 1%.
    assert codes(assess_density(runs)) == {"size_sensitivity"}


def test_no_relative_energy_scale_is_inconclusive():
    report = assess_density([item | {"energy_kj_mol": [0] * 40} for item in series()])
    assert "zero_scale" in codes(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "change",
    [
        {"protocol_id": "different"},
        {"material_id": "other"},
        {"cores": 2},
        {"seed": 1},
        {"seed": True},
        {"preset": "custom"},
        {"command": "ignored"},
    ],
)
def test_protocol_or_reused_seed_rejected(change):
    runs = series()
    runs[-1]["protocol"].update(change)
    with pytest.raises(Problem):
        assess_density(runs)


@pytest.mark.parametrize(
    "change",
    [
        {"packing_id": "pack-1"},
        {"packing_id": ""},
        {"temperature_k": 301},
        {"pressure_bar": 2},
        {"chain_count": True},
        {"chain_count": 0},
        {"energy_kj_mol": [1] * 39},
        {"energy_kj_mol": [1e13] * 40},
        {"density_g_cm3": [0] * 40},
        {"command": "ignored"},
        {"format": "density_result_v1"},
    ],
)
def test_bad_metadata_and_unpaired_or_out_of_range_samples(change):
    with pytest.raises(Problem):
        assess_density(series() + [run(7, 20) | change])


@pytest.mark.parametrize("key", ["pressure_bar", "temperature_k", "density_g_cm3", "energy_kj_mol"])
@pytest.mark.parametrize("bad", [True, "1", None, math.nan, math.inf, -math.inf, 10**400])
def test_strict_finite_numbers(key, bad):
    runs = series()
    if isinstance(runs[0][key], list):
        runs[0][key][0] = bad
    else:
        for item in runs:
            item[key] = bad
    with pytest.raises(Problem):
        assess_density(runs)


@pytest.mark.parametrize("key", ["pressure_bar", "temperature_k", "density_g_cm3", "energy_kj_mol"])
def test_units_required(key):
    item = run(1, 10)
    item[key.split("_")[0]] = item.pop(key)
    with pytest.raises(Problem):
        assess_density([item])


def test_preflight_limits():
    big = run(1, 10, n=100_000)
    for invalid in ([], series() * 11, [run(1, 10, n=19)], [run(1, 10, n=100_001)]):
        with pytest.raises(Problem):
            assess_density(invalid)
    with pytest.raises(Problem, match="1000000"):
        assess_density([big] * 11)
