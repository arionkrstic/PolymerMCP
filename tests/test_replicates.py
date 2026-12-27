"""Synthetic, offline comparisons. No simulation data or engines required."""

import json
import math

import pytest

from polymermcp.domain import Problem
from polymermcp.jobs import density_bundle
from polymermcp.replicates import compare_replicates


def run(chains=10, seed=1, density=1.0, energy=-10.0, n=20):
    return {
        "protocol": {
            "preset": "density_v1",
            "material_id": "synthetic",
            "protocol_id": "example",
            "seed": seed,
            "cores": 1,
            "ram_mib": 512,
            "wall_minutes": 10,
        },
        "chain_count": chains,
        "density_g_cm3": [density] * n,
        "energy_kj_mol": [energy] * n,
    }


def test_independent_seed_statistics_and_size_effects():
    # Deliberately unequal lengths: one vote per seed, not per sample or block.
    runs = [
        run(20, 3, 4, -4),
        run(10, 1, 1, -2, 21),
        run(30, 5, 7, 2),
        run(20, 4, 4, -4),
        run(10, 2, 3, 2, 40),
        run(30, 6, 7, 2),
    ]
    report = compare_replicates(runs)
    assert report["format"] == "replicate_comparison_v1"
    assert report["smoke_only"] and report["diagnostics"] == []
    assert "converged" not in json.dumps(report, allow_nan=False)
    assert json.loads(json.dumps(report)) == report
    assert [s["chain_count"] for s in report["sizes"]] == [10, 20, 30]
    small = report["sizes"][0]
    assert small["n_replicates"] == 2
    # Hand calculation: deviations +/-1 and +/-2, sample divisor 2 - 1.
    assert small["density_g_cm3"] == pytest.approx(
        {"mean": 2, "sample_stddev": math.sqrt(2), "standard_error": 1}, rel=1e-12
    )
    assert small["energy_kj_mol"] == pytest.approx(
        {"mean": 0, "sample_stddev": math.sqrt(8), "standard_error": 2}, rel=1e-12
    )
    first, second = report["size_effects"]
    assert first["reference_chain_count"] == second["reference_chain_count"] == 10
    assert first["chain_count"] == 20 and second["chain_count"] == 30
    assert first["density_g_cm3"] == pytest.approx({"difference": 2, "standard_error": 1})
    assert first["energy_kj_mol"] == pytest.approx({"difference": -4, "standard_error": 2})
    assert second["density_g_cm3"]["difference"] == 5
    assert second["energy_kj_mol"]["difference"] == 2
    runs[0]["protocol"].clear()
    assert report["runs"][0]["protocol"]["seed"] == 3


def test_insufficient_seeds_do_not_report_zero_uncertainty():
    report = compare_replicates([run(), run(20, 2), run(20, 3)])
    assert report["diagnostics"] == [{"code": "insufficient_replicates", "chain_count": 10}]
    small, large = report["sizes"]
    for key in ("density_g_cm3", "energy_kj_mol"):
        assert small[key]["sample_stddev"] is small[key]["standard_error"] is None
        assert large[key]["sample_stddev"] == 0
        assert report["size_effects"][0][key]["standard_error"] is None


def test_odd_blocks_zero_mean_and_failed_screens_are_retained():
    item = run(n=21)
    item["energy_kj_mol"] = list(range(-10, 11))
    item["density_g_cm3"] = [1.0] * 10 + [1.2] * 11
    report = compare_replicates([item, run(20, 2)])
    first = report["runs"][0]
    assert first["n_samples"] == 21
    expected = density_bundle(item["protocol"], item["density_g_cm3"])
    assert first["density_g_cm3"]["stationarity"] == expected["stationarity"]
    assert first["energy_kj_mol"]["mean"] == 0
    screen = first["energy_kj_mol"]["stationarity"]
    assert screen["block_means_kj_mol"] == [-8, -3, 2, 7.5]
    # Population variance of k consecutive integers = (k^2 - 1) / 12.
    assert screen["block_stddev_kj_mol"] == pytest.approx(
        [math.sqrt(2)] * 3 + [math.sqrt(35 / 12)], rel=1e-12
    )
    # Slope is one per index. Scale is mean absolute energy, not signed mean.
    assert screen["relative_linear_drift"] == pytest.approx(20 / (110 / 21), rel=1e-12)
    assert not screen["passed"]
    assert report["sizes"][0]["energy_kj_mol"]["mean"] == 0
    failures = [d for d in report["diagnostics"] if d["code"] == "stationarity_failed"]
    assert {d["observable"] for d in failures} == {"density_g_cm3", "energy_kj_mol"}
    assert all(d["seed"] == 1 and d["chain_count"] == 10 for d in failures)


@pytest.mark.parametrize(
    "samples,passed",
    [
        ([0.0] * 40, True),
        ([-3.0] * 40, True),
        ([-1, 1, 1, -1] * 20, True),
        ([-2] * 20 + [-1] * 20, False),
        ([-1, 1, 1, -1] * 10 + [-2, 2, 2, -2] * 10, False),
        ([-1e-250] * 20 + [1e-250] * 20, False),
        ([0.0] * 19 + [5e-324], False),
        ([-2, -1, 0, 1, 2] * 4, False),  # identical block stats, nonzero drift
    ],
)
def test_signed_energy_screens(samples, passed):
    item = run(n=len(samples)) | {"energy_kj_mol": samples}
    report = compare_replicates([item, run(20, 2)])
    json.dumps(report, allow_nan=False)
    screen = report["runs"][0]["energy_kj_mol"]["stationarity"]
    assert screen["passed"] is passed
    assert screen["tolerance"] == 0.01


@pytest.mark.parametrize(
    "block,stat,expected",
    [
        ([1e12, -1e12 + 2**-10, 0, 0, 0], "block_means_kj_mol", 2**-10 / 5),
        ([-1e-220, 1e-220, 0, 0, 0], "block_stddev_kj_mol", 1e-220 * math.sqrt(2 / 5)),
    ],
)
def test_block_statistics_preserve_cancellation_and_tiny_variation(block, stat, expected):
    item = run() | {"energy_kj_mol": block + [1e12] * 15}
    report = compare_replicates([item, run(20, 2)])
    screen = report["runs"][0]["energy_kj_mol"]["stationarity"]
    assert screen[stat][0] == pytest.approx(expected, rel=1e-12, abs=0)


def test_independent_errors_combined_in_quadrature():
    report = compare_replicates([run(), run(10, 2, 7), run(20, 3, 1), run(20, 4, 9)])
    effect = report["size_effects"][0]["density_g_cm3"]
    # Per-size standard errors are 3 and 4, respectively.
    assert effect == pytest.approx({"difference": 1, "standard_error": 5}, rel=1e-12)


@pytest.mark.parametrize(
    "change",
    [
        {"preset": "other"},
        {"command": "run"},
        {"seed": True},
        {"material_id": "different"},
        {"protocol_id": "different"},
        {"cores": 2},
        {"ram_mib": 513},
        {"wall_minutes": 11},
    ],
)
def test_only_seed_may_differ_in_approved_protocol(change):
    other = run(20, 2)
    other["protocol"].update(change)
    with pytest.raises(Problem):
        compare_replicates([run(), other])


@pytest.mark.parametrize(
    "runs",
    [
        None,
        [],
        [run()],
        [run(), run(seed=2)],
        [run(), run(20)],
        [run(), run(), run(20, 2)],
        [run(10 + i, i + 1) for i in range(65)],
        [run(), None],
        [run(), run(20, 2) | {"extra": 1}],
        [run(), run(20, 2) | {"protocol": None}],
        [run(), run(True, 2)],
        [run(), run(1.0, 2)],
        [run(), run(0, 2)],
        [run(), run(1_000_001, 2)],
        [run(), run(20, 2, density=0)],
        [run(), run(20, 2, energy=1e12 + 1)],
        [run(), run(20, 2, energy=-1e12 - 1)],
        [run(), run(20, 2, n=19)],
        [run(), run(20, 2, n=100_001)],
        [run(), run(20, 2) | {"energy_kj_mol": [0] * 21}],
        [run(), run(20, 2) | {"energy_kj_mol": (0,) * 20}],
    ],
)
def test_invalid_design_or_shape(runs):
    with pytest.raises(Problem):
        compare_replicates(runs)


@pytest.mark.parametrize("key", ["density_g_cm3", "energy_kj_mol"])
@pytest.mark.parametrize("bad", [True, "1", None, math.nan, math.inf, -math.inf, 10**400])
def test_dimensioned_finite_numbers_only(key, bad):
    item = run()
    item[key][-1] = bad
    with pytest.raises(Problem):
        compare_replicates([item, run(20, 2)])


@pytest.mark.parametrize("key", ["density_g_cm3", "energy_kj_mol"])
def test_units_required(key):
    item = run()
    item[key.split("_")[0]] = item.pop(key)
    with pytest.raises(Problem):
        compare_replicates([item, run(20, 2)])


def test_total_pairs_bounded():
    template = run(n=100_000)
    runs = [
        run(i, i) | {k: template[k] for k in ("density_g_cm3", "energy_kj_mol")}
        for i in range(1, 12)
    ]
    with pytest.raises(Problem, match="1000000 paired samples"):
        compare_replicates(runs)
