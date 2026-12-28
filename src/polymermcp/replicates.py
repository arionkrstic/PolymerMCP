"""Offline smoke checks on supplied, paired density and energy traces."""

from math import frexp, fsum, hypot, ldexp, sqrt
from statistics import pstdev, stdev

from .domain import Problem
from .jobs import density_bundle

_OBSERVABLES = ("density_g_cm3", "energy_kj_mol")
_RUN_KEYS = {"chain_count", "protocol", *_OBSERVABLES}


def _energy_stationarity(samples: list[float], tolerance: float) -> dict:
    """Apply the relative screens and check drift against within-block fluctuations."""
    n = len(samples)
    # Scale tiny traces up by an exact power of two to protect the denominator
    # from underflow without rounding signed samples before cancellation.
    shift = max(0, -frexp(max(map(abs, samples)))[1])
    values = [ldexp(x, shift) for x in samples] if shift else samples
    scale = fsum(map(abs, values)) / n or 1  # All ratios are zero for all-zero energy.
    blocks = [values[i * n // 4 : (i + 1) * n // 4] for i in range(4)]
    means = [fsum(block) / len(block) for block in blocks]
    deviations = [pstdev(block) for block in blocks]
    spread = (max(means) - min(means)) / scale
    variability = (max(deviations) - min(deviations)) / scale
    center = (n - 1) / 2
    mean = fsum(values) / n
    slope = fsum((i - center) * (x - mean) for i, x in enumerate(values)) / (n * (n * n - 1) / 12)
    fitted_change = abs(slope) * (n - 1)
    drift = fitted_change / scale
    # An arbitrary energy zero can dilute the relative drift. Require the fitted
    # change to stay within three SDs of the noisiest block, not a standard error.
    resolved_drift = fitted_change > 3 * max(deviations)
    return {
        "block_means_kj_mol": [ldexp(x, -shift) for x in means],
        "block_stddev_kj_mol": [ldexp(x, -shift) for x in deviations],
        "relative_block_range": spread,
        "relative_stddev_range": variability,
        "relative_linear_drift": drift,
        "tolerance": tolerance,
        "passed": max(spread, variability, drift) <= tolerance and not resolved_drift,
    }


def _check_shape(run: dict) -> int:
    if type(run) is not dict or len(run) != len(_RUN_KEYS) or run.keys() != _RUN_KEYS:
        raise Problem(
            "invalid_trace", "Expected chain_count, protocol, density_g_cm3, energy_kj_mol"
        )
    count = run["chain_count"]
    if type(count) is not int or not 1 <= count <= 1_000_000:
        raise Problem("invalid_chain_count", "Expected an integer chain count from 1 to 1000000")
    if type(run["protocol"]) is not dict or len(run["protocol"]) != 7:
        raise Problem("invalid_protocol", "Expected a bounded density_v1 protocol")
    density, energy = run["density_g_cm3"], run["energy_kj_mol"]
    if (
        type(density) is not list
        or type(energy) is not list
        or not (20 <= len(density) == len(energy) <= 100_000)
    ):
        raise Problem("invalid_trace", "Expected 20 to 100000 paired density and energy samples")
    return len(density)


def _summarize(values: list[float]) -> dict:
    n = len(values)
    sd = stdev(values) if n > 1 else None
    return {
        "mean": fsum(values) / n,
        "sample_stddev": sd,
        "standard_error": sd / sqrt(n) if sd is not None else None,
    }


def _difference(current: dict, reference: dict) -> dict:
    a, b = current["standard_error"], reference["standard_error"]
    return {
        "difference": current["mean"] - reference["mean"],
        "standard_error": hypot(a, b) if a is not None and b is not None else None,
    }


def compare_replicates(runs: list[dict]) -> dict:
    """Compare independent simulated traces at two or more distinct chain counts.

    Supply 2–64 runs (at most 1,000,000 pairs total), chain counts 1–1,000,000,
    and 20–100,000 paired, equally spaced production samples per run. Use the same
    sampling protocol and energy basis throughout: density in [1e-6, 100] g/cm³,
    energy in kJ per mole of chains (not box totals), magnitude at most 1e12.
    All density_v1 protocol fields except the globally unique seed must match.
    Invalid inputs raise Problem. Distinct seeds cannot verify independence.

    Each run gets the jobs.density_bundle four-block smoke screen for density and
    its analogue for energy, normalized by mean absolute energy (all-zero passes).
    Fitted energy change exceeding three times the largest block SD also fails.
    Failed runs are flagged, not removed. Size statistics give each seed mean one
    vote. Differences are signed relative to the smallest count, with independent
    standard errors combined in quadrature. A singleton gets a diagnostic and null
    uncertainty. These heuristics do not establish convergence or physical validity.

    Synthetic example:

    >>> base = {"preset": "density_v1", "protocol_id": "example", "material_id": "test",
    ...         "cores": 1, "ram_mib": 512, "wall_minutes": 10}
    >>> runs = [{"protocol": dict(base, seed=i), "chain_count": count,
    ...          "density_g_cm3": [1.0] * 20, "energy_kj_mol": [-2.0] * 20}
    ...         for i, count in enumerate([10, 10, 20, 20], 1)]
    >>> compare_replicates(runs)["size_effects"][0]["density_g_cm3"]["difference"]
    0.0
    """
    if type(runs) is not list or not 2 <= len(runs) <= 64:
        raise Problem("invalid_replicates", "Expected a list of 2 to 64 runs")
    if sum(_check_shape(run) for run in runs) > 1_000_000:
        raise Problem("invalid_replicates", "Expected at most 1000000 paired samples in total")
    if len({run["chain_count"] for run in runs}) < 2:
        raise Problem("insufficient_sizes", "Expected at least two distinct chain counts")

    seeds: set[int] = set()
    common = None
    summaries: list[dict] = []
    groups: dict[int, list[dict]] = {}
    diagnostics: list[dict] = []
    for run in runs:
        count = run["chain_count"]
        bundle = density_bundle(run["protocol"], run["density_g_cm3"])
        protocol = bundle["protocol"]
        seed = protocol["seed"]
        if seed in seeds:
            raise Problem("duplicate_seed", "Expected a distinct seed for every run")
        seeds.add(seed)
        settings = {k: v for k, v in protocol.items() if k != "seed"}
        if common is not None and settings != common:
            raise Problem("incompatible_protocol", "Only seed may differ between protocols")
        common = settings

        energy = run["energy_kj_mol"].copy()
        if any(type(x) not in (int, float) or not -1e12 <= x <= 1e12 for x in energy):
            raise Problem("invalid_trace", "Expected energies in [-1e12, 1e12] kJ/mol")
        n = len(energy)
        density_screen = bundle["stationarity"]
        summary: dict = {
            "chain_count": count,
            "protocol": protocol,
            "n_samples": n,
            "density_g_cm3": {
                "mean": fsum(bundle["density_g_cm3"]) / n,
                "stationarity": density_screen,
            },
            "energy_kj_mol": {
                "mean": fsum(energy) / n,
                "stationarity": _energy_stationarity(energy, density_screen["tolerance"]),
            },
        }
        for key in _OBSERVABLES:
            if not summary[key]["stationarity"]["passed"]:
                diagnostics.append(
                    {
                        "code": "stationarity_failed",
                        "chain_count": count,
                        "seed": seed,
                        "observable": key,
                    }
                )
        summaries.append(summary)
        groups.setdefault(count, []).append(summary)

    sizes: list[dict] = []
    for count, group in sorted(groups.items()):
        if len(group) < 2:
            diagnostics.append({"code": "insufficient_replicates", "chain_count": count})
        sizes.append(
            {
                "chain_count": count,
                "n_replicates": len(group),
                **{key: _summarize([s[key]["mean"] for s in group]) for key in _OBSERVABLES},
            }
        )
    reference = sizes[0]
    return {
        "format": "replicate_comparison_v1",
        "smoke_only": True,
        "runs": summaries,
        "diagnostics": diagnostics,
        "sizes": sizes,
        "size_effects": [
            {
                "reference_chain_count": reference["chain_count"],
                "chain_count": size["chain_count"],
                **{key: _difference(size[key], reference[key]) for key in _OBSERVABLES},
            }
            for size in sizes[1:]
        ],
    }
