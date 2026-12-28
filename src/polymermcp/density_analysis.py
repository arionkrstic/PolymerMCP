"""Offline consistency screens for supplied simulations, not property validation."""

import json
from math import fsum

from pydantic import TypeAdapter, ValidationError

from .domain import Identifier, Problem
from .exchange import read_result, request_bundle
from .jobs import density_bundle
from .replicates import _difference, _energy_stationarity, _summarize

_PACKING = TypeAdapter(Identifier)
_OBSERVABLES = {"density_g_cm3": "g_cm3", "energy_kj_mol": "kj_mol"}
_REQUIRED = {
    "protocol",
    "chain_count",
    "packing_id",
    "temperature_k",
    "pressure_bar",
    "density_g_cm3",
}
_BUNDLE = {"format", "stationarity"}
_EXCHANGE = {"request_id", "result_id", "evidence", "provenance"}
_ALLOWED = _REQUIRED | _BUNDLE | _EXCHANGE | {"energy_kj_mol"}
_MIN_PACKINGS = 3
_TOLERANCE = 0.01
_NOISE_LIMIT = 0.05


def _sample_count(run: dict) -> int:
    if type(run) is not dict or len(run) > len(_ALLOWED) or not _REQUIRED <= run.keys():
        raise Problem("invalid_trace", "Expected a density record with packing and state")
    extra = run.keys() - _REQUIRED - {"energy_kj_mol"}
    if extra:
        if extra not in (_BUNDLE, _BUNDLE | _EXCHANGE) or run["format"] != "density_bundle_v1":
            raise Problem("invalid_trace", "Expected a jobs or exchange density bundle")
    elif "energy_kj_mol" not in run:
        raise Problem("invalid_trace", "Expected paired density_g_cm3 and energy_kj_mol")
    density = run["density_g_cm3"]
    if type(density) is not list or not 20 <= len(density) <= 100_000:
        raise Problem("invalid_trace", "Expected 20 to 100000 production samples")
    if "energy_kj_mol" in run:
        energy = run["energy_kj_mol"]
        if type(energy) is not list or len(energy) != len(density):
            raise Problem("invalid_trace", "Expected one energy per density sample")
    return len(density)


def _state(run: dict) -> dict:
    state = {key: run[key] for key in ("temperature_k", "pressure_bar")}
    if any(type(x) not in (int, float) or not 0 < x <= 1e6 for x in state.values()):
        raise Problem("invalid_state", "Expected temperature (K) and pressure (bar) in (0, 1e6]")
    return state


def _check_exchange(run: dict, bundle: dict) -> None:
    # Replay only bounded, validated fields, never the supplied diagnostics or extra metadata.
    request = request_bundle(bundle["protocol"])
    response = json.loads(request) | {
        "format": "density_result_v1",
        "density_g_cm3": bundle["density_g_cm3"],
    }
    checked = read_result(request, json.dumps(response).encode())
    if any(run[key] != checked[key] for key in _EXCHANGE):
        raise Problem("invalid_result", "Exchange metadata does not match the supplied trace")


def _run_summary(run: dict, diagnostics: list[dict]) -> dict:
    count = run["chain_count"]
    if type(count) is not int or not 1 <= count <= 1_000_000:
        raise Problem("invalid_chain_count", "Expected 1 to 1000000 chains")
    try:
        packing = _PACKING.validate_python(run["packing_id"], strict=True)
    except ValidationError:
        raise Problem("invalid_packing", "Expected a packing identifier") from None
    if type(run["protocol"]) is not dict or len(run["protocol"]) != 7:
        raise Problem("invalid_protocol", "Expected a bounded density_v1 protocol")
    bundle = density_bundle(run["protocol"], run["density_g_cm3"])
    if "request_id" in run:
        _check_exchange(run, bundle)
    protocol = bundle["protocol"]
    location = {"chain_count": count, "seed": protocol["seed"]}
    n = len(bundle["density_g_cm3"])
    summary: dict = {
        "chain_count": count,
        "packing_id": packing,
        "protocol": protocol,
        "n_samples": n,
        "density_g_cm3": {
            "mean": fsum(bundle["density_g_cm3"]) / n,
            "stationarity": bundle["stationarity"],
        },
        "energy_kj_mol": None,
    }
    if "energy_kj_mol" in run:
        energy = run["energy_kj_mol"].copy()
        if any(type(x) not in (int, float) or not -1e12 <= x <= 1e12 for x in energy):
            raise Problem("invalid_trace", "Expected energies in [-1e12, 1e12] kJ/mol of chains")
        summary["energy_kj_mol"] = {
            "mean": fsum(energy) / n,
            "stationarity": _energy_stationarity(energy, _TOLERANCE),
        }
    else:
        diagnostics.append({"code": "missing_energy", **location})

    for key, units in _OBSERVABLES.items():
        observed = summary[key]
        if observed is None:
            continue
        where = {**location, "observable": key}
        screen = observed["stationarity"]
        if not screen["passed"]:
            diagnostics.append({"code": "stationarity_failed", **where})
        # Constant high variance can pass a test of *changes* in block variance.
        scale = abs(observed["mean"])
        if not scale:
            diagnostics.append({"code": "zero_scale", **where})
        elif max(screen[f"block_stddev_{units}"]) > _NOISE_LIMIT * scale:
            diagnostics.append({"code": "excess_noise", **where})
    return summary


def _size_summary(count: int, group: list[dict], diagnostics: list[dict]) -> dict:
    size: dict = {"chain_count": count, "n_replicates": len(group)}
    if len(group) < _MIN_PACKINGS:
        diagnostics.append({"code": "insufficient_packings", "chain_count": count})
    for key in _OBSERVABLES:
        if any(run[key] is None for run in group):
            size[key] = None  # Never silently compare a subset of seeds.
            continue
        means = [run[key]["mean"] for run in group]
        stats = _summarize(means)
        stats["range"] = max(means) - min(means)
        size[key] = stats
        if stats["range"] > _TOLERANCE * abs(stats["mean"]):
            diagnostics.append(
                {"code": "replicate_spread", "chain_count": count, "observable": key}
            )
    return size


def _size_effect(reference: dict, size: dict, diagnostics: list[dict]) -> dict:
    counts = {"reference_chain_count": reference["chain_count"], "chain_count": size["chain_count"]}
    effect: dict = dict(counts)
    for key in _OBSERVABLES:
        if reference[key] is None or size[key] is None:
            effect[key] = None
            continue
        change = _difference(size[key], reference[key])
        effect[key] = change
        error = change["standard_error"]
        limit = _TOLERANCE * abs(reference[key]["mean"])
        if error is not None and abs(change["difference"]) + 2 * error > limit:
            diagnostics.append({"code": "size_sensitivity", **counts, "observable": key})
    return effect


def assess_density(runs: list[dict]) -> dict:
    """Screen 1–64 production runs (20–100000 samples each, at most 1M in total).

    Extend each replicates record or jobs.density_bundle / exchange.read_result
    dict with chain_count, unique packing_id, temperature_k and pressure_bar.
    Supply paired energy_kj_mol (per mole of chains, not box totals) alongside
    density_g_cm3. Density-only bundles are inconclusive. The common protocol_id
    must denote the same model, preparation, energy basis and sampling interval.
    Except for seed, protocols and state must match exactly. Invalid records,
    duplicate seeds/packings and mismatches raise Problem.

    Require >=3 declared independent packings per size and >=2 sizes. In addition
    to the four-block 1% drift/variation screens, flag fitted end-to-end energy
    change above three times the largest within-block SD, within-block SD above
    5% of the absolute run mean, seed range above 1% of the absolute size mean, or
    absolute shift plus two combined seed SEs above 1% of the absolute smallest-
    system mean. These are heuristic guard bands, not confidence intervals.
    IDs do not prove independence. Passing establishes neither equilibration nor
    quantitative validity; no engine is run and failed traces are never dropped.
    """
    if type(runs) is not list or not 1 <= len(runs) <= 64:
        raise Problem("invalid_replicates", "Expected a list of 1 to 64 runs")
    if sum(_sample_count(run) for run in runs) > 1_000_000:
        raise Problem("invalid_replicates", "Expected at most 1000000 samples in total")
    state = _state(runs[0])
    common = None
    seeds: set[int] = set()
    packings: set[str] = set()
    summaries: list[dict] = []
    groups: dict[int, list[dict]] = {}
    diagnostics: list[dict] = []
    for run in runs:
        if _state(run) != state:
            raise Problem("incompatible_state", "Temperature and pressure must match")
        summary = _run_summary(run, diagnostics)
        protocol = summary["protocol"]
        settings = {k: v for k, v in protocol.items() if k != "seed"}
        if common is not None and settings != common:
            raise Problem("incompatible_protocol", "Only seed may differ between protocols")
        common = settings
        if protocol["seed"] in seeds or summary["packing_id"] in packings:
            raise Problem("duplicate_replicate", "Each run needs a distinct seed and packing")
        seeds.add(protocol["seed"])
        packings.add(summary["packing_id"])
        summaries.append(summary)
        groups.setdefault(summary["chain_count"], []).append(summary)

    sizes = [_size_summary(count, groups[count], diagnostics) for count in sorted(groups)]
    if len(sizes) < 2:
        diagnostics.append({"code": "missing_larger_system"})
    effects = [_size_effect(sizes[0], size, diagnostics) for size in sizes[1:]]
    return {
        "format": "density_assessment_v1",
        "evidence": "simulated",
        "smoke_only": True,
        "quantitative_validation": False,
        "state": state,
        "status": "inconclusive" if diagnostics else "screen_passed",
        "minimum_packings_per_size": _MIN_PACKINGS,
        "relative_tolerance": _TOLERANCE,
        "relative_noise_limit": _NOISE_LIMIT,
        "runs": summaries,
        "sizes": sizes,
        "size_effects": effects,
        "diagnostics": diagnostics,
    }
