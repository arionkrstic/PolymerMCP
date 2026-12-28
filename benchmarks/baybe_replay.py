"""Optional CPU replay: python benchmarks/baybe_replay.py [--quick].

Requires the project plus BayBE with its BoTorch, torch and pandas dependencies.
Use src on PYTHONPATH and single-threaded BLAS. All arms spend the first two
of their evaluations on the same maximin initialization. No fallback or partial
summary on backend failure. This is one synthetic surface, not lab evidence.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from runpy import run_path
from statistics import mean, median

from polymermcp import design
from polymermcp.domain import Problem

_PRESETS = ("random", "maximin", "baybe")
_WARMUP = 2


def _trial(preset, seed, evaluations, candidates, table):
    campaign = design.Campaign(
        f"{preset}_{seed}",
        candidates,
        parameters={k: {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"} for k in "xy"},
        objective="synthetic_response",
        direction="maximize",
        unit="score",
        cost_unit="credits",
        seed=seed,
    )
    settings = {c["id"]: c["values"] for c in candidates}
    ids: list[str] = []
    regret = []
    best = -float("inf")
    optimum = max(table.values())
    for step in range(evaluations):
        proposal = campaign.ask("maximin" if step < _WARMUP else preset)
        key = proposal["candidate_id"]
        if key in ids or proposal["values"] != settings[key] or proposal["cost"] != 1:
            raise Problem("infeasible", "Expected a fresh unit-cost grid point")
        revision = campaign.reserve(proposal)
        value = table[key]
        campaign.tell(key, value, unit="score", reviewer="synthetic_replay", version=revision)
        ids.append(key)
        best = max(best, value)
        regret.append(optimum - best)
    return {"seed": seed, "ids": ids, "regret": regret}


def run(*, n_seeds: int = 30, evaluations: int = 20) -> dict:
    """Compare paired seeds, requiring at least one real BayBE recommendation per seed."""
    candidates, table = run_path(str(Path(__file__).with_name("design.py")))["_table"]()
    if n_seeds < 1 or not _WARMUP < evaluations <= len(table):
        raise ValueError("Require positive seeds and a budget of 3 to the full grid size")
    if not design.presets()["baybe"]["available"]:
        raise Problem("unavailable", "Requires BayBE with BoTorch, torch and pandas")
    trials: dict[str, list[dict]] = {name: [] for name in _PRESETS}
    for seed in range(n_seeds):
        for name in _PRESETS:
            trials[name].append(_trial(name, seed, evaluations, candidates, table))
    summary = {}
    for name, runs in trials.items():
        final = [trial["regret"][-1] for trial in runs]
        summary[name] = {
            "mean_final_regret": mean(final),
            "median_final_regret": median(final),
            "optimum_hits": final.count(0),
        }
    return {
        "surface": "synthetic two-peak grid (benchmarks/design.py)",
        "grid_size": len(table),
        "versions": {k: version(k) for k in ("baybe", "botorch", "torch", "pandas", "numpy")},
        "n_seeds": n_seeds,
        "evaluations_per_seed": evaluations,
        "shared_maximin_steps_in_budget": _WARMUP,
        "summary": summary,
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", "--smoke", action="store_true", help="one seed, three steps")
    args = parser.parse_args()
    try:
        report = run(n_seeds=1, evaluations=3) if args.quick else run()
    except Problem as exc:
        parser.exit(1, f"{exc.detail['code']}: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
