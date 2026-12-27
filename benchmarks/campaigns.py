"""Paired offline replay on the complete synthetic grid from benchmarks/design.py.

Run with src on PYTHONPATH and BLAS threads set to one. Uncertainty describes seed
variation on this one surface, not uncertainty about experimental performance.
"""

import json
from math import sqrt
from pathlib import Path
from runpy import run_path
from statistics import mean, stdev

from scipy.special import stdtrit

from polymermcp.design import Campaign
from polymermcp.domain import Problem

BASELINES = ("random", "maximin")
PRESETS = (*BASELINES, "optimizer")


def _trial(preset, seed, evaluations, candidates, settings, table, optimum, penalty):
    ids, regret = [], []
    failure = None
    best = -float("inf")
    try:
        campaign = Campaign(
            f"{preset}_{seed}",
            candidates,
            parameters={
                k: {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"} for k in "xy"
            },
            objective="synthetic_response",
            direction="maximize",
            unit="score",
            cost_unit="credits",
            seed=seed,
        )
        for _ in range(evaluations):
            proposal = campaign.ask(preset)
            key = proposal.get("candidate_id")
            values, cost = proposal.get("values"), proposal.get("cost")
            # Python equality alone accepts True and False for 1 and 0.
            if (
                not isinstance(key, str)
                or key not in settings
                or key in ids
                or values != settings[key]
                or cost != 1
                or any(isinstance(v, bool) for v in (cost, *values.values()))
            ):
                raise Problem("infeasible", "Not a fresh unit-cost grid point")
            version = campaign.reserve(proposal)
            value = table[key]
            campaign.tell(key, value, unit="score", reviewer="synthetic_replay", version=version)
            ids.append(key)
            best = max(best, value)
            regret.append(optimum - best)
    except Problem as exc:
        failure = exc.detail["code"]
    except Exception as exc:  # noqa: BLE001 - isolate backend failures without dropping seeds.
        failure = type(exc).__name__
    return {
        "ids": ids,
        "regret": regret,
        "failure": failure,
        "hard_constraint_violations": int(failure in ("infeasible", "duplicate")),
        "final_regret": penalty if failure is not None else regret[-1],
    }


def _estimate(values):
    n = len(values)
    center = mean(values)
    se = interval = None
    if n > 1:
        se = stdev(values) / sqrt(n)
        half_width = float(stdtrit(n - 1, 0.975)) * se
        interval = [center - half_width, center + half_width]
    return {"n": n, "mean": center, "se": se, "ci95": interval}


def run(*, n_seeds: int = 30, evaluations: int = 20) -> dict:
    """Score final simple regret; keep failed trials in both marginal and paired means."""
    candidates, table = run_path(str(Path(__file__).with_name("design.py")))["_table"]()
    settings = {c["id"]: c["values"] for c in candidates}
    if n_seeds < 1 or not 1 <= evaluations <= len(settings):
        raise ValueError("Require positive seeds and a budget within the finite grid")
    optimum = max(table.values())
    penalty = optimum - min(table.values())
    trials = []
    for seed in range(n_seeds):
        row = {"seed": seed}
        for preset in PRESETS:
            row[preset] = _trial(
                preset, seed, evaluations, candidates, settings, table, optimum, penalty
            )
        trials.append(row)

    summary = {}
    for preset in PRESETS:
        runs = [row[preset] for row in trials]
        summary[preset] = {
            "evaluations": sum(len(r["ids"]) for r in runs),
            "failures": sum(r["failure"] is not None for r in runs),
            "hard_constraint_violations": sum(r["hard_constraint_violations"] for r in runs),
            "final_regret": _estimate([r["final_regret"] for r in runs]),
        }
    paired = {
        baseline: _estimate(
            [row["optimizer"]["final_regret"] - row[baseline]["final_regret"] for row in trials]
        )
        for baseline in BASELINES
    }
    return {
        "surface": "synthetic two-peak grid (benchmarks/design.py)",
        "grid_size": len(settings),
        "optimum": optimum,
        "n_seeds": n_seeds,
        "evaluations_per_seed": evaluations,
        "hard_constraints": "Distinct grid IDs with matching coordinates and unit cost",
        "failure_policy": "Stop trial at first failure; score full grid range as final regret",
        "failure_regret": penalty,
        "uncertainty": "Sample SE and two-sided 95% Student t interval across seeds",
        "summary": summary,
        "paired_optimizer_minus_baseline": paired,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
