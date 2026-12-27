"""Offline replay on a complete, synthetic two-parameter response table."""

import json
from math import exp
from statistics import mean, median, stdev

from polymermcp.design import Campaign


def _table():
    candidates = []
    responses = {}
    for i in range(11):
        for j in range(11):
            x, y = i / 10, j / 10
            key = f"{i}_{j}"
            candidates.append({"id": key, "values": {"x": x, "y": y}, "cost": 1})
            responses[key] = exp(-20 * ((x - 0.7) ** 2 + (y - 0.3) ** 2)) + 0.65 * exp(
                -12 * ((x - 0.2) ** 2 + (y - 0.8) ** 2)
            )
    return candidates, responses


def run() -> dict[str, list[dict]]:
    """Paired seeds and equal budgets; reveal only the selected synthetic response."""
    candidates, table = _table()
    optimum = max(table.values())
    results: dict[str, list[dict]] = {}
    for preset in ("random", "maximin", "optimizer"):
        results[preset] = []
        for seed in range(30):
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
            ids, regret = [], []
            best = -float("inf")
            for _ in range(20):
                proposal = campaign.ask(preset)
                version = campaign.reserve(proposal)
                key = proposal["candidate_id"]
                value = table[key]
                campaign.tell(
                    key, value, unit="score", reviewer="synthetic_replay", version=version
                )
                best = max(best, value)
                ids.append(key)
                regret.append(optimum - best)
            results[preset].append({"seed": seed, "ids": ids, "regret": regret})
    return results


if __name__ == "__main__":
    summary = {}
    for name, trials in run().items():
        final = [t["regret"][-1] for t in trials]
        summary[name] = {
            "seeds": len(trials),
            "evaluations_per_seed": len(trials[0]["ids"]),
            "mean_final_regret": mean(final),
            "median_final_regret": median(final),
            "sd_final_regret": stdev(final),
            "optimum_hits": final.count(0),
        }
    print(json.dumps(summary, indent=2, allow_nan=False))