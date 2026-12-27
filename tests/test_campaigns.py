"""Small offline oracles; the full 30-by-20 benchmark is not a unit test."""

import json
from math import exp, pi, tan
from pathlib import Path
from runpy import run_path

import pytest

from polymermcp.design import Campaign
from polymermcp.domain import Problem

run = run_path(str(Path(__file__).parents[1] / "benchmarks" / "campaigns.py"))["run"]


def score(key):
    # Independent integer-grid form of the two synthetic peaks.
    i, j = map(int, key.split("_"))
    return exp(-0.2 * ((i - 7) ** 2 + (j - 3) ** 2)) + 0.65 * exp(
        -0.12 * ((i - 2) ** 2 + (j - 8) ** 2)
    )


def check_two_seeds(stats, a, b):
    # With two seeds the t distribution is Cauchy and SE = |a-b|/2.
    center = (a + b) / 2
    se = abs(a - b) / 2
    half_width = se / tan(pi * 0.025)
    assert stats["n"] == 2
    assert stats["mean"] == pytest.approx(center, abs=1e-12)
    assert stats["se"] == pytest.approx(se, abs=1e-12)
    assert stats["ci95"] == pytest.approx([center - half_width, center + half_width], abs=1e-8)


def test_small_replay_and_paired_intervals():
    report = run(n_seeds=2, evaluations=6)
    assert json.loads(json.dumps(report, allow_nan=False)) == run(n_seeds=2, evaluations=6)
    assert report["grid_size"] == 121
    assert [row["seed"] for row in report["trials"]] == [0, 1]
    grid = {f"{i}_{j}": score(f"{i}_{j}") for i in range(11) for j in range(11)}
    optimum = max(grid.values())
    finals = {}
    for preset in ("random", "maximin", "optimizer"):
        summary = report["summary"][preset]
        assert summary["failures"] == summary["hard_constraint_violations"] == 0
        assert summary["evaluations"] == 12
        finals[preset] = []
        for row in report["trials"]:
            trial = row[preset]
            ids = trial["ids"]
            assert ids[0] == row["random"]["ids"][0]
            assert len(set(ids)) == len(ids) == 6
            expected = [optimum - max(grid[key] for key in ids[:k]) for k in range(1, 7)]
            assert trial["regret"] == pytest.approx(expected, abs=1e-12)
            assert trial["final_regret"] == pytest.approx(expected[-1], abs=1e-12)
            finals[preset].append(expected[-1])
        check_two_seeds(summary["final_regret"], *finals[preset])
    for baseline in ("random", "maximin"):
        differences = [finals["optimizer"][i] - finals[baseline][i] for i in (0, 1)]
        check_two_seeds(report["paired_optimizer_minus_baseline"][baseline], *differences)


def test_failed_and_infeasible_trials_stay_in_pairs(monkeypatch):
    ask = Campaign.ask

    def interrupted(self, preset):
        proposal = ask(self, preset)
        if proposal["seed"] == 0 and proposal["version"] == 2 and preset == "optimizer":
            raise RuntimeError("synthetic interruption")
        if proposal["seed"] == 1 and preset == "random":
            proposal["values"]["x"] = 1.1
        return proposal

    monkeypatch.setattr(Campaign, "ask", interrupted)
    report = run(n_seeds=2, evaluations=3)
    first, second = report["trials"]
    assert first["optimizer"]["failure"] == "RuntimeError"
    assert len(first["optimizer"]["ids"]) == 1
    assert second["random"]["ids"] == []
    scores = [score(f"{i}_{j}") for i in range(11) for j in range(11)]
    penalty = max(scores) - min(scores)
    assert first["optimizer"]["final_regret"] == pytest.approx(penalty, abs=1e-12)
    assert second["random"]["final_regret"] == pytest.approx(penalty, abs=1e-12)
    summary = report["summary"]
    assert summary["optimizer"]["failures"] == summary["random"]["failures"] == 1
    assert summary["optimizer"]["hard_constraint_violations"] == 0
    assert summary["random"]["hard_constraint_violations"] == 1
    assert summary["maximin"]["evaluations"] == 6
    check_two_seeds(
        report["paired_optimizer_minus_baseline"]["random"],
        penalty - first["random"]["final_regret"],
        second["optimizer"]["final_regret"] - penalty,
    )
    check_two_seeds(
        summary["optimizer"]["final_regret"], penalty, second["optimizer"]["final_regret"]
    )


def test_boolean_is_not_unit_cost(monkeypatch):
    ask = Campaign.ask
    monkeypatch.setattr(Campaign, "ask", lambda self, preset: dict(ask(self, preset), cost=True))
    report = run(n_seeds=1, evaluations=1)
    for summary in report["summary"].values():
        assert summary["hard_constraint_violations"] == 1
        assert summary["final_regret"]["ci95"] is None


def test_all_campaigns_reject_grid(monkeypatch):
    def reject(*args, **kwargs):
        raise Problem("infeasible", "synthetic rejection")

    monkeypatch.setattr(Campaign, "__init__", reject)
    report = run(n_seeds=2, evaluations=1)
    json.dumps(report, allow_nan=False)
    for summary in report["summary"].values():
        assert summary["failures"] == summary["hard_constraint_violations"] == 2
        assert summary["evaluations"] == 0
    for paired in report["paired_optimizer_minus_baseline"].values():
        check_two_seeds(paired, 0, 0)
