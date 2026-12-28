"""Exercise the recommendation boundary without importing optional packages."""

import json
import random
from math import inf, nextafter
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from polymermcp import design
from polymermcp.domain import Problem


def _campaign(seed=17, direction="minimize"):
    # Every x/y pair would collapse to (1, 1) under float range normalization.
    return design.Campaign(
        "approved",
        [
            {"id": str(i), "values": {"x": i % 2 + 0.04, "y": i, "z": 1}, "cost": 1}
            for i in range(6)
        ],
        parameters={k: {"lower": -1e18, "upper": 10, "unit": "u", "decimals": 1} for k in "xyz"},
        feasible=lambda v: v["x"] == v["y"] % 2,
        seed=seed,
        objective="synthetic",
        direction=direction,
        unit="score",
        cost_unit="credit",
    )


def _complete(campaign, value):
    offer = campaign.ask()
    campaign.tell(
        offer["candidate_id"], value, unit="score", reviewer="r", version=campaign.reserve(offer)
    )
    return int(offer["candidate_id"])


def _available(monkeypatch, recommend):
    monkeypatch.setattr(design, "presets", lambda: {"baybe": {"available": True}})
    monkeypatch.setattr(design, "_baybe_recommend", recommend)


def _unavailable(campaign):
    before = campaign.snapshot()
    with pytest.raises(Problem) as error:
        campaign.ask("baybe")
    assert error.value.detail["code"] == "unavailable"
    assert campaign.snapshot() == before


@pytest.mark.parametrize(("direction", "sign"), [("minimize", -1), ("maximize", 1)])
def test_only_free_rounded_points_and_signed_measurements(monkeypatch, direction, sign):
    calls: list[tuple] = []

    def recommend(pool, observed, response, seed):
        calls.append((pool, observed, list(response)))
        return [pool[-1]]

    _available(monkeypatch, recommend)
    c = _campaign(direction=direction)
    first = _complete(c, 4)
    c.reserve(c.ask())
    _unavailable(c)  # Pending is not a second result.
    second = _complete(c, -2)
    assert not calls
    while len(c.snapshot()["pending"]) < 4:
        before = c.snapshot()
        offer = c.ask("baybe")
        assert c.snapshot() == before
        assert c.ask("baybe") == offer
        assert len(calls) == 1
        pool, observed, response = calls.pop()
        pending = {int(p["candidate_id"]) for p in before["pending"]}
        free = set(range(6)) - pending - {first, second}
        assert sorted(pool) == sorted((i % 2, i) for i in free)
        assert list(observed) == [(first % 2, first), (second % 2, second)]
        assert response == [4 * sign, -2 * sign]
        x, y = pool[-1]
        assert offer["candidate_id"] == str(int(y))
        assert offer["values"] == {"x": x, "y": y, "z": 1}
        c.reserve(offer)
    with pytest.raises(Problem) as error:
        c.ask("baybe")
    assert error.value.detail["code"] == "exhausted"


@pytest.mark.parametrize(
    "bad_rows",
    [
        lambda p, o, held: [],
        lambda p, o, held: [p[0], p[0]],
        lambda p, o, held: [o[0]],
        lambda p, o, held: [held],
        lambda p, o, held: [(1 - p[0][0], p[0][1])],
        lambda p, o, held: [(bool(p[0][0]), p[0][1])],
        lambda p, o, held: [(str(p[0][0]), p[0][1])],
        lambda p, o, held: [(p[0][0], nextafter(p[0][1], inf))],
        lambda p, o, held: [(p[0][0], np.nan)],
        lambda p, o, held: [p[0][:1]],
    ],
)
def test_malformed_or_ineligible_result_never_becomes_an_offer(monkeypatch, bad_rows):
    c = _campaign()
    _complete(c, 1)
    _complete(c, 2)
    pending = c.ask()
    c.reserve(pending)
    held = tuple(pending["values"][k] for k in "xy")
    _available(monkeypatch, lambda p, o, response, seed: bad_rows(p, o, held))
    _unavailable(c)
    _available(monkeypatch, lambda p, o, response, seed: [p[0]])
    assert c.ask("baybe")["candidate_id"] == c.ask("random")["candidate_id"]


def test_seed_replay_and_rng_restoration_even_on_backend_failure(monkeypatch):
    seeds: list[int] = []

    def recommend(pool, observed, response, seed):
        seeds.append(seed)
        random.random()
        np.random.random()
        if len(seeds) == 1:
            raise OSError("optional native library unavailable")
        return [pool[0]]

    _available(monkeypatch, recommend)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    for seed in (2**80, 2**80, 2**80 + 1):
        c = _campaign(seed)
        _complete(c, 1)
        _complete(c, 2)
        if not seeds:
            _unavailable(c)
            assert random.getstate() == python_state
            np.testing.assert_equal(np.random.get_state(), numpy_state)
        c.ask("baybe")
        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert seeds[0] == seeds[1] == seeds[2] != seeds[3]
    assert all(0 <= seed < 2**32 for seed in seeds)


def _benchmark():
    return run_path(str(Path(__file__).parents[1] / "benchmarks" / "baybe_replay.py"))


def test_missing_backend_and_no_benchmark_substitution(monkeypatch):
    monkeypatch.setattr(design, "presets", lambda: {"baybe": {"available": False}})
    c = _campaign()
    _complete(c, 1)
    _complete(c, 2)
    _unavailable(c)
    run = _benchmark()["run"]
    with pytest.raises(ValueError):
        run(n_seeds=1, evaluations=2)
    with pytest.raises(Problem) as error:
        run(n_seeds=1, evaluations=3)
    assert error.value.detail["code"] == "unavailable"


def test_replay_counts_warmup_and_stops_at_first_backend_failure(monkeypatch):
    observations: list[int] = []

    def unavailable(pool, observed, response, seed):
        observations.append(len(observed))
        raise ImportError("missing backend dependency")

    _available(monkeypatch, unavailable)
    with pytest.raises(Problem) as error:
        _benchmark()["run"](n_seeds=2, evaluations=4)
    assert error.value.detail["code"] == "unavailable"
    assert observations == [2]


def test_baselines_share_initialization_and_charge_each_lookup():
    trial = _benchmark()["_trial"]
    candidates, table = run_path(str(Path(__file__).parents[1] / "benchmarks" / "design.py"))[
        "_table"
    ]()
    assert len(candidates) == len(table) == 121
    random_run = trial("random", 7, 5, candidates, table)
    maximin_run = trial("maximin", 7, 5, candidates, table)
    assert random_run["ids"][:2] == maximin_run["ids"][:2]
    for result in (random_run, maximin_run):
        ids = result["ids"]
        assert len(set(ids)) == len(ids) == 5
        assert result["regret"] == [
            max(table.values()) - max(table[k] for k in ids[:n]) for n in range(1, 6)
        ]


@pytest.mark.skipif(not design.presets()["baybe"]["available"], reason="optional BayBE absent")
def test_real_backend_smoke_replays_on_the_complete_table():
    benchmark = _benchmark()
    result = benchmark["run"](n_seeds=1, evaluations=3)
    assert result == benchmark["run"](n_seeds=1, evaluations=3)
    json.dumps(result, allow_nan=False)
    _, table = run_path(str(Path(__file__).parents[1] / "benchmarks" / "design.py"))["_table"]()
    trials = result["trials"]
    assert set(trials) == {"random", "maximin", "baybe"}
    for runs in trials.values():
        (trial,) = runs
        ids = trial["ids"]
        assert ids[:2] == trials["maximin"][0]["ids"][:2]
        assert len(set(ids)) == len(ids) == 3
        assert trial["regret"] == [
            max(table.values()) - max(table[k] for k in ids[:n]) for n in range(1, 4)
        ]
