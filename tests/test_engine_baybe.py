"""Contract tests for the stateless BayBE recommendation adapter."""

import copy
import importlib.metadata
import json
import math
from decimal import Decimal

import numpy as np
import pytest

from polymermcp import design, engine_baybe
from polymermcp.domain import Problem


def _installed_baybe() -> str | None:
    try:
        return importlib.metadata.version("baybe")
    except importlib.metadata.PackageNotFoundError:
        return None


def _base_payload() -> dict:
    # Wide bounds verify original units are preserved instead of range-normalized.
    return {
        "campaign_id": "baybe_contract",
        "seed": 17,
        "objective": "synthetic_score",
        "unit": "score",
        "cost_unit": "credits",
        "direction": "maximize",
        "parameters": {
            "x": {"lower": -1e18, "upper": 10.0, "decimals": 1, "unit": "u"},
            "y": {"lower": -1e18, "upper": 10.0, "decimals": 1, "unit": "u"},
            "z": {"lower": -1e18, "upper": 10.0, "decimals": 1, "unit": "u"},
        },
        "candidates": [
            {"id": "c0", "values": {"x": 0.04, "y": 0.0, "z": 1.0}, "cost": 1.0},
            {"id": "c1", "values": {"x": 1.04, "y": 1.0, "z": 1.0}, "cost": 2.0},
            {"id": "c2", "values": {"x": 0.04, "y": 2.0, "z": 1.0}, "cost": 3.0},
            {"id": "c3", "values": {"x": 1.04, "y": 3.0, "z": 2.0}, "cost": 4.0},
            {"id": "c4", "values": {"x": 0.04, "y": 4.0, "z": 1.0}, "cost": 5.0},
            {"id": "c5", "values": {"x": 1.04, "y": 5.0, "z": 1.0}, "cost": 6.0},
        ],
        "measurements": [
            {"candidate_id": "c2", "value": 4.0, "unit": "score"},
            {"candidate_id": "c0", "value": -2.0, "unit": "score"},
        ],
        "pending": ["c3"],
    }


def _stub_baybe(monkeypatch, handler, version: str = "0.16.0") -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    monkeypatch.setattr(design, "_baybe", handler)


def _assert_problem(payload, code: str | None = None) -> None:
    with pytest.raises(Problem) as exc:
        engine_baybe.run(payload)
    if code is not None:
        assert exc.value.detail["code"] == code


def test_example_is_fresh_strict_json_and_bounded():
    first = engine_baybe.example()
    second = engine_baybe.example()
    assert first == second
    assert first is not second
    first["pending"].append("extra")
    assert first != second
    json.dumps(second, allow_nan=False)
    assert set(second) == {
        "campaign_id",
        "seed",
        "objective",
        "unit",
        "cost_unit",
        "direction",
        "parameters",
        "candidates",
        "measurements",
        "pending",
    }
    assert 1 <= len(second["candidates"]) <= 128
    assert 1 <= len(second["parameters"]) <= 8
    assert len(second["measurements"]) >= 2


@pytest.mark.parametrize(("direction", "sign"), [("maximize", 1.0), ("minimize", -1.0)])
def test_stub_contract_alignment_constant_drop_pending_and_output(monkeypatch, direction, sign):
    calls: list[tuple] = []

    def fake_baybe(pool, observed, response, seed):
        calls.append((pool, observed, list(response), seed))
        return len(pool) - 1

    _stub_baybe(monkeypatch, fake_baybe)
    payload = _base_payload()
    payload["direction"] = direction
    before = copy.deepcopy(payload)

    result = engine_baybe.run(payload)

    assert payload == before
    assert len(calls) == 1
    pool, observed, response, seed = calls[0]
    assert 0 <= seed < 2**32
    expected_ids = sorted(["c0", "c1", "c2", "c3", "c4", "c5"])
    np.random.default_rng(payload["seed"]).shuffle(expected_ids)
    expected_free = [cid for cid in expected_ids if cid not in {"c0", "c2", "c3"}]
    coords = {
        "c0": (0.0, 0.0),
        "c1": (1.0, 1.0),
        "c2": (0.0, 2.0),
        "c3": (1.0, 3.0),
        "c4": (0.0, 4.0),
        "c5": (1.0, 5.0),
    }
    # Pending c3 is the only point with z=2.0, so z is constant across active points and dropped.
    assert pool == tuple(coords[cid] for cid in expected_free)
    assert observed == (coords["c2"], coords["c0"])
    assert response == [4.0 * sign, -2.0 * sign]

    chosen_id = expected_free[-1]
    expected_values = {
        "x": coords[chosen_id][0],
        "y": coords[chosen_id][1],
        "z": 1.0,
    }
    expected_cost = float(int(chosen_id[1]) + 1)
    assert result == {
        "campaign_id": "baybe_contract",
        "candidate_id": chosen_id,
        "values": expected_values,
        "units": {"x": "u", "y": "u", "z": "u"},
        "cost": expected_cost,
        "cost_unit": "credits",
        "objective": "synthetic_score",
        "unit": "score",
        "direction": direction,
        "preset": "baybe",
        "backend": "baybe",
        "backend_version": "0.16.0",
        "seed": 17,
        "review_only": True,
    }
    assert result["review_only"] is True
    assert set(result).isdisjoint(
        {"value", "prediction", "score", "uncertainty", "acquisition", "outcome", "version"}
    )
    json.dumps(result, allow_nan=False)


def test_large_seed_replay_derives_uint32_backend_seed(monkeypatch):
    seen_seeds: list[int] = []

    def fake_baybe(pool, observed, response, seed):
        seen_seeds.append(seed)
        return 0

    _stub_baybe(monkeypatch, fake_baybe)
    for raw_seed in (2**80, 2**80, 2**80 + 1):
        payload = _base_payload()
        payload["seed"] = raw_seed
        result = engine_baybe.run(payload)
        assert result["seed"] == raw_seed
    assert seen_seeds[0] == seen_seeds[1] != seen_seeds[2]
    assert all(type(s) is int and 0 <= s < 2**32 for s in seen_seeds)


def test_missing_or_wrong_baybe_version_fails_closed_without_calling_backend(monkeypatch):
    called = False

    def fail_if_called(pool, observed, response, seed):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(design, "_baybe", fail_if_called)

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    _assert_problem(_base_payload(), "unavailable")
    assert not called

    for wrong in ("0.15.0", "0.16.1", "0.16.0.post1", ""):
        monkeypatch.setattr(importlib.metadata, "version", lambda name, v=wrong: v)
        _assert_problem(_base_payload(), "unavailable")
        assert not called


def test_metadata_lookup_error_fails_closed_without_echoing_exception(monkeypatch):
    called = False

    def fail_if_called(pool, observed, response, seed):
        nonlocal called
        called = True
        return 0

    def broken(name):
        raise OSError("sensitive/internal/metadata_path failed")

    monkeypatch.setattr(design, "_baybe", fail_if_called)
    monkeypatch.setattr(importlib.metadata, "version", broken)
    with pytest.raises(Problem) as exc:
        engine_baybe.run(_base_payload())
    assert exc.value.detail["code"] == "unavailable"
    assert "sensitive" not in str(exc.value)
    assert "sensitive" not in json.dumps(exc.value.detail)
    assert len(exc.value.detail["message"]) <= 120
    assert not called


@pytest.mark.parametrize("bad_index", [-1, 3, 99, True, False, 0.0, "0", None, np.int64(0)])
def test_invalid_backend_index_raises_problem(monkeypatch, bad_index):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: bad_index)
    _assert_problem(_base_payload(), "unavailable")


def test_backend_exception_raises_problem(monkeypatch):
    def boom(pool, observed, response, seed):
        raise RuntimeError("backend crash")

    _stub_baybe(monkeypatch, boom)
    _assert_problem(_base_payload(), "unavailable")


def test_limits_accept_128_candidates_and_8_dimensions_and_reject_above(monkeypatch):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: 0)
    dims = [f"p{i}" for i in range(8)]
    parameters = {k: {"lower": 0.0, "upper": 10.0, "decimals": 1, "unit": "u"} for k in dims}
    candidates = [
        {
            "id": f"c{i}",
            "values": {k: float((i >> j) & 1) for j, k in enumerate(dims)},
            "cost": 1.0,
        }
        for i in range(128)
    ]
    payload: dict = {
        "campaign_id": "limit_ok",
        "seed": 3,
        "objective": "obj",
        "unit": "score",
        "cost_unit": "credit",
        "direction": "maximize",
        "parameters": parameters,
        "candidates": candidates,
        "measurements": [
            {"candidate_id": "c0", "value": 1.0, "unit": "score"},
            {"candidate_id": "c1", "value": 2.0, "unit": "score"},
        ],
        "pending": [],
    }
    result = engine_baybe.run(payload)
    assert result["review_only"] is True
    assert len(result["values"]) == 8

    too_many = copy.deepcopy(payload)
    too_many["candidates"].append({"id": "c128", "values": {k: 2.0 for k in dims}, "cost": 1.0})
    _assert_problem(too_many, "invalid_input")

    too_wide = copy.deepcopy(payload)
    too_wide["parameters"]["p8"] = {"lower": 0.0, "upper": 10.0, "decimals": 1, "unit": "u"}
    for cand in too_wide["candidates"]:
        cand["values"]["p8"] = 0.0
    _assert_problem(too_wide, "invalid_input")

    too_many_measurements = copy.deepcopy(payload)
    too_many_measurements["measurements"] = [
        {"candidate_id": f"c{i % 128}", "value": float(i), "unit": "score"} for i in range(129)
    ]
    _assert_problem(too_many_measurements, "invalid_input")

    too_many_pending = copy.deepcopy(payload)
    too_many_pending["pending"] = [f"c{i % 128}" for i in range(129)]
    _assert_problem(too_many_pending, "invalid_input")


def test_exhaustion_and_insufficient_observations(monkeypatch):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: 0)

    empty_obs = _base_payload()
    empty_obs["measurements"] = []
    _assert_problem(empty_obs, "unavailable")

    one_obs_plus_pending = _base_payload()
    one_obs_plus_pending["measurements"] = [{"candidate_id": "c0", "value": 1.0, "unit": "score"}]
    one_obs_plus_pending["pending"] = ["c1", "c3"]
    _assert_problem(one_obs_plus_pending, "unavailable")

    exhausted = _base_payload()
    exhausted["pending"] = ["c1", "c3", "c4", "c5"]
    _assert_problem(exhausted, "exhausted")

    exhausted_one_obs = _base_payload()
    exhausted_one_obs["measurements"] = [{"candidate_id": "c0", "value": 1.0, "unit": "score"}]
    exhausted_one_obs["pending"] = ["c1", "c2", "c3", "c4", "c5"]
    _assert_problem(exhausted_one_obs, "exhausted")


def test_duplicate_conflicting_unknown_collision_bounds_and_unit_mismatch(monkeypatch):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: 0)

    dup_cand = _base_payload()
    dup_cand["candidates"][1]["id"] = "c0"
    _assert_problem(dup_cand, "duplicate")

    rounded_collision = _base_payload()
    rounded_collision["candidates"][1]["values"] = {"x": 0.02, "y": 0.0, "z": 1.0}
    _assert_problem(rounded_collision, "duplicate")

    rounded_oob = _base_payload()
    rounded_oob["parameters"]["x"]["upper"] = 0.99
    _assert_problem(rounded_oob, "infeasible")

    bad_bounds = _base_payload()
    bad_bounds["parameters"]["x"]["lower"] = 10.0
    _assert_problem(bad_bounds, "infeasible")

    extra_param = _base_payload()
    extra_param["candidates"][0]["values"]["w"] = 0.0
    _assert_problem(extra_param, "invalid_input")

    dup_meas = _base_payload()
    dup_meas["measurements"].append({"candidate_id": "c0", "value": 9.0, "unit": "score"})
    _assert_problem(dup_meas, "duplicate")

    dup_pending = _base_payload()
    dup_pending["pending"] = ["c3", "c3"]
    _assert_problem(dup_pending, "duplicate")

    overlap = _base_payload()
    overlap["pending"] = ["c0"]
    _assert_problem(overlap, "duplicate")

    unknown_meas = _base_payload()
    unknown_meas["measurements"].append({"candidate_id": "ghost", "value": 1.0, "unit": "score"})
    _assert_problem(unknown_meas, "invalid_input")

    unknown_pending = _base_payload()
    unknown_pending["pending"] = ["ghost"]
    _assert_problem(unknown_pending, "invalid_input")

    unit_mismatch = _base_payload()
    unit_mismatch["measurements"][0]["unit"] = "other"
    _assert_problem(unit_mismatch, "invalid_input")


class _DictSubclass(dict):
    pass


@pytest.mark.parametrize(
    "bad_payload",
    [
        None,
        [],
        "payload",
        _DictSubclass(),
    ],
)
def test_non_dict_payloads_rejected(monkeypatch, bad_payload):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: 0)
    _assert_problem(bad_payload, "invalid_input")


def _mutate(fn):
    payload = _base_payload()
    fn(payload)
    return payload


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.__setitem__("extra", 1),
        lambda p: p.__setitem__("model", "shadow"),
        lambda p: p.pop("pending"),
        lambda p: p.pop("measurements"),
        lambda p: p.__setitem__(1, "non_string_key"),
        lambda p: p.__setitem__("pending", ("c3",)),
        lambda p: p["parameters"].__setitem__(
            1, {"lower": 0.0, "upper": 1.0, "decimals": 1, "unit": "u"}
        ),
        lambda p: p.__setitem__("pending", [[[[[[[[[0]]]]]]]]]),
        lambda p: p.__setitem__("seed", True),
        lambda p: p.__setitem__("seed", -1),
        lambda p: p.__setitem__("seed", "17"),
        lambda p: p.__setitem__("direction", "auto"),
        lambda p: p.__setitem__("unit", " "),
        lambda p: p["parameters"]["x"].__setitem__("decimals", True),
        lambda p: p["parameters"]["x"].__setitem__("decimals", 13),
        lambda p: p["parameters"]["x"].__setitem__("lower", False),
        lambda p: p["candidates"][0].__setitem__("cost", True),
        lambda p: p["candidates"][0].__setitem__("cost", -0.1),
        lambda p: p["candidates"][0].__setitem__("cost", "1.0"),
        lambda p: p["candidates"][0]["values"].__setitem__("x", True),
        lambda p: p["candidates"][0]["values"].__setitem__("x", "0.04"),
        lambda p: p["candidates"][0]["values"].__setitem__("x", np.float64(0.04)),
        lambda p: p["candidates"][0]["values"].__setitem__("x", np.int64(0)),
        lambda p: p["candidates"][0]["values"].__setitem__("x", Decimal("0.04")),
        lambda p: p["candidates"][0]["values"].__setitem__("x", math.nan),
        lambda p: p["candidates"][0]["values"].__setitem__("x", math.inf),
        lambda p: p["candidates"][0]["values"].__setitem__("x", 10**400),
        lambda p: p["measurements"][0].__setitem__("value", False),
        lambda p: p["measurements"][0].__setitem__("value", "4.0"),
        lambda p: p["measurements"][0].__setitem__("value", np.bool_(True)),
        lambda p: p["measurements"][0].__setitem__("value", -math.inf),
        lambda p: p["measurements"][0].__setitem__("value", 10**400),
        lambda p: p["measurements"][0].__setitem__("extra", 1),
    ],
)
def test_strict_json_validation_rejects_bool_coercion_and_nonfinite(monkeypatch, mutator):
    _stub_baybe(monkeypatch, lambda pool, observed, response, seed: 0)
    _assert_problem(_mutate(mutator), "invalid_input")


@pytest.mark.skipif(_installed_baybe() != "0.16.0", reason="BayBE 0.16.0 absent")
def test_real_baybe_smoke_replays_statelessly():
    payload = engine_baybe.example()
    first = engine_baybe.run(payload)
    second = engine_baybe.run(payload)
    assert first == second
    assert first["review_only"] is True
    assert first["backend"] == "baybe"
    assert first["backend_version"] == "0.16.0"
    excluded = {m["candidate_id"] for m in payload["measurements"]} | set(payload["pending"])
    assert first["candidate_id"] not in excluded
    json.dumps(first, allow_nan=False)
