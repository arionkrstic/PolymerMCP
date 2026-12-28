"""PolyKin adapter tests: dependency-free injection plus optional real smoke."""

import importlib
import importlib.metadata
import json
import sys
import types
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from polymermcp import engine_polykin, kinetics
from polymermcp.domain import Problem

BASE: dict[str, Any] = {"f0": 0.5, "r1": 1.0, "r2": 2.0, "X": [0.2]}
NEUTRAL: dict[str, Any] = {"f0": 0.5, "r1": 1.0, "r2": 1.0, "X": [0.2, 0.5]}
SINGLE: dict[str, Any] = {"f0": 0.5, "r1": 1.0, "r2": 1.0, "X": [0.2]}


def _with(**changes: Any) -> dict:
    payload = {**BASE, "X": list(BASE["X"])}
    payload.update(changes)
    return payload


def _install(
    monkeypatch: pytest.MonkeyPatch,
    drift: Callable[..., Any],
    instant: Callable[..., Any],
    version: str | BaseException = "0.8.0",
) -> None:
    module: Any = types.SimpleNamespace(
        monomer_drift_binary=drift,
        inst_copolymer_binary=instant,
    )
    package: Any = types.SimpleNamespace(copolymerization=module)
    monkeypatch.setitem(sys.modules, "polykin", package)
    monkeypatch.setitem(sys.modules, "polykin.copolymerization", module)

    def metadata_version(name: str) -> str:
        if name != "polykin":
            raise importlib.metadata.PackageNotFoundError(name)
        if isinstance(version, BaseException):
            raise version
        return version

    monkeypatch.setattr(importlib.metadata, "version", metadata_version)


def _assert_json_safe(value: object) -> None:
    json.dumps(value, allow_nan=False)
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str
            _assert_json_safe(item)
    elif isinstance(value, list):
        for item in value:
            _assert_json_safe(item)
    else:
        assert type(value) in (str, int, float, bool, type(None))
        if type(value) is float:
            assert np.isfinite(value)


def test_example_is_valid_synthetic_payload():
    payload = engine_polykin.example()
    assert isinstance(payload, dict)
    assert set(payload) == {"f0", "r1", "r2", "X"}
    assert type(payload["f0"]) is float
    assert type(payload["r1"]) is float
    assert type(payload["r2"]) is float
    assert 0.0 < payload["f0"] < 1.0
    assert 0.01 <= payload["r1"] <= 100.0
    assert 0.01 <= payload["r2"] <= 100.0
    assert isinstance(payload["X"], list)
    assert 1 <= len(payload["X"]) <= 100
    assert all(type(x) is float and 1e-4 <= x <= 0.95 for x in payload["X"])
    assert payload["r1"] != payload["r2"]
    _assert_json_safe(payload)
    assert engine_polykin.example() is not payload


@pytest.mark.parametrize(
    "version",
    [
        importlib.metadata.PackageNotFoundError("polykin"),
        "0.7.0",
        "0.8.0.post1",
        "",
    ],
)
def test_requires_exact_polykin_version(monkeypatch, version):
    def forbidden(*args, **kwargs):
        raise AssertionError("backend must not be called")

    _install(monkeypatch, forbidden, forbidden, version=version)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(NEUTRAL)
    assert caught.value.detail["code"] == "unavailable"
    message = str(caught.value).lower()
    assert "polykin" in message
    assert "0.8.0" in message
    assert "install" in message


def test_metadata_failure_is_problem(monkeypatch):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: 0.5,
    )

    def broken_version(name: str) -> str:
        raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(importlib.metadata, "version", broken_version)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(NEUTRAL)
    assert caught.value.detail["code"] == "unavailable"
    assert "install" in str(caught.value).lower()


def test_neutral_point_matches_native_and_is_json_safe(monkeypatch):
    calls = []

    def drift(**kwargs):
        calls.append(kwargs)
        return np.full(len(kwargs["x"]), 0.5)

    _install(monkeypatch, drift, lambda f1, r1, r2: 0.5)
    result = engine_polykin.run(NEUTRAL)
    assert calls == [
        {
            "f10": 0.5,
            "x": [0.2, 0.5],
            "r1": 1.0,
            "r2": 1.0,
            "atol": 1e-12,
            "rtol": 1e-10,
            "method": "RK45",
        }
    ]
    assert result["engine"] == "polykin"
    assert result["engine_version"] == "0.8.0"
    assert result["f0"] == 0.5
    assert result["r1"] == 1.0
    assert result["r2"] == 1.0
    assert result["sources"] == ["polykin", "polymermcp"]
    assert result["tolerance"] == 1e-6
    assert result["agrees"] is True
    assert result["max_abs_error"] == {
        "f1": 0.0,
        "F1": 0.0,
        "F1_cumulative": 0.0,
    }
    assert [point["X"] for point in result["points"]] == [0.2, 0.5]
    for point in result["points"]:
        assert set(point) == {"X", "polykin", "polymermcp"}
        assert point["polykin"] == {"f1": 0.5, "F1": 0.5, "F1_cumulative": 0.5}
        assert point["polymermcp"] == point["polykin"]
    _assert_json_safe(result)


def test_numpy_scalar_from_inst_is_accepted(monkeypatch):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: np.float64(0.5),
    )
    assert engine_polykin.run(NEUTRAL)["agrees"] is True


def test_inclusive_bounds_accepted(monkeypatch):
    monkeypatch.setattr(
        kinetics,
        "drift",
        lambda f0, r1, r2, X: [{"X": x, "f1": 0.5, "F1": 0.5, "F1_cumulative": 0.5} for x in X],
    )
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: 0.5,
    )
    payload = {"f0": 0.5, "r1": 0.01, "r2": 100.0, "X": [1e-4, 0.95]}
    result = engine_polykin.run(payload)
    assert [point["X"] for point in result["points"]] == [1e-4, 0.95]
    assert result["agrees"] is True


def test_ordering_and_duplicates_restored(monkeypatch):
    requested = [0.5, 0.1, 0.5, 0.25, 0.1]
    seen_x = []

    def drift(**kwargs):
        seen_x.append(list(kwargs["x"]))
        values = {0.1: 0.45, 0.25: 0.5, 0.5: 0.55}
        return np.array([values[x] for x in kwargs["x"]])

    inst_inputs = []

    def instant(f1, r1, r2):
        inst_inputs.append(float(f1))
        return float(f1) + 0.05

    _install(monkeypatch, drift, instant)
    native_calls = []

    def native(f0, r1, r2, X):
        native_calls.append((f0, r1, r2, list(X)))
        return [{"X": x, "f1": 0.5, "F1": 0.5, "F1_cumulative": 0.5} for x in X]

    monkeypatch.setattr(kinetics, "drift", native)
    result = engine_polykin.run({"f0": 0.5, "r1": 0.5, "r2": 2.0, "X": requested})
    assert seen_x == [[0.1, 0.25, 0.5]]
    assert inst_inputs == [0.45, 0.5, 0.55]
    assert native_calls == [(0.5, 0.5, 2.0, requested)]
    assert [point["X"] for point in result["points"]] == requested
    expected = {
        0.1: (0.45, 0.50, 0.95),
        0.25: (0.5, 0.55, 0.50),
        0.5: (0.55, 0.60, 0.45),
    }
    for point in result["points"]:
        assert set(point) == {"X", "polykin", "polymermcp"}
        f1, F1, cumulative = expected[point["X"]]
        assert point["polykin"]["f1"] == pytest.approx(f1)
        assert point["polykin"]["F1"] == pytest.approx(F1)
        assert point["polykin"]["F1_cumulative"] == pytest.approx(cumulative)
    assert result["points"][0] == result["points"][2]
    assert result["points"][1] == result["points"][4]


@pytest.mark.parametrize(
    "bad",
    [
        [0.5],
        0.5,
        np.array(0.5),
        np.array([[0.5]]),
        np.array([0.5, 0.5]),
        np.array([], dtype=float),
        np.array([True]),
        np.array([0.5 + 0j]),
        np.array([0.5], dtype=object),
        np.array(["0.5"]),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([0.0]),
        np.array([-0.01]),
        np.array([1.0]),
        np.array([1.01]),
    ],
)
def test_drift_result_validation(monkeypatch, bad):
    _install(monkeypatch, lambda **kwargs: bad, lambda f1, r1, r2: 0.5)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(SINGLE)
    assert caught.value.detail["code"] == "numerical_failure"


@pytest.mark.parametrize(
    "bad",
    [
        np.array([0.5]),
        np.array(0.5),
        [0.5],
        None,
        True,
        np.bool_(True),
        "0.5",
        float("nan"),
        float("inf"),
        -0.01,
        0.0,
        1.0,
        1.01,
        0.5 + 0j,
    ],
)
def test_inst_result_validation(monkeypatch, bad):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: bad,
    )
    with pytest.raises(Problem) as caught:
        engine_polykin.run(SINGLE)
    assert caught.value.detail["code"] == "numerical_failure"


@pytest.mark.parametrize("target", ["drift", "instant"])
def test_backend_errors_become_problem(monkeypatch, target):
    def boom(*args, **kwargs):
        raise RuntimeError("synthetic backend failure")

    drift = boom if target == "drift" else lambda **kwargs: np.full(len(kwargs["x"]), 0.5)
    instant = boom if target == "instant" else lambda f1, r1, r2: 0.5
    _install(monkeypatch, drift, instant)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(NEUTRAL)
    assert caught.value.detail["code"] == "numerical_failure"
    assert "synthetic backend failure" in str(caught.value)


def test_polykin_import_failure_is_problem(monkeypatch):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: 0.5,
    )
    monkeypatch.delitem(sys.modules, "polykin", raising=False)
    monkeypatch.delitem(sys.modules, "polykin.copolymerization", raising=False)
    real_import = importlib.import_module

    def blocked(name, *args, **kwargs):
        if name == "polykin.copolymerization":
            raise ImportError("synthetic import failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", blocked)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(NEUTRAL)
    assert caught.value.detail["code"] == "unavailable"
    assert "install" in str(caught.value).lower()


def test_disagreement_is_visible(monkeypatch):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5),
        lambda f1, r1, r2: 0.5 + 5e-6,
    )
    result = engine_polykin.run(NEUTRAL)
    assert result["agrees"] is False
    assert result["tolerance"] == 1e-6
    assert result["max_abs_error"]["f1"] == 0.0
    assert result["max_abs_error"]["F1"] == pytest.approx(5e-6)
    assert result["max_abs_error"]["F1_cumulative"] == 0.0
    assert result["max_abs_error"]["F1"] > result["tolerance"]
    assert all(point["polykin"]["F1"] == pytest.approx(0.5 + 5e-6) for point in result["points"])
    assert all(point["polymermcp"]["F1"] == 0.5 for point in result["points"])
    _assert_json_safe(result)


def test_drift_disagreement_updates_inventory_and_errors(monkeypatch):
    _install(
        monkeypatch,
        lambda **kwargs: np.full(len(kwargs["x"]), 0.5 + 2e-5),
        lambda f1, r1, r2: 0.5,
    )
    result = engine_polykin.run(NEUTRAL)
    assert result["agrees"] is False
    assert result["max_abs_error"]["f1"] == pytest.approx(2e-5)
    assert result["max_abs_error"]["F1"] == pytest.approx(0.0)
    assert result["max_abs_error"]["F1_cumulative"] == pytest.approx(8e-5)


@pytest.mark.parametrize(
    "payload,field",
    [
        (None, None),
        ([], None),
        ("bad", None),
        ({"f0": 0.5, "r1": 1.0, "r2": 2.0}, "X"),
        (_with(extra=1), "extra"),
        (_with(f0=True), "f0"),
        (_with(f0=False), "f0"),
        (_with(f0="0.5"), "f0"),
        (_with(f0=None), "f0"),
        (_with(f0=0.0), "f0"),
        (_with(f0=1.0), "f0"),
        (_with(f0=-0.1), "f0"),
        (_with(f0=float("nan")), "f0"),
        (_with(f0=float("inf")), "f0"),
        (_with(r1=0.009), "r1"),
        (_with(r1=100.1), "r1"),
        (_with(r1=True), "r1"),
        (_with(r1="1.0"), "r1"),
        (_with(r2=0.009), "r2"),
        (_with(r2=100.1), "r2"),
        (_with(r2=False), "r2"),
        (_with(X=[]), "X"),
        (_with(X=(0.2,)), "X"),
        (_with(X=[0.2] * 101), "X"),
        (_with(X=[0.0]), "X"),
        (_with(X=[1e-5]), "X"),
        (_with(X=[0.951]), "X"),
        (_with(X=[True]), "X"),
        (_with(X=["0.2"]), "X"),
        (_with(X=[float("nan")]), "X"),
        (_with(X=[0.2, None]), "X"),
        (_with(X=[0.2, 1.0]), "X"),
    ],
)
def test_invalid_payloads(monkeypatch, payload, field):
    def forbidden(*args, **kwargs):
        raise AssertionError("validation must precede PolyKin requirement")

    monkeypatch.setattr(importlib.metadata, "version", forbidden)
    with pytest.raises(Problem) as caught:
        engine_polykin.run(payload)
    assert caught.value.detail["code"] == "invalid_input"
    if field is not None:
        assert field in caught.value.detail["fields"]


def test_optional_real_asymmetric_smoke():
    try:
        installed = importlib.metadata.version("polykin")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("polykin is not installed")
    if installed != "0.8.0":
        pytest.skip(f"polykin {installed} is not 0.8.0")
    pytest.importorskip("polykin.copolymerization")
    payload = {"f0": 0.3, "r1": 0.16, "r2": 2.4, "X": [0.7, 0.2, 0.5, 0.2]}
    result = engine_polykin.run(payload)
    assert result["agrees"] is True
    assert result["engine_version"] == "0.8.0"
    assert [point["X"] for point in result["points"]] == payload["X"]
    assert all(error <= 1e-6 for error in result["max_abs_error"].values())
    _assert_json_safe(result)
