"""Contract tests for the finite methyl-capped RadonPy adapter using injected fakes."""

import builtins
import copy
import importlib.metadata
import json
import sys
import types
from typing import Any

import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from polymermcp import engine_radonpy
from polymermcp.domain import Problem


def _install_metadata(monkeypatch, versions):
    def version(distribution):
        try:
            return versions[distribution]
        except KeyError:
            raise importlib.metadata.PackageNotFoundError(distribution) from None

    monkeypatch.setattr(importlib.metadata, "version", version)


def _install_poly(monkeypatch, handler):
    poly: Any = types.ModuleType("radonpy.core.poly")
    poly.make_linearpolymer = handler
    core: Any = types.ModuleType("radonpy.core")
    core.poly = poly
    root: Any = types.ModuleType("radonpy")
    root.core = core
    monkeypatch.setitem(sys.modules, "radonpy", root)
    monkeypatch.setitem(sys.modules, "radonpy.core", core)
    monkeypatch.setitem(sys.modules, "radonpy.core.poly", poly)
    return poly


def _ready(monkeypatch, handler, versions=None):
    installed = {"radonpy-pypi": "0.2.11"}
    if versions:
        installed.update(versions)
    _install_metadata(monkeypatch, installed)
    return _install_poly(monkeypatch, handler)


def _assert_problem(payload, code=None):
    with pytest.raises(Problem) as exc:
        engine_radonpy.run(payload)
    if code is not None:
        assert exc.value.detail["code"] == code
    return exc.value


def test_example_is_fresh_synthetic_json_and_does_not_touch_optional_package(monkeypatch):
    def forbidden(distribution):
        raise AssertionError("example must not query the optional package")

    monkeypatch.setattr(importlib.metadata, "version", forbidden)
    first = engine_radonpy.example()
    second = engine_radonpy.example()
    assert first == {"psmiles": "*CC*", "degree": 3}
    assert first is not second
    first["degree"] = 4
    assert second == {"psmiles": "*CC*", "degree": 3}
    json.dumps(second, allow_nan=False)


def test_example_run_calls_engine_with_methyl_ends_and_returns_structure_only(monkeypatch, capsys):
    calls = []

    def fake(smiles, *, n, terminal):
        calls.append((smiles, n, terminal))
        print("synthetic RadonPy progress noise")
        return "CCCCCCCC"

    _ready(monkeypatch, fake)
    payload = engine_radonpy.example()
    original = copy.deepcopy(payload)
    result = engine_radonpy.run(payload)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert payload == original
    assert calls == [("*CC*", 3, "C")]

    expected = Chem.MolFromSmiles("CCCCCCCC")
    assert result["molar_mass_g_mol"] == pytest.approx(Descriptors.MolWt(expected))
    assert {key: value for key, value in result.items() if key != "molar_mass_g_mol"} == {
        "smiles": "CCCCCCCC",
        "formula": "C8H18",
        "degree": 3,
        "caps": "methyl",
        "source_repeat": "*CC*",
        "radonpy_version": "0.2.11",
        "rdkit_version": rdBase.rdkitVersion,
        "generated_structure_only": True,
    }
    assert set(result) == {
        "smiles",
        "formula",
        "molar_mass_g_mol",
        "degree",
        "caps",
        "source_repeat",
        "radonpy_version",
        "rdkit_version",
        "generated_structure_only",
    }
    assert type(result["molar_mass_g_mol"]) is float
    json.dumps(result, allow_nan=False)


def test_bracket_stars_are_accepted_and_normalized_for_the_engine(monkeypatch):
    calls = []

    def fake(smiles, *, n, terminal):
        calls.append((smiles, n, terminal))
        return "CCCC"

    _ready(monkeypatch, fake)
    result = engine_radonpy.run({"psmiles": "[*]C[*]", "degree": 2})
    assert calls == [("*C*", 2, "C")]
    assert result["smiles"] == "CCCC"
    assert result["formula"] == "C4H10"
    assert result["source_repeat"] == "*C*"
    assert result["degree"] == 2


def test_unsymmetric_repeat_requires_head_to_tail_graph(monkeypatch):
    calls = []

    def correct(smiles, *, n, terminal):
        calls.append((smiles, n, terminal))
        return "CC(C)OC(C)OC"

    _ready(monkeypatch, correct)
    result = engine_radonpy.run({"psmiles": "*C(C)O*", "degree": 2})
    assert len(calls) == 1 and calls[0][1:] == (2, "C")
    assert result["formula"] == "C6H14O2"
    assert result["degree"] == 2

    def wrong_orientation(smiles, *, n, terminal):
        return "CC(C)(O)C(C)OC"

    _ready(monkeypatch, wrong_orientation)
    problem = _assert_problem({"psmiles": "*C(C)O*", "degree": 2}, "invalid_result")
    assert "topology" in problem.detail["message"].lower()


@pytest.mark.parametrize(
    "bad_output",
    [
        None,
        "",
        123,
        "not-a-smiles",
        "CCCCCCC",
        "CC(C)CCCCC",
        "CCCCCCCC.C",
        " C" * 4,
    ],
)
def test_bad_engine_output_is_rejected_without_fallback(monkeypatch, bad_output):
    calls = []

    def fake(smiles, *, n, terminal):
        calls.append((smiles, n, terminal))
        return bad_output

    _ready(monkeypatch, fake)
    _assert_problem(engine_radonpy.example(), "invalid_result")
    assert len(calls) == 1


def test_engine_exception_is_rejected_without_fallback(monkeypatch):
    calls = []

    def fake(smiles, *, n, terminal):
        calls.append((smiles, n, terminal))
        raise RuntimeError("synthetic engine crash")

    _ready(monkeypatch, fake)
    _assert_problem(engine_radonpy.example(), "unavailable")
    assert len(calls) == 1


class _StrSubclass(str):
    pass


@pytest.mark.parametrize(
    ("versions", "code"),
    [
        ({}, "unavailable"),
        ({"radonpy-pypi": "0.2.10"}, "version_mismatch"),
        ({"radonpy-pypi": "0.2.11.post1"}, "version_mismatch"),
        ({"radonpy-pypi": ""}, "unavailable"),
        ({"radonpy-pypi": "   "}, "unavailable"),
        ({"radonpy-pypi": None}, "unavailable"),
        ({"radonpy-pypi": 123}, "unavailable"),
        ({"radonpy-pypi": _StrSubclass("0.2.11")}, "unavailable"),
        ({"radonpy": "1.0.0"}, "conflict"),
        ({"radonpy-pypi": "0.2.11", "radonpy": "0.2.11"}, "conflict"),
        ({"radonpy-pypi": "0.2.11", "radonpy": ""}, "unavailable"),
        ({"radonpy-pypi": "0.2.11", "radonpy": "   "}, "unavailable"),
        ({"radonpy-pypi": "0.2.11", "radonpy": None}, "unavailable"),
        ({"radonpy-pypi": "0.2.11", "radonpy": 123}, "unavailable"),
        ({"radonpy-pypi": "0.2.11", "radonpy": _StrSubclass("1.0.0")}, "unavailable"),
    ],
)
def test_dependency_gate_fails_closed_without_importing_or_calling(monkeypatch, versions, code):
    called = False

    def fail_if_called(smiles, *, n, terminal):
        nonlocal called
        called = True
        return "CCCCCCCC"

    _install_metadata(monkeypatch, versions)
    _install_poly(monkeypatch, fail_if_called)
    problem = _assert_problem(engine_radonpy.example(), code)
    assert not called
    assert "install" not in problem.detail["message"].lower()


@pytest.mark.parametrize("target", ["radonpy-pypi", "radonpy"])
@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, OSError, ValueError, ModuleNotFoundError],
)
def test_metadata_errors_fail_closed_with_safe_unavailable(monkeypatch, target, error_type):
    called = False

    def fail_if_called(smiles, *, n, terminal):
        nonlocal called
        called = True
        return "CCCCCCCC"

    def broken_version(distribution):
        if distribution == target:
            raise error_type("synthetic/secret/metadata-failure")
        if distribution == "radonpy-pypi":
            return "0.2.11"
        raise importlib.metadata.PackageNotFoundError(distribution)

    monkeypatch.setattr(importlib.metadata, "version", broken_version)
    _install_poly(monkeypatch, fail_if_called)
    problem = _assert_problem(engine_radonpy.example(), "unavailable")
    assert not called
    assert problem.detail["fields"] == ["engine"]
    message = problem.detail["message"].lower()
    assert "could not read metadata" in message
    assert "install" not in message
    assert "secret" not in message
    assert "metadata-failure" not in message


def test_failed_import_never_returns_stale_module(monkeypatch):
    called = False

    def stale_handler(smiles, *, n, terminal):
        nonlocal called
        called = True
        return "CCCCCCCC"

    _ready(monkeypatch, stale_handler)
    assert "radonpy.core.poly" in sys.modules
    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "radonpy" or name.startswith("radonpy."):
            raise ImportError("synthetic/secret/import-failure")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    problem = _assert_problem(engine_radonpy.example(), "unavailable")
    assert not called
    message = problem.detail["message"].lower()
    assert "install" not in message
    assert "secret" not in message
    assert "import-failure" not in message


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "payload",
        {"psmiles": "*CC*"},
        {"degree": 3},
        {"psmiles": "*CC*", "degree": 3, "extra": 1},
        {"psmiles": "*CC*", "degree": True},
        {"psmiles": "*CC*", "degree": False},
        {"psmiles": "*CC*", "degree": 1},
        {"psmiles": "*CC*", "degree": 33},
        {"psmiles": "*CC*", "degree": 2.0},
        {"psmiles": "*CC*", "degree": "3"},
        {"psmiles": 123, "degree": 3},
        {"psmiles": "", "degree": 3},
        {"psmiles": "*CC* ", "degree": 3},
        {"psmiles": "*CC*.C*", "degree": 3},
        {"psmiles": "CC", "degree": 3},
        {"psmiles": "**", "degree": 3},
        {"psmiles": "*C(*)C*", "degree": 3},
        {"psmiles": "*=C*", "degree": 3},
        {"psmiles": "*/C=C/*", "degree": 3},
        {"psmiles": "*C[C@H](F)*", "degree": 3},
        {"psmiles": "*C([H])C*", "degree": 3},
        {"psmiles": "*[H]C*", "degree": 3},
        {"psmiles": "*[13CH2]C*", "degree": 3},
        {"psmiles": "*[CH2:1]C*", "degree": 3},
        {"psmiles": "[*:1]CC[*:2]", "degree": 3},
        {"psmiles": "*[Si](C)(C)*", "degree": 3},
        {"psmiles": "*P*", "degree": 3},
        {"psmiles": "*C(B)*", "degree": 3},
        {"psmiles": "*[NH2+]C*", "degree": 3},
        {"psmiles": "*[CH]C*", "degree": 3},
        {"psmiles": "*[#6]C*", "degree": 3},
        {"psmiles": "*[R]C*", "degree": 3},
        {"psmiles": "*CC~*", "degree": 3},
        {"psmiles": "*" + "C" * 33 + "*", "degree": 2},
        {"psmiles": "*" + "C" * 8 + "*", "degree": 32},
    ],
)
def test_invalid_inputs_raise_problem_before_engine(monkeypatch, payload):
    called = False

    def fail_if_called(smiles, *, n, terminal):
        nonlocal called
        called = True
        return "CCCCCCCC"

    _ready(monkeypatch, fail_if_called)
    _assert_problem(payload, "invalid_input")
    assert not called


def test_degree_32_is_supported_and_total_heavy_atom_limit_is_enforced(monkeypatch):
    calls = []

    def fake(smiles, *, n, terminal):
        calls.append(n)
        return "C" * 66

    _ready(monkeypatch, fake)
    result = engine_radonpy.run({"psmiles": "*CC*", "degree": 32})
    assert calls == [32]
    assert result["degree"] == 32
    assert result["formula"] == "C66H134"
    assert result["smiles"] == "C" * 66

    too_heavy = {"psmiles": "*" + "C" * 8 + "*", "degree": 32}
    _assert_problem(too_heavy, "invalid_input")
    assert calls == [32]


def _installed_radonpy_version():
    try:
        importlib.metadata.version("radonpy")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        return None
    try:
        return importlib.metadata.version("radonpy-pypi")
    except importlib.metadata.PackageNotFoundError:
        return None


@pytest.mark.skipif(
    _installed_radonpy_version() != "0.2.11",
    reason="radonpy-pypi 0.2.11 absent or conflicting distribution present",
)
def test_real_radonpy_smoke():
    result = engine_radonpy.run(engine_radonpy.example())
    assert result["smiles"] == "CCCCCCCC"
    assert result["formula"] == "C8H18"
    assert result["molar_mass_g_mol"] == pytest.approx(
        Descriptors.MolWt(Chem.MolFromSmiles("CCCCCCCC"))
    )
    assert result["degree"] == 3
    assert result["caps"] == "methyl"
    assert result["source_repeat"] == "*CC*"
    assert result["radonpy_version"] == "0.2.11"
    assert result["rdkit_version"] == rdBase.rdkitVersion
    assert result["generated_structure_only"] is True
