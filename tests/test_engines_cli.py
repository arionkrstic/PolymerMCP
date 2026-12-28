"""Exercise the project-free engine registry and CLI using isolated test doubles."""

import importlib
import importlib.metadata
import importlib.util
import json
import sys
import types
from typing import Any

import pytest

from polymermcp import engines
from polymermcp.cli import main, parser
from polymermcp.domain import Problem

ENGINE_NAMES = {"polykin", "baybe", "radonpy", "iupac", "smipoly", "polyomics", "consensus"}


def _install_metadata(monkeypatch, versions: dict[str, Any]):
    def fake_version(dist: str) -> Any:
        norm = dist.lower().replace("_", "-")
        for key, value in versions.items():
            if key.lower().replace("_", "-") == norm:
                if isinstance(value, BaseException):
                    raise value
                return value
        raise importlib.metadata.PackageNotFoundError(dist)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)


def _install_adapter(
    monkeypatch,
    name: str,
    *,
    example_fn=None,
    run_fn=None,
    omit_example: bool = False,
    omit_run: bool = False,
):
    module: Any = types.ModuleType(f"polymermcp.engine_{name}")
    if not omit_example:
        module.example = example_fn or (lambda: {"engine_input": name, "x": 0.5})
    if not omit_run:
        module.run = run_fn or (lambda payload: {"echo": payload, "value": 1.25})
    monkeypatch.setitem(sys.modules, f"polymermcp.engine_{name}", module)
    return module


def _invoke(monkeypatch, capsys, *args, code=0, json_mode=True, human=False):
    argv = ["polymermcp", *map(str, args)]
    if human:
        argv.append("--human")
    elif json_mode:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)
    rc = main()
    out, err = capsys.readouterr()
    assert rc == code, f"rc={rc} out={out!r} err={err!r}"
    if code == 0:
        assert err == ""
        return out
    if json_mode:
        assert out == ""
        detail = json.loads(err)
        assert set(detail) == {"code", "message", "fields", "retryable"}
        return detail
    return err


def test_catalog_allowlist_metadata_and_no_optional_imports(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_metadata(
        monkeypatch,
        {
            "polykin": "0.8.0",
            "baybe": "0.15.0",
            "radonpy-pypi": "0.2.11",
            "radonpy": "1.0.0",
        },
    )
    imported: list[str] = []
    real_import = importlib.import_module

    def spy_import(name, package=None):
        imported.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", spy_import)
    for name in ENGINE_NAMES:
        _install_adapter(monkeypatch, name)

    data = json.loads(_invoke(monkeypatch, capsys, "engines"))
    assert not list(tmp_path.iterdir())
    assert imported == []
    assert data["project_required"] is False
    assert set(data["engines"]) == ENGINE_NAMES
    smipoly = data["engines"]["smipoly"]
    assert smipoly["requirement"] == "smipoly==1.1.2"
    assert smipoly["status"] == "missing"
    assert smipoly["next_command"] == "polymermcp engines smipoly --example"
    for name in ("polyomics", "consensus"):
        entry = data["engines"][name]
        assert entry["builtin"] is True
        assert entry["status"] == "ready"
        assert entry["verified"] is False
        assert entry["next_command"] == f"polymermcp engines {name} --demo"

    polykin = data["engines"]["polykin"]
    assert polykin["requirement"] == "polykin==0.8.0"
    assert polykin["installed_version"] == "0.8.0"
    assert polykin["status"] == "ready"
    assert polykin["available"] is True
    assert polykin["verified"] is False
    assert polykin["next_command"] == "polymermcp engines polykin --demo"
    assert "drift" in polykin["task"].lower()

    baybe = data["engines"]["baybe"]
    assert baybe["requirement"] == "baybe==0.16.0"
    assert baybe["installed_version"] == "0.15.0"
    assert baybe["status"] == "wrong_version"
    assert baybe["available"] is False
    assert baybe["next_command"] == "polymermcp engines baybe --example"
    assert "review" in baybe["task"].lower()

    radonpy = data["engines"]["radonpy"]
    assert radonpy["requirement"] == "radonpy-pypi==0.2.11"
    assert radonpy["status"] == "conflict"
    assert radonpy["available"] is False
    assert radonpy["conflicts"] == [{"distribution": "radonpy", "version": "1.0.0"}]
    assert "methyl-capped" in radonpy["task"].lower()
    assert "md" in radonpy["task"].lower()

    iupac = data["engines"]["iupac"]
    assert iupac["builtin"] is True
    assert iupac["status"] == "ready"
    assert iupac["available"] is True
    assert iupac["verified"] is False
    assert "cc0 v15" in iupac["task"].lower()
    assert "contour" in iupac["task"].lower()
    assert "compare cumulative predictions at supplied reactivity ratios" in iupac["task"].lower()

    text = _invoke(monkeypatch, capsys, "engines", human=True)
    assert "polykin" in text and "polykin==0.8.0" in text
    assert "baybe" in text and "0.15.0" in text and "baybe==0.16.0" in text
    assert "radonpy" in text and "radonpy==1.0.0" in text
    assert "iupac" in text and "built-in" in text
    assert "smipoly==1.1.2" in text
    assert "polymermcp engines polyomics --demo" in text
    assert "polymermcp engines consensus --demo" in text
    assert "compare cumulative predictions at supplied reactivity ratios" in text.lower()
    assert "polymermcp engines polykin --demo" in text
    assert "polymermcp engines baybe --example" in text
    assert "|" not in text and "·" not in text
    assert "metadata unverified" in text
    assert "ready" not in text.lower()


def test_engines_help_lists_the_allowlist(capsys):
    with pytest.raises(SystemExit) as exc:
        parser().parse_args(["engines", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert all(name in help_text for name in ENGINE_NAMES)


def test_catalog_missing_adapter_and_blocked_module(monkeypatch):
    _install_metadata(monkeypatch, {"polykin": "0.8.0"})
    monkeypatch.setitem(sys.modules, "polymermcp.engine_polykin", None)
    monkeypatch.delitem(sys.modules, "polymermcp.engine_baybe", raising=False)
    monkeypatch.delitem(sys.modules, "polymermcp.engine_radonpy", raising=False)
    monkeypatch.delitem(sys.modules, "polymermcp.engine_iupac", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    data = engines.catalog()
    polykin = data["engines"]["polykin"]
    assert polykin["dependency_status"] == "installed"
    assert polykin["adapter_available"] is False
    assert polykin["status"] == "adapter_missing"
    assert polykin["available"] is False
    assert polykin["next_command"] is None

    baybe = data["engines"]["baybe"]
    assert baybe["status"] == "missing"
    assert baybe["installed_version"] is None
    assert baybe["next_command"] is None


def test_example_works_when_optional_package_missing_and_clones(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_metadata(monkeypatch, {})
    shared = {"x": [1, 2], "label": "sample"}
    calls: list[str] = []

    def make_example():
        calls.append("polykin")
        return shared

    _install_adapter(monkeypatch, "polykin", example_fn=make_example)
    sample = engines.example("polykin")
    sample["x"].append(3)
    assert shared["x"] == [1, 2]
    assert calls == ["polykin"]

    raw_json = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--example"))
    assert raw_json == shared
    raw_human = json.loads(
        _invoke(monkeypatch, capsys, "engines", "polykin", "--example", human=True)
    )
    assert raw_human == shared
    assert not list(tmp_path.iterdir())


def test_lazy_load_missing_adapter_and_invalid_adapter_contract(monkeypatch):
    _install_metadata(monkeypatch, {"polykin": "0.8.0", "baybe": "0.16.0"})
    monkeypatch.setitem(sys.modules, "polymermcp.engine_polykin", None)
    with pytest.raises(Problem) as missing:
        engines.example("polykin")
    assert missing.value.detail["code"] == "unavailable"

    def bad_import(name, package=None):
        if name == "polymermcp.engine_baybe":
            raise ModuleNotFoundError("No module named 'baybe'", name="baybe")
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.delitem(sys.modules, "polymermcp.engine_baybe", raising=False)
    monkeypatch.setattr(importlib, "import_module", bad_import)
    with pytest.raises(Problem) as dep_err:
        engines.example("baybe")
    assert dep_err.value.detail["code"] == "unavailable"
    assert "dependency" in dep_err.value.detail["message"].lower()

    _install_adapter(monkeypatch, "iupac", omit_run=True)
    with pytest.raises(Problem) as no_run:
        engines.run("iupac", {"a": 1})
    assert no_run.value.detail["code"] == "unavailable"

    _install_adapter(monkeypatch, "iupac", example_fn=lambda: [1, 2])
    with pytest.raises(Problem) as bad_ex:
        engines.example("iupac")
    assert bad_ex.value.detail["code"] == "invalid_result"

    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: {"bad": float("nan")})
    with pytest.raises(Problem) as bad_res:
        engines.run("iupac", {"a": 1})
    assert bad_res.value.detail["code"] == "invalid_result"

    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: {1: "bad_key"})
    with pytest.raises(Problem) as bad_key:
        engines.run("iupac", {"a": 1})
    assert bad_key.value.detail["code"] == "invalid_result"


def test_demo_marks_synthetic_and_input_preserves_full_result(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_metadata(monkeypatch, {"polykin": "0.8.0"})
    calls: list[dict[str, Any]] = []

    def fake_run(payload):
        calls.append(payload)
        return {
            "evidence": "measured",
            "synthetic": False,
            "nested": payload,
            "blob": "x" * 100,
        }

    _install_adapter(
        monkeypatch,
        "polykin",
        example_fn=lambda: {"r1": 0.5, "r2": 2.0},
        run_fn=fake_run,
    )

    demo_data = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--demo"))
    assert demo_data["engine"] == "polykin"
    assert demo_data["mode"] == "demo"
    assert demo_data["evidence"] == "synthetic"
    assert demo_data["synthetic"] is True
    assert demo_data["input"] == {"r1": 0.5, "r2": 2.0}
    assert demo_data["result"]["evidence"] == "measured"
    assert demo_data["result"]["synthetic"] is False
    assert demo_data["result"]["nested"] == {"r1": 0.5, "r2": 2.0}
    assert len(calls) == 1

    demo_human = _invoke(monkeypatch, capsys, "engines", "polykin", "--demo", human=True)
    assert "synthetic" in demo_human.lower()
    assert '"r1": 0.5' in demo_human
    assert len(calls) == 2

    # Raw --example output feeds straight into --input without running the engine.
    raw = _invoke(monkeypatch, capsys, "engines", "polykin", "--example")
    assert len(calls) == 2
    input_path = tmp_path / "in.json"
    input_path.write_text(raw, encoding="utf-8")
    run_data = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--input", input_path))
    assert run_data["engine"] == "polykin"
    assert run_data["mode"] == "input"
    assert run_data["result"]["nested"] == {"r1": 0.5, "r2": 2.0}
    assert "synthetic" not in run_data
    assert calls == [{"r1": 0.5, "r2": 2.0}] * 3

    # Outputs larger than 1 MiB must not be truncated or rejected.
    _install_adapter(monkeypatch, "polykin", run_fn=lambda _p: {"big": "a" * (1024 * 1024 + 64)})
    large = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--input", input_path))
    assert len(large["result"]["big"]) == 1024 * 1024 + 64


@pytest.mark.parametrize(
    ("versions", "expected_code"),
    [
        ({}, "unavailable"),
        ({"radonpy-pypi": "0.2.10"}, "version_mismatch"),
        ({"radonpy": "1.0.0"}, "conflict"),
        ({"radonpy-pypi": "0.2.11", "radonpy": "1.0.0"}, "conflict"),
    ],
)
def test_run_and_demo_reject_missing_wrong_or_conflicting_deps_before_load(
    monkeypatch, capsys, tmp_path, versions, expected_code
):
    _install_metadata(monkeypatch, versions)
    loaded = False

    def spy_import(name, package=None):
        nonlocal loaded
        if name == "polymermcp.engine_radonpy":
            loaded = True
        raise AssertionError(f"should not import {name}")

    monkeypatch.delitem(sys.modules, "polymermcp.engine_radonpy", raising=False)
    monkeypatch.setattr(importlib, "import_module", spy_import)

    detail = _invoke(monkeypatch, capsys, "engines", "radonpy", "--demo", code=2)
    assert detail["code"] == expected_code
    assert not loaded

    src = tmp_path / "payload.json"
    src.write_text('{"chain": 4}', encoding="utf-8")
    detail = _invoke(monkeypatch, capsys, "engines", "radonpy", "--input", src, code=2)
    assert detail["code"] == expected_code
    assert not loaded


@pytest.mark.parametrize(
    "args",
    [
        ("--example",),
        ("--demo",),
        ("--input", "missing.json"),
        ("polykin",),
        ("polykin", "--example", "--demo"),
        ("polykin", "--demo", "--input", "missing.json"),
        ("polykin", "--example", "--input", "missing.json"),
        ("unknown", "--example"),
        ("../polykin", "--example"),
        ("Polykin", "--example"),
    ],
)
def test_action_and_allowlist_errors(monkeypatch, capsys, args):
    detail = _invoke(monkeypatch, capsys, "engines", *args, code=2)
    assert detail["code"] == "invalid_input"


@pytest.fixture
def no_engine_calls(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input reached dependency checks or adapter loading")

    monkeypatch.setattr(engines, "_require_dependency", unexpected)
    monkeypatch.setattr(engines, "_load_adapter", unexpected)


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        (b"", "invalid_input"),
        (b"\xff\xfe", "invalid_input"),
        (b"\xef\xbb\xbf{}", "invalid_input"),
        (b'{"a": 1, "a": 2}', "invalid_input"),
        (b'{"outer": {"a": 1, "a": 2}}', "invalid_input"),
        (b'{"a": NaN}', "invalid_input"),
        (b'{"a": Infinity}', "invalid_input"),
        (b'{"a": -Infinity}', "invalid_input"),
        (b'{"a": 1e309}', "invalid_input"),
        (b"{} {}", "invalid_input"),
        (b"[]", "invalid_input"),
        (b"42", "invalid_input"),
        (b'"text"', "invalid_input"),
        (b"true", "invalid_input"),
        (b"null", "invalid_input"),
        (b"[" * 5000 + b"]" * 5000, "invalid_input"),
        (b'{"a":' * 5000 + b"1" + b"}" * 5000, "invalid_input"),
        (b'{"a":' + b"[" * 5000 + b"]" * 5000 + b"}", "invalid_input"),
        (rb'{"a":["\ud800"]}', "invalid_input"),
        (rb'{"a":{"\udfff":0}}', "invalid_input"),
        (b'{"a":"' + b"x" * (1024 * 1024) + b'"}', "too_large"),
    ],
)
def test_input_file_rejects_malformed_and_oversized_json(
    monkeypatch, capsys, tmp_path, no_engine_calls, raw, expected_code
):
    src = tmp_path / "bad.json"
    src.write_bytes(raw)
    detail = _invoke(monkeypatch, capsys, "engines", "polykin", "--input", src, code=2)
    assert detail["code"] == expected_code


def _nested_payload(kind, depth):
    # Count containers, including the root object, but not scalar leaves.
    value: Any = '"\\' + "[{" * 100 + "\U0001f9ea"
    for _ in range(depth - 1):
        value = {"x": value} if kind == "object" else [value]
    return {"root": value}


@pytest.mark.parametrize("kind", ["object", "array"])
def test_json_depth_boundary_round_trips(monkeypatch, capsys, tmp_path, kind):
    payload = _nested_payload(kind, 64)
    _install_metadata(monkeypatch, {"polykin": "0.8.0"})
    _install_adapter(monkeypatch, "polykin", example_fn=lambda: payload, run_fn=lambda p: p)
    assert engines.example("polykin") == payload
    assert engines.run("polykin", payload) == payload
    path = tmp_path / "boundary.json"
    path.write_bytes(json.dumps(payload).encode("ascii"))
    data = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--input", path))
    assert data["result"] == payload


@pytest.mark.parametrize("kind", ["object", "array"])
def test_excess_depth_rejected_before_decode_or_backend(
    monkeypatch, capsys, tmp_path, no_engine_calls, kind
):
    payload = _nested_payload(kind, 65)
    raw = json.dumps(payload)
    path = tmp_path / "deep.json"
    path.write_bytes(raw.encode("ascii"))
    loads = json.loads

    def guarded_loads(data, *args, **kwargs):
        assert data != raw, "over-depth input reached the recursive JSON decoder"
        return loads(data, *args, **kwargs)

    monkeypatch.setattr(engines.json, "loads", guarded_loads)
    detail = _invoke(monkeypatch, capsys, "engines", "polykin", "--input", path, code=2)
    assert detail["code"] == "invalid_input"
    with pytest.raises(Problem) as exc:
        engines.run("polykin", payload)
    assert exc.value.detail["code"] == "invalid_input"


def test_input_exact_1mib_and_missing_file(monkeypatch, capsys, tmp_path):
    _install_metadata(monkeypatch, {"polykin": "0.8.0"})
    _install_adapter(monkeypatch, "polykin", run_fn=lambda payload: {"n": len(payload["s"])})

    pad = 1024 * 1024 - len('{"s":""}')
    exact = tmp_path / "exact.json"
    exact.write_bytes(('{"s":"' + "a" * pad + '"}').encode("utf-8"))
    assert exact.stat().st_size == 1024 * 1024
    data = json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--input", exact))
    assert data["result"]["n"] == pad

    missing = tmp_path / "nope.json"
    detail = _invoke(monkeypatch, capsys, "engines", "polykin", "--input", missing, code=2)
    assert detail["code"] == "invalid_input"
    assert "init" not in detail["message"]


def test_python_input_byte_limit_counts_expanded_utf8(monkeypatch):
    shared = ["é" * 1024]
    payload = {"a": shared, "b": shared, "pad": ""}
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    payload["pad"] = "x" * (1024 * 1024 - size)

    def check_clone(clean):
        assert clean["a"] == clean["b"] == shared
        assert clean["a"] is not clean["b"] and clean["a"] is not shared
        return {"ok": True}

    _install_adapter(monkeypatch, "iupac", run_fn=check_clone)
    assert engines.run("iupac", payload) == {"ok": True}
    payload["pad"] += "x"
    with pytest.raises(Problem) as exc:
        engines.run("iupac", payload)
    assert exc.value.detail["code"] == "too_large"


def test_invalid_python_data_never_reaches_encoder_or_backend(monkeypatch, no_engine_calls):
    cycle = []
    cycle.append({"back": cycle})
    tree: Any = [0]
    for _ in range(20):
        tree = [tree, tree]

    def unexpected(*args, **kwargs):
        pytest.fail("Unbounded or malformed Python input reached json.dumps")

    monkeypatch.setattr(engines.json, "dumps", unexpected)
    for value in (cycle, tree, "\ud800", {"\udfff": 1}, float("inf"), float("nan")):
        with pytest.raises(Problem) as exc:
            engines.run("polykin", {"nested": [value]})
        assert exc.value.detail["code"] == "invalid_input"
    with pytest.raises(Problem) as exc:
        engines.run("polykin", {"shared": ["x" * 65536] * 64})
    assert exc.value.detail["code"] == "too_large"


def test_examples_and_results_reject_invalid_json_before_encoding(monkeypatch):
    cycle = []
    cycle.append(cycle)
    tree: Any = {}
    for _ in range(20):
        tree = {"a": tree, "b": tree}
    dumps = json.dumps

    def only_input(value, *args, **kwargs):
        assert value == {}, "invalid adapter data reached json.dumps"
        return dumps(value, *args, **kwargs)

    monkeypatch.setattr(engines.json, "dumps", only_input)
    for bad in (
        _nested_payload("array", 65),
        _nested_payload("object", 65),
        {"x": tree},
        {"x": cycle},
        {"x": [float("-inf")]},
        {"x": "\ud800"},
        {"\udfff": 1},
    ):
        _install_adapter(
            monkeypatch, "iupac", example_fn=lambda bad=bad: bad, run_fn=lambda _p, bad=bad: bad
        )
        with pytest.raises(Problem) as example_error:
            engines.example("iupac")
        assert example_error.value.detail["code"] == "invalid_result"
        with pytest.raises(Problem) as result_error:
            engines.run("iupac", {})
        assert result_error.value.detail["code"] == "invalid_result"


def test_run_validates_python_payload_and_help():
    cycle: dict[str, Any] = {}
    cycle["self"] = cycle
    bad_payloads: tuple[Any, ...] = ([], "x", {"a": float("nan")}, {1: "v"}, cycle)
    for bad in bad_payloads:
        with pytest.raises(Problem) as exc:
            engines.run("iupac", bad)
        assert exc.value.detail["code"] == "invalid_input"
    with pytest.raises(Problem) as exc:
        engines.run("invalid", {})
    assert exc.value.detail["code"] == "invalid_input"
    with pytest.raises(Problem) as exc:
        engines.example(123)  # type: ignore[arg-type]
    assert exc.value.detail["code"] == "invalid_input"

    top_help = parser().format_help()
    assert top_help.count("engines") == 1


@pytest.mark.parametrize(
    ("versions", "affected", "broken_dist", "forbidden"),
    [
        (
            {
                "polykin": ValueError("secret /private/metadata/value"),
                "baybe": "0.16.0",
                "radonpy-pypi": "0.2.11",
            },
            "polykin",
            "polykin",
            "secret",
        ),
        (
            {
                "polykin": OSError("secret /private/metadata/path"),
                "baybe": "0.16.0",
                "radonpy-pypi": "0.2.11",
            },
            "polykin",
            "polykin",
            "secret",
        ),
        (
            {"polykin": "", "baybe": "0.16.0", "radonpy-pypi": "0.2.11"},
            "polykin",
            "polykin",
            "Traceback",
        ),
        (
            {"polykin": "   ", "baybe": "0.16.0", "radonpy-pypi": "0.2.11"},
            "polykin",
            "polykin",
            "Traceback",
        ),
        (
            {"polykin": None, "baybe": "0.16.0", "radonpy-pypi": "0.2.11"},
            "polykin",
            "polykin",
            "None",
        ),
        (
            {"polykin": 123, "baybe": "0.16.0", "radonpy-pypi": "0.2.11"},
            "polykin",
            "polykin",
            "123",
        ),
        (
            {
                "polykin": "0.8.0",
                "baybe": "0.16.0",
                "radonpy-pypi": "0.2.11",
                "radonpy": OSError("secret /radonpy/metadata"),
            },
            "radonpy",
            "radonpy",
            "secret",
        ),
        (
            {
                "polykin": "0.8.0",
                "baybe": "0.16.0",
                "radonpy-pypi": "0.2.11",
                "radonpy": "",
            },
            "radonpy",
            "radonpy",
            "Traceback",
        ),
        (
            {
                "polykin": "0.8.0",
                "baybe": "0.16.0",
                "radonpy-pypi": "0.2.11",
                "radonpy": 999,
            },
            "radonpy",
            "radonpy",
            "999",
        ),
    ],
)
def test_metadata_errors_affect_only_affected_engines_and_fail_closed(
    monkeypatch, capsys, tmp_path, versions, affected, broken_dist, forbidden
):
    _install_metadata(monkeypatch, {"smipoly": "1.1.2", **versions})
    loaded = False

    def spy_import(name, package=None):
        nonlocal loaded
        if name == f"polymermcp.engine_{affected}":
            loaded = True
        raise AssertionError(f"should not import {name}")

    monkeypatch.delitem(sys.modules, f"polymermcp.engine_{affected}", raising=False)
    monkeypatch.setattr(importlib, "import_module", spy_import)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    for other in ENGINE_NAMES - {affected}:
        _install_adapter(monkeypatch, other)

    data = json.loads(_invoke(monkeypatch, capsys, "engines"))
    entry = data["engines"][affected]
    assert entry["status"] == "metadata_error"
    assert entry["dependency_status"] == "metadata_error"
    assert entry["available"] is False
    assert entry["verification"] == "none"
    assert broken_dist in entry["metadata_errors"]
    assert forbidden not in json.dumps(entry)
    for other in ENGINE_NAMES - {affected}:
        assert data["engines"][other]["status"] == "ready"
        assert data["engines"][other]["available"] is True

    text = _invoke(monkeypatch, capsys, "engines", human=True)
    assert f"metadata problem for {broken_dist}" in text
    assert forbidden not in text
    assert "ready" not in text.lower()
    assert "|" not in text and "·" not in text

    demo_err = _invoke(monkeypatch, capsys, "engines", affected, "--demo", code=2)
    assert demo_err["code"] == "unavailable"
    assert broken_dist in demo_err["message"]
    assert forbidden not in demo_err["message"]
    assert not loaded

    src = tmp_path / "payload.json"
    src.write_text('{"chain": 4}', encoding="utf-8")
    input_err = _invoke(monkeypatch, capsys, "engines", affected, "--input", src, code=2)
    assert input_err["code"] == "unavailable"
    assert broken_dist in input_err["message"]
    assert forbidden not in input_err["message"]
    assert not loaded


def test_tuples_rejected_before_json_serialization(monkeypatch):
    _install_adapter(
        monkeypatch,
        "iupac",
        example_fn=lambda: {"pair": (1, 2)},
        run_fn=lambda _p: {"nested": [{"pair": (1, 2)}]},
    )

    real_dumps = engines.json.dumps
    seen: list[Any] = []

    def _has_tuple(value: Any) -> bool:
        if isinstance(value, tuple):
            return True
        if isinstance(value, dict):
            return any(_has_tuple(k) or _has_tuple(v) for k, v in value.items())
        if isinstance(value, list):
            return any(_has_tuple(item) for item in value)
        return False

    def spy_dumps(value, *args, **kwargs):
        seen.append(value)
        assert not _has_tuple(value), "tuple reached json.dumps before rejection"
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(engines.json, "dumps", spy_dumps)
    for bad in ({"a": (1, 2)}, {"nested": [{"k": ()}]}):
        with pytest.raises(Problem) as exc:
            engines.run("iupac", bad)
        assert exc.value.detail["code"] == "invalid_input"
    assert seen == []

    with pytest.raises(Problem) as ex_err:
        engines.example("iupac")
    assert ex_err.value.detail["code"] == "invalid_result"
    assert seen == []

    with pytest.raises(Problem) as res_err:
        engines.run("iupac", {"ok": 1})
    assert res_err.value.detail["code"] == "invalid_result"
    assert seen == [{"ok": 1}]

    # Non-cyclic shared containers remain valid JSON data.
    monkeypatch.setattr(engines.json, "dumps", real_dumps)
    _install_adapter(monkeypatch, "iupac", run_fn=lambda p: {"echo": p})
    shared = [1, 2]
    out = engines.run("iupac", {"a": shared, "b": shared})
    assert out == {"echo": {"a": [1, 2], "b": [1, 2]}}


def test_human_demo_summaries_and_json_preservation(monkeypatch, capsys, tmp_path):
    _install_metadata(
        monkeypatch,
        {"polykin": "0.8.0", "baybe": "0.16.0", "radonpy-pypi": "0.2.11"},
    )
    payload_path = tmp_path / "in.json"
    payload_path.write_text('{"x": 1}', encoding="utf-8")

    iupac_result = {
        "comparisons": {
            "0.001": {
                "step": 0.001,
                "max_abs_fraction_diff": 0.0007092605748408864,
                "agrees_fraction": False,
                "agrees_sse": False,
                "sse_rel_diff": 0.011235290056112452,
            },
            "0.00001": {
                "step": 0.00001,
                "max_abs_fraction_diff": 7.093326226725871e-06,
                "agrees_fraction": True,
                "agrees_sse": True,
                "sse_rel_diff": 0.00029418801380813044,
            },
        },
        "huge": "x" * 16000,
    }
    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: iupac_result)
    text = _invoke(monkeypatch, capsys, "engines", "iupac", "--demo", human=True)
    assert "synthetic" in text.lower()
    assert "Step 0.001\n  Composition: failed (max diff 0.000709261)\n  SSE: failed" in text
    assert "Step 0.00001\n  Composition: passed (max diff 7.09333e-06)\n  SSE: passed" in text
    assert "huge" not in text and "x" * 50 not in text
    assert "|" not in text and "·" not in text
    assert all(len(line) < 80 for line in text.splitlines())
    assert json.loads(_invoke(monkeypatch, capsys, "engines", "iupac", "--demo"))["result"] == (
        iupac_result
    )

    mixed_iupac = {
        "comparisons": {
            "0.0001": {
                "step": 0.0001,
                "max_abs_fraction_diff": 0.0001,
                "agrees_fraction": True,
                "agrees_sse": False,
            }
        }
    }
    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: mixed_iupac)
    mixed_text = _invoke(monkeypatch, capsys, "engines", "iupac", "--demo", human=True)
    assert "Step 0.0001\n  Composition: passed (max diff 0.0001)\n  SSE: failed" in mixed_text
    assert all(len(line) < 80 for line in mixed_text.splitlines())

    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: {"comparisons": {}})
    empty_fallback = _invoke(monkeypatch, capsys, "engines", "iupac", "--demo", human=True)
    assert '"comparisons": {}' in empty_fallback

    _install_adapter(monkeypatch, "iupac", run_fn=lambda _p: {"comparisons": []})
    list_fallback = _invoke(monkeypatch, capsys, "engines", "iupac", "--demo", human=True)
    assert '"comparisons": []' in list_fallback

    polykin_result = {
        "agrees": False,
        "max_abs_error": {
            "F1": 0.0042,
            "f1": 1e-8,
            "k": 2e-8,
            "a": 3e-8,
            "b": 4e-8,
            "c": 5e-8,
        },
        "tolerance": 1e-6,
        "curve": [0.1] * 200,
    }
    _install_adapter(monkeypatch, "polykin", run_fn=lambda _p: polykin_result)
    text = _invoke(monkeypatch, capsys, "engines", "polykin", "--demo", human=True)
    assert "synthetic" in text.lower()
    assert "disagreed" in text
    assert "1e-06" in text
    assert "F1: 0.0042 (above tolerance)" in text
    assert "and 1 more" in text
    assert "curve" not in text
    assert "|" not in text and "·" not in text
    assert all(len(line) <= 80 for line in text.splitlines())
    assert json.loads(_invoke(monkeypatch, capsys, "engines", "polykin", "--demo"))["result"] == (
        polykin_result
    )

    _install_adapter(
        monkeypatch,
        "polykin",
        run_fn=lambda _p: {"agrees": True, "max_abs_error": {"F1": 1e-8}, "tolerance": 1e-6},
    )
    input_text = _invoke(
        monkeypatch, capsys, "engines", "polykin", "--input", payload_path, human=True
    )
    assert "synthetic" not in input_text.lower()
    assert "agreed" in input_text

    baybe_result = {
        "candidate_id": "cand-04",
        "values": {"f0": 0.4, "T": 65.0},
        "units": {"f0": "mol/mol", "T": "C"},
        "cost": 12.5,
        "cost_unit": "USD",
        "review_only": True,
        "history": [1] * 500,
    }
    _install_adapter(monkeypatch, "baybe", run_fn=lambda _p: baybe_result)
    text = _invoke(monkeypatch, capsys, "engines", "baybe", "--demo", human=True)
    assert "synthetic" in text.lower()
    assert "cand-04" in text
    assert "0.4 mol/mol" in text and "65 C" in text
    assert "12.5 USD" in text
    assert "review only" in text.lower()
    assert "history" not in text
    assert "|" not in text and "·" not in text
    assert all(len(line) <= 80 for line in text.splitlines())
    assert json.loads(_invoke(monkeypatch, capsys, "engines", "baybe", "--demo"))["result"] == (
        baybe_result
    )

    _install_adapter(
        monkeypatch,
        "baybe",
        run_fn=lambda _p: {**baybe_result, "review_only": False},
    )
    non_review = _invoke(monkeypatch, capsys, "engines", "baybe", "--demo", human=True)
    assert '"review_only": false' in non_review

    radonpy_result = {
        "smiles": "CCCCCCCCCC",
        "formula": "C10H22",
        "molar_mass_g_mol": 142.28,
        "degree": 4,
        "caps": ["CH3", "CH3"],
        "coordinates": [[0.0, 0.0, 0.0]] * 500,
    }
    _install_adapter(monkeypatch, "radonpy", run_fn=lambda _p: radonpy_result)
    text = _invoke(monkeypatch, capsys, "engines", "radonpy", "--demo", human=True)
    assert "synthetic" in text.lower()
    assert "generated structure only" in text.lower()
    assert "no md" in text.lower()
    assert "C10H22" in text
    assert "142.28 g/mol" in text
    assert "Degree: 4" in text
    assert "Caps: CH3, CH3" in text
    assert "SMILES: CCCCCCCCCC" in text
    assert "coordinates" not in text
    assert "|" not in text and "·" not in text
    assert all(len(line) <= 80 for line in text.splitlines())
    assert json.loads(_invoke(monkeypatch, capsys, "engines", "radonpy", "--demo"))["result"] == (
        radonpy_result
    )

    _install_adapter(monkeypatch, "radonpy", run_fn=lambda _p: {**radonpy_result, "caps": "methyl"})
    assert "Caps: methyl" in _invoke(
        monkeypatch, capsys, "engines", "radonpy", "--demo", human=True
    )

    _install_adapter(
        monkeypatch,
        "radonpy",
        run_fn=lambda _p: {**radonpy_result, "caps": {"head": "CH3", "tail": "CH3"}},
    )
    assert "Caps: head: CH3, tail: CH3" in _invoke(
        monkeypatch, capsys, "engines", "radonpy", "--demo", human=True
    )
