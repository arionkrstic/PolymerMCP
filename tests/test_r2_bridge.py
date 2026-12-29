"""Exercise the shipped adapters through the project-free CLI and Python registry."""

import importlib.metadata
import json
import sys
from types import SimpleNamespace

import pytest

from polymermcp import engines
from polymermcp.cli import main
from polymermcp.domain import Problem


@pytest.fixture
def cli(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    version = importlib.metadata.version

    def no_optional_metadata(name):
        if name in ("polykin", "smipoly"):
            pytest.fail(f"Unexpected dependency check: {name}")
        return version(name)

    monkeypatch.setattr(importlib.metadata, "version", no_optional_metadata)
    for name in ("polykin", "smipoly", "smipoly.smip.funclib", "polymermcp.engine_polykin"):
        monkeypatch.setitem(sys.modules, name, None)

    def invoke(engine, *args, human=False, error=None):
        flag = "--human" if human else "--json"
        monkeypatch.setattr(sys, "argv", ["polymermcp", "engines", engine, *map(str, args), flag])
        status = main()
        out, err = capsys.readouterr()
        if error:
            assert status == 2 and not out
            assert json.loads(err)["code"] == error
            return None
        assert status == 0 and not err, err
        return out if human else json.loads(out)

    return invoke


@pytest.mark.parametrize("name", ["consensus", "polyomics"])
def test_builtin_demo_and_example_round_trip_without_extras(cli, tmp_path, name):
    payload = cli(name, "--example")
    demo = cli(name, "--demo")
    assert demo["synthetic"] is True and demo["input"] == payload
    path = tmp_path / "example.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = demo["result"]
    assert cli(name, "--input", path) == {"engine": name, "mode": "input", "result": result}
    text = cli(name, "--input", path, human=True)
    assert "--json" in text and all(len(line) <= 80 for line in text.splitlines())
    assert "Synthetic demo" in cli(name, "--demo", human=True)
    if name == "consensus":
        assert result["polykin"] == {"status": "not_requested"}
        assert result["all_agree"] is False
        assert "numerical" in text.lower() and "PolyKin: not requested" in text
        assert "0.001" in text and "failed" in text
        assert "0.00001" in text and "passed" in text
        assert "review" in text.lower() and "experimental" in text.lower()
    else:
        assert result["evidence"] == "simulated" and result["screen_ready"] is True
        assert "simulated" in text.lower() and "synthetic" in text.lower()
        assert "300" in text and "330 K" in text and "4 independent groups" in text
        assert "subset_text" not in text


@pytest.mark.parametrize(
    ("version", "code"),
    [(None, "unavailable"), ("1.1.1", "version_mismatch"), ("", "unavailable")],
)
def test_optional_checks_never_fall_back(cli, tmp_path, monkeypatch, version, code):
    sample = cli("smipoly", "--example")
    assert sample["monomers"][0]["smiles"] == "C=C"
    consensus = cli("consensus", "--example")
    consensus["include_polykin"] = True
    consensus.pop("grid")
    consensus["rows"] = consensus["rows"][:1]
    path = tmp_path / "input.json"
    checks = []

    def installed(dist):
        checks.append(dist)
        if version is None:
            raise importlib.metadata.PackageNotFoundError(dist)
        return version

    monkeypatch.setattr(importlib.metadata, "version", installed)
    monkeypatch.setitem(sys.modules, "polymermcp.engine_smipoly", None)
    cli("smipoly", "--demo", error=code)
    path.write_text(json.dumps(sample), encoding="utf-8")
    cli("smipoly", "--input", path, error=code)
    path.write_text(json.dumps(consensus), encoding="utf-8")
    cli("consensus", "--input", path, error=code)
    assert checks == ["smipoly", "smipoly", "polykin"]


@pytest.mark.parametrize(
    "f0,conversion,errors",
    [
        (0.2, 0.9999999, [0.013]),
        (0.23456789012345678, 0.34567890123456789, [0.04, 0.013456789012345678]),
    ],
)
def test_consensus_human_identifies_winner(cli, tmp_path, f0, conversion, errors):
    payload = cli("consensus", "--example")
    payload["grid"] = [{"f0": f0, "X": conversion, "dF": sd} for sd in errors]
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    best = cli("consensus", "--input", path)["result"]["recommendations"][0]
    assert best["dF"] == min(errors)  # Candidates differ only in assumed uncertainty.
    text = cli("consensus", "--input", path, human=True)
    assert f"f0 = {f0}" in text and f"X = {conversion}" in text
    assert "assumed" in text.lower() and f"dF = {best['dF']}" in text
    assert text.count("dF = ") == 1
    assert all(len(line) <= 80 for line in text.splitlines())


def test_consensus_opt_in_reports_drift_separately(cli, monkeypatch, tmp_path):
    import numpy as np

    # At equal ratios of one, feed and incorporation both stay at 0.5.
    # Perturb only the optional instantaneous prediction to isolate this verdict.
    backend = SimpleNamespace(
        monomer_drift_binary=lambda **kw: np.full(len(kw["x"]), kw["f10"]),
        inst_copolymer_binary=lambda f1, r1, r2: f1 + 0.01,
    )
    monkeypatch.delitem(sys.modules, "polymermcp.engine_polykin")
    monkeypatch.setitem(sys.modules, "polykin.copolymerization", backend)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.8.0")
    payload = {
        "include_polykin": True,
        "r1": 1,
        "r2": 1,
        "weighting": "uniform",
        "rows": [{"f0": 0.5, "X": 0.1, "F": 0.5}],
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = cli("consensus", "--input", path)["result"]
    assert result["polykin"]["status"] == "compared"
    assert result["comparisons"]["polykin"]["agrees_fraction"] is True
    assert result["all_agree"] is False
    text = cli("consensus", "--input", path, human=True)
    assert "PolyKin drift: failed" in text and "PolyKin cumulative composition" in text
    assert "candidate" not in text and "Synthetic demo" not in text


def test_smipoly_real_adapter_with_only_optional_generator_stubbed(cli, monkeypatch, tmp_path):
    from rdkit import Chem

    def generate(mol, pattern):
        unit = {"C=C": "*CC*", "C=CC": "*CC(C)*"}[Chem.MolToSmiles(mol)]
        return [Chem.MolFromSmiles(unit), [unit]]

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.1.2")
    monkeypatch.setitem(sys.modules, "smipoly.smip.funclib", SimpleNamespace(ole_cru_gen=generate))
    demo = cli("smipoly", "--demo")
    result = demo["result"]
    assert result["evidence"] == "hypothetical"
    assert len(result["products"]) == 2 and len(result["declined"]) == 1
    text = cli("smipoly", "--demo", human=True)
    assert "Synthetic demo" in text and "hypothetical" in text.lower()
    assert "repeat units: 2" in text and "declined: 1" in text and "*CC*" in text
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"monomers": demo["input"]["monomers"][-1:]}), encoding="utf-8")
    text = cli("smipoly", "--input", path, human=True)
    assert "Synthetic demo" not in text and "repeat units: 0" in text and "declined: 1" in text


def test_shared_subtree_depth_is_checked_at_each_use(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Over-depth alias reached the encoder")

    shared = [[0]]
    nested = shared
    for _ in range(62):
        nested = [nested]
    monkeypatch.setattr(engines.json, "dumps", unexpected)
    with pytest.raises(Problem) as exc:
        engines.run("polykin", {"first": shared, "deeper": nested})
    assert exc.value.detail["code"] == "invalid_input"


def test_compact_bytes_include_key_and_string_escapes(monkeypatch):
    adapter = SimpleNamespace(run=lambda payload: {"ok": True})
    monkeypatch.setitem(sys.modules, "polymermcp.engine_iupac", adapter)
    payload = {'"\\é': ['\n\t\r\b\f\x00\x1f"\\🧪'], "pad": ""}
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    payload["pad"] = "x" * (1024 * 1024 - len(compact.encode("utf-8")))
    assert engines.run("iupac", payload) == {"ok": True}
    payload["pad"] += "x"
    with pytest.raises(Problem) as exc:
        engines.run("iupac", payload)
    assert exc.value.detail["code"] == "too_large"


def test_large_aliased_output_is_bounded_before_encoding(monkeypatch):
    chunk = ["x" * 65536]
    adapter = SimpleNamespace(example=lambda: {"data": [chunk] * 1024})
    monkeypatch.setitem(sys.modules, "polymermcp.engine_iupac", adapter)
    monkeypatch.setattr(
        engines.json, "dumps", lambda *a, **kw: pytest.fail("Encoded oversized data")
    )
    with pytest.raises(Problem) as exc:
        engines.example("iupac")
    assert exc.value.detail["code"] == "invalid_result"
