"""Synthetic SMiPoly contract checks; only the final smoke needs the distribution."""

import copy
import json
from collections import Counter
from importlib import metadata
from types import SimpleNamespace

import pytest
from rdkit import Chem

from polymermcp import engine_smipoly as library
from polymermcp import identity
from polymermcp.domain import Problem


def _request(*smiles):
    return {"monomers": [{"id": f"m{i}", "smiles": s} for i, s in enumerate(smiles)]}


def _install(monkeypatch, generate):
    def version(name):
        assert name == "smipoly"
        return "1.1.2"

    def load(name):
        assert name == "smipoly.smip.funclib"
        return SimpleNamespace(ole_cru_gen=generate)

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(library, "import_module", load)


def _assert_problem(payload, code, field):
    with pytest.raises(Problem) as error:
        library.run(payload)
    detail = error.value.detail
    assert detail["code"] == code
    assert detail["fields"] == [field]
    assert detail["retryable"] is False


def test_example_fresh_and_offline(monkeypatch):
    def forbidden(name):
        pytest.fail(name)

    monkeypatch.setattr(metadata, "version", forbidden)
    monkeypatch.setattr(library, "import_module", forbidden)
    first = library.example()
    original = copy.deepcopy(first)
    first["monomers"][0]["id"] = "changed"
    assert library.example() == original
    json.dumps(original, allow_nan=False)


@pytest.mark.parametrize(
    "payload, field",
    [
        (None, "input"),
        ({}, "monomers"),
        ({**_request("C=C"), "path": "x"}, "input"),
        ({"monomers": ()}, "monomers"),
        (_request(), "monomers"),
        (_request(*(["C=C"] * 17)), "monomers"),
        ({"monomers": [True]}, "monomers[0]"),
        ({"monomers": [{"id": "a", "smiles": "C=C", "rule": "x"}]}, "monomers[0]"),
        ({"monomers": [{"id": "../x", "smiles": "C=C"}]}, "monomers[0].id"),
        ({"monomers": [{"id": "a" * 33, "smiles": "C=C"}]}, "monomers[0].id"),
        ({"monomers": [{"id": "a", "smiles": "C=C"}] * 2}, "monomers[1].id"),
    ],
)
def test_closed_bounded_request(monkeypatch, payload, field):
    monkeypatch.setattr(metadata, "version", lambda name: pytest.fail(name))
    _assert_problem(payload, "invalid_input", field)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        float("nan"),
        "",
        "C" * 129,
        "C=" + "C" * 32,
        "C=C name",
        "C=C |x|",
        "C=C.C",
        "C=C*",
        "C=[CH2:1]",
        "[13CH2]=C",
        "C=C[O-]",
        "C=C[CH2]",
        "C=C[SiH3]",
        "C=C/Cl",
        "C=C1",
        "C=C~C",
        "C=C(C)(C)C",
        "C=C\x00x",
    ],
)
def test_whole_batch_checked_before_optional_import(monkeypatch, bad):
    monkeypatch.setattr(metadata, "version", lambda name: pytest.fail(name))
    monkeypatch.setattr(library, "import_module", lambda name: pytest.fail(name))
    _assert_problem(_request("C=C", bad), "invalid_input", "monomers[1].smiles")


@pytest.mark.parametrize("installed", [None, "1.1.1", "1.1.2+local"])
def test_pin_before_import(monkeypatch, installed):
    def version(name):
        if installed is None:
            raise metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(library, "import_module", lambda name: pytest.fail(name))
    _assert_problem(_request("C=C"), "version_mismatch" if installed else "unavailable", "engine")


def test_broken_optional_installation(monkeypatch):
    def broken(*args):
        raise OSError("broken extension")

    _install(monkeypatch, broken)
    _assert_problem(_request("C=C"), "unavailable", "engine")
    monkeypatch.setattr(library, "import_module", broken)
    _assert_problem(_request("C=C"), "unavailable", "engine")
    monkeypatch.setattr(metadata, "version", broken)
    _assert_problem(_request("C=C"), "unavailable", "engine")


def test_declines_are_not_reacted(monkeypatch):
    _install(monkeypatch, lambda *args: pytest.fail("unsupported site reached SMiPoly"))
    payload = _request("CC", "CC=CC", "C1=CCCCC1", "C=CC=C", "C=C=C", "C=C=O", "C=CC#C")
    result = library.run(payload)
    assert result["products"] == []
    assert [row["id"] for row in result["declined"]] == [f"m{i}" for i in range(7)]
    assert all(row["reason"] for row in result["declined"])


def _check_example(result):
    assert result["smipoly_version"] == "1.1.2"
    assert result["rdkit_version"]
    assert result["evidence"] == "hypothetical"
    assert len(result["products"]) == 2
    assert [row["id"] for row in result["declined"]] == ["saturated"]
    by_size = {Chem.MolFromSmiles(p["psmiles"]).GetNumAtoms(): p for p in result["products"]}
    assert by_size[4]["orientation"] == "symmetric"
    assert by_size[5]["orientation"] == "unassigned"
    links = by_size[5]["precursors"]
    assert [(x["id"], x["smiles"]) for x in links] == [("p1", "C=CC"), ("p2", "CC=C")]
    assert all(x["rule"] == "terminal-vinyl-v1" for x in links)
    assert links[0]["monomer_id"] == links[1]["monomer_id"]
    for size, expected in [(4, "*CC*"), (5, "*CC(C)*")]:
        registered = identity.register(
            "linear_homo", [{"psmiles": expected, "mole_fraction": 1}], "unknown"
        )
        assert by_size[size]["unit_id"] == registered["unit_ids"][0]
    json.dumps(result, allow_nan=False)


def test_provenance_stable_under_permutation(monkeypatch):
    def generate(mol, rule):
        assert rule == "[CX3H2:1]=[CX3:2]"
        if mol.GetNumAtoms() == 2:
            return [Chem.MolFromSmiles("*CC*"), ["*CC*", "*CC*"]]
        return [Chem.MolFromSmiles("*CC(C)*"), ["*C(C)C*"]]

    _install(monkeypatch, generate)
    payload = library.example()
    original = copy.deepcopy(payload)
    result = library.run(payload)
    _check_example(result)
    assert payload == original
    payload["monomers"].reverse()
    assert library.run(payload) == result


def test_maximum_batch_retains_all_links(monkeypatch):
    repeat = "*CC(*)" + "C" * 30
    _install(monkeypatch, lambda *_: [Chem.MolFromSmiles(repeat), [repeat]])
    payload = _request(*(["C=" + "C" * 31] * 16))
    result = library.run(payload)
    assert len(result["products"]) == 1
    links = result["products"][0]["precursors"]
    assert [link["id"] for link in links] == sorted(row["id"] for row in payload["monomers"])


def test_distinct_side_chain_stereo_not_merged(monkeypatch):
    pairs = [(f"C=C[C{tag}H](F)Cl", f"*CC(*)[C{tag}H](F)Cl") for tag in ("@", "@@")]
    pairs.append(("C=CC(F)Cl", "*CC(*)C(F)Cl"))
    repeats = {Chem.CanonSmiles(s): p for s, p in pairs}

    def generate(mol, rule):
        repeat = repeats[Chem.MolToSmiles(mol)]
        return [Chem.MolFromSmiles(repeat), [repeat]]

    _install(monkeypatch, generate)
    products = library.run(_request(*(s for s, _ in pairs)))["products"]
    assert len({p["unit_id"] for p in products}) == 3


@pytest.mark.parametrize(
    "bad",
    ["*CCC*", "*C(*)CC", "*CC*", "*CC.C*", "C=CC", "[*:1]CC(C)[*:2]", "*CC(C)* name"],
)
def test_invalid_or_rewired_product_fails_closed(monkeypatch, bad):
    _install(monkeypatch, lambda *_: [Chem.MolFromSmiles(bad), [bad]])
    _assert_problem(_request("C=CC"), "invalid_result", "monomers[0].smiles")


@pytest.mark.parametrize("variants", [None, [], [float("nan")], ["*CC*", "*CCC*"], ["*CC*"] * 3])
def test_validate_all_backend_variants(monkeypatch, variants):
    _install(monkeypatch, lambda *_: [Chem.MolFromSmiles("*CC*"), variants])
    _assert_problem(_request("C=C"), "invalid_result", "monomers[0].smiles")


def test_backend_molecule_must_also_match(monkeypatch):
    _install(monkeypatch, lambda *_: [Chem.MolFromSmiles("*CCC*"), ["*CC(C)*"]])
    _assert_problem(_request("C=CC"), "invalid_result", "monomers[0].smiles")


def _inventory(mol):
    return Counter(a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms())


def test_real_optional_smoke_and_graph_oracle():
    try:
        installed = metadata.version("smipoly")
    except metadata.PackageNotFoundError:
        pytest.skip("optional smipoly not installed")
    if installed != "1.1.2":
        pytest.skip("requires smipoly==1.1.2")
    _check_example(library.run(library.example()))
    expected = {
        "C=Cc1ccccc1": "*CC(*)c1ccccc1",
        "C=C(C)C(=O)OC": "*CC(*)(C)C(=O)OC",
        "C=CC#N": "*CC(*)C#N",
    }
    result = library.run(_request(*expected))
    assert len(result["products"]) == len(expected)
    for product in result["products"]:
        source = product["precursors"][0]["smiles"]
        before = Chem.MolFromSmiles(source)
        after = Chem.MolFromSmiles(product["psmiles"])
        assert Chem.MolToSmiles(after) == Chem.CanonSmiles(expected[source])
        assert len(Chem.GetMolFrags(after)) == 1
        assert _inventory(after) == _inventory(before) + Counter({0: 2})
        ends = [a for a in after.GetAtoms() if a.GetAtomicNum() == 0]
        i, j = [a.GetNeighbors()[0].GetIdx() for a in ends]
        assert i != j and after.GetBondBetweenAtoms(i, j).GetBondType() == Chem.BondType.SINGLE
