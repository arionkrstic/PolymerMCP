"""Small, local libraries of hypothetical vinyl repeats, not material predictions."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module, metadata

from rdkit import Chem, rdBase

from . import identity
from .domain import Problem

_VERSION = "1.1.2"
_RULE = "terminal-vinyl-v1"
_PATTERN = "[CX3H2:1]=[CX3:2]"
_MAX_ROWS = 16
_MAX_ATOMS = 32
_MAX_SMILES = 128
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
# Restrict bracket notation before parsing: no maps, isotopes, separate H or charges.
_NOTATION = re.compile(r"(?:Cl|Br|[CNOSFcnos0-9()=#%-]|\[(?:C@@?H?|CH[1-4]?|NH[12]?|OH|nH)\])+")


@dataclass(frozen=True)
class _Monomer:
    field: str
    id: str
    smiles: str
    monomer_id: str
    mol: Chem.Mol
    site: tuple[int, int] | None


def example() -> dict:
    """Return synthetic inputs including duplicate chemistry and a non-vinyl row."""
    return {
        "monomers": [
            {"id": "ethylene", "smiles": "C=C"},
            {"id": "p1", "smiles": "C=CC"},
            {"id": "p2", "smiles": "CC=C"},
            {"id": "saturated", "smiles": "CC"},
        ]
    }


def _site(mol: Chem.Mol) -> tuple[int, int] | None:
    # ole_cru_gen loops while a match remains. Allow just one C=C, no other
    # nonaromatic multiple bonds except carbonyls and nitriles, and no ring ends.
    alkenes = 0
    for bond in mol.GetBonds():
        kind = bond.GetBondType()
        if kind in (Chem.BondType.SINGLE, Chem.BondType.AROMATIC):
            continue
        elements = {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()}
        if kind == Chem.BondType.DOUBLE and elements == {"C"}:
            alkenes += 1
        elif kind == Chem.BondType.DOUBLE and elements == {"C", "O"}:
            continue
        elif kind != Chem.BondType.TRIPLE or elements != {"C", "N"}:
            return None
    if alkenes != 1:
        return None
    match = mol.GetSubstructMatch(Chem.MolFromSmarts(_PATTERN))
    if not match or any(mol.GetAtomWithIdx(i).IsInRing() for i in match):
        return None
    return match[0], match[1]


def _parse(smiles: str, field: str) -> tuple[str, Chem.Mol]:
    if (
        type(smiles) is not str
        or not 1 <= len(smiles) <= _MAX_SMILES
        or not _NOTATION.fullmatch(smiles)
    ):
        raise Problem("invalid_input", "Expected a short, plain organic SMILES", [field])
    try:
        source = identity.monomer(smiles)
        mol = Chem.MolFromSmiles(source["normalized_smiles"])
    except (ValueError, RuntimeError):
        raise Problem("invalid_input", "Invalid monomer SMILES", [field]) from None
    if mol is None or mol.GetNumAtoms() > _MAX_ATOMS:
        raise Problem("invalid_input", "Expected at most 32 heavy atoms", [field])
    if any(
        atom.GetSymbol() not in {"C", "N", "O", "S", "F", "Cl", "Br"}
        or atom.GetFormalCharge()
        or atom.GetIsotope()
        or atom.GetAtomMapNum()
        for atom in mol.GetAtoms()
    ):
        raise Problem("invalid_input", "Unsupported monomer atom", [field])
    return source["monomer_id"], mol


def _validate(payload: dict) -> list[_Monomer]:
    if type(payload) is not dict or payload.keys() - {"monomers"}:
        raise Problem("invalid_input", "Expected an object with only monomers", ["input"])
    rows = payload.get("monomers")
    if type(rows) is not list or not 1 <= len(rows) <= _MAX_ROWS:
        raise Problem("invalid_input", "Expected 1–16 monomers", ["monomers"])
    seen: set[str] = set()
    monomers = []
    for i, row in enumerate(rows):
        field = f"monomers[{i}]"
        if type(row) is not dict or row.keys() != {"id", "smiles"}:
            raise Problem("invalid_input", "Expected only id and smiles", [field])
        key = row["id"]
        if type(key) is not str or not _ID.fullmatch(key) or key in seen:
            raise Problem("invalid_input", "Expected a unique short ID", [f"{field}.id"])
        seen.add(key)
        smiles = row["smiles"]
        path = f"{field}.smiles"
        monomer_id, mol = _parse(smiles, path)
        monomers.append(_Monomer(path, key, smiles, monomer_id, mol, _site(mol)))
    return sorted(monomers, key=lambda m: m.id)


def _generator() -> Callable[[Chem.Mol, str], object]:
    try:
        installed = metadata.version("smipoly")
    except Exception as exc:
        raise Problem("unavailable", "Cannot verify smipoly==1.1.2", ["engine"]) from exc
    if installed != _VERSION:
        raise Problem("version_mismatch", "Requires smipoly==1.1.2", ["engine"])
    try:
        generate = import_module("smipoly.smip.funclib").ole_cru_gen
    except Exception as exc:
        raise Problem("unavailable", "Cannot import SMiPoly olefin generator", ["engine"]) from exc
    if not callable(generate):
        raise Problem("unavailable", "Missing SMiPoly olefin generator", ["engine"])
    return generate


def _expected(mol: Chem.Mol, site: tuple[int, int]) -> str:
    """Independent graph check only; this graph is never returned as a product."""
    graph = Chem.RWMol(mol)
    graph.GetBondBetweenAtoms(*site).SetBondType(Chem.BondType.SINGLE)
    for index in site:
        end = graph.AddAtom(Chem.Atom(0))
        graph.AddBond(index, end, Chem.BondType.SINGLE)
    Chem.SanitizeMol(graph)
    return Chem.MolToSmiles(graph, isomericSmiles=True)


def _checked_unit(raw: object, expected: str, field: str) -> dict:
    # The pinned function returns [first Mol, list of SMILES]. Only ethylene
    # can match in both directions, and both results must be the same graph.
    try:
        if type(raw) is not list or len(raw) != 2:
            raise ValueError
        mol, variants = raw
        if not isinstance(mol, Chem.Mol) or not 4 <= mol.GetNumAtoms() <= _MAX_ATOMS + 2:
            raise ValueError
        if type(variants) is not list or not 1 <= len(variants) <= 2:
            raise ValueError
        Chem.SanitizeMol(mol)
        if Chem.MolToSmiles(mol, isomericSmiles=True) != expected:
            raise ValueError
        for smiles in variants:
            if type(smiles) is not str or not 1 <= len(smiles) <= 256:
                raise ValueError
            unit = identity.register(
                "linear_homo", [{"psmiles": smiles, "mole_fraction": 1}], "unknown"
            )
            if unit["normalized_units"][0] != expected:
                raise ValueError
    except Exception as exc:
        raise Problem("invalid_result", "Invalid SMiPoly repeat graph", [field]) from exc
    return unit


def run(payload: dict) -> dict:
    """Generate at most one distinct hypothetical homorepeat per precursor."""
    monomers = _validate(payload)
    generate = _generator()
    products: dict[str, dict] = {}
    declined = []
    for row in monomers:
        link = {"id": row.id, "smiles": row.smiles, "monomer_id": row.monomer_id, "rule": _RULE}
        if row.site is None:
            declined.append({**link, "reason": "outside_simple_terminal_vinyl_scope"})
            continue
        try:
            expected = _expected(row.mol, row.site)
            raw = generate(Chem.Mol(row.mol), _PATTERN)
        except Exception as exc:
            raise Problem("unavailable", "SMiPoly generation failed", ["engine"]) from exc
        unit = _checked_unit(raw, expected, row.field)
        canonical = unit["normalized_units"][0]
        if canonical not in products:
            # With a terminal CH2, only ethylene has interchangeable ends.
            products[canonical] = {
                "psmiles": canonical,
                "unit_id": unit["unit_ids"][0],
                "orientation": "symmetric" if row.mol.GetNumAtoms() == 2 else "unassigned",
                "stereo": "unknown",
                "precursors": [],
            }
        products[canonical]["precursors"].append(link)
    return {
        "smipoly_version": _VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "evidence": "hypothetical",
        "limits": {
            "max_monomers": _MAX_ROWS,
            "max_smiles_characters": _MAX_SMILES,
            "max_heavy_atoms_per_monomer": _MAX_ATOMS,
            "max_products_per_monomer": 1,
        },
        "products": [products[key] for key in sorted(products)],
        "declined": declined,
    }
