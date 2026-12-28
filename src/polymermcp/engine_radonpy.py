"""Finite methyl-capped chain generation through RadonPy 0.2.11.

This adapter generates a structure only. It does not run molecular dynamics and
does not make tacticity or property claims.
"""

import importlib.metadata
import io
import re
from contextlib import redirect_stderr, redirect_stdout

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors

from . import identity
from .domain import Problem

_RADONPY_DISTRIBUTION = "radonpy-pypi"
_RADONPY_VERSION = "0.2.11"
_CONFLICTING_DISTRIBUTION = "radonpy"
_ALLOWED_ELEMENTS = frozenset({"C", "N", "O", "S", "F", "Cl", "Br"})
_ALLOWED_BONDS = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)
_MAX_REPEAT_HEAVY_ATOMS = 32
_MAX_TOTAL_HEAVY_ATOMS = 256
_MIN_DEGREE = 2
_MAX_DEGREE = 32
_REQUEST_KEYS = frozenset({"psmiles", "degree"})
_BRACKET = re.compile(r"\[([^\]]*)\]")
_BRACKET_ATOM = re.compile(r"^(?:(?:\d+)?(?:C|N|O|S|F|Cl|Br|c|n|o|s|\*)(?:H\d*)?(?:[+-]+\d*)?)$")
_CAP = "methyl"


def example() -> dict:
    """Return a fresh synthetic finite-chain request payload."""
    return {"psmiles": "*CC*", "degree": 3}


def _validate_payload(payload: dict) -> tuple[str, int]:
    if type(payload) is not dict:
        raise Problem("invalid_input", "Expected a JSON object payload")
    keys = set(payload)
    extra = keys - _REQUEST_KEYS
    if extra:
        raise Problem("invalid_input", "Unexpected payload fields", sorted(map(str, extra)))
    missing = _REQUEST_KEYS - keys
    if missing:
        raise Problem("invalid_input", "Missing required payload fields", sorted(missing))
    smiles = payload["psmiles"]
    degree = payload["degree"]
    if type(smiles) is not str:
        raise Problem("invalid_input", "Expected a SMILES string", ["psmiles"])
    if type(degree) is not int or not _MIN_DEGREE <= degree <= _MAX_DEGREE:
        raise Problem("invalid_input", "Expected an integer degree from 2 to 32", ["degree"])
    return smiles, degree


def _parse_repeat(smiles: str) -> Chem.Mol:
    if (
        not 1 <= len(smiles) <= 1024
        or not smiles.isascii()
        or not smiles.isprintable()
        or " " in smiles
    ):
        raise Problem("invalid_input", "Expected one connected ASCII repeat SMILES", ["psmiles"])
    if "." in smiles:
        raise Problem("invalid_input", "Disconnected SMILES are not supported", ["psmiles"])
    if any(token in smiles for token in ("@", "/", "\\", "~", "->", "<-", "%(")):
        raise Problem("invalid_input", "Unsupported stereo or query notation", ["psmiles"])
    for content in _BRACKET.findall(smiles):
        if re.search(r"[:#?$;!&,~]", content):
            raise Problem("invalid_input", "Unsupported maps or query notation", ["psmiles"])
        if re.fullmatch(r"(?:\d+)?H(?:[+-]+\d*)?", content):
            raise Problem("invalid_input", "Explicit hydrogen is not supported", ["psmiles"])
        if not _BRACKET_ATOM.fullmatch(content):
            raise Problem("invalid_input", "Unsupported bracket atom notation", ["psmiles"])

    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    params.removeHs = False
    params.sanitize = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise Problem("invalid_input", "Invalid repeat SMILES", ["psmiles"])
    if len(Chem.GetMolFrags(mol)) != 1:
        raise Problem("invalid_input", "Expected one connected repeat", ["psmiles"])
    if Chem.SanitizeMol(mol, catchErrors=True):
        raise Problem("invalid_input", "Repeat SMILES failed sanitization", ["psmiles"])
    return mol


def _inspect_repeat(mol: Chem.Mol) -> tuple[list[int], int]:
    stars: list[Chem.Atom] = []
    heavy = 0
    for atom in mol.GetAtoms():
        if atom.HasQuery():
            raise Problem("invalid_input", "Query atoms are not supported", ["psmiles"])
        if atom.GetFormalCharge():
            raise Problem("invalid_input", "Charged repeats are not supported", ["psmiles"])
        if atom.GetAtomMapNum():
            raise Problem("invalid_input", "Atom maps are not supported", ["psmiles"])
        if atom.GetIsotope():
            raise Problem("invalid_input", "Isotopes are not supported", ["psmiles"])
        if atom.GetNumRadicalElectrons():
            raise Problem("invalid_input", "Radicals are not supported", ["psmiles"])
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            raise Problem("invalid_input", "Stereo is not supported", ["psmiles"])
        number = atom.GetAtomicNum()
        if number == 1:
            raise Problem("invalid_input", "Explicit hydrogen is not supported", ["psmiles"])
        if number == 0:
            if atom.GetSymbol() != "*":
                raise Problem("invalid_input", "Unsupported marker atom", ["psmiles"])
            stars.append(atom)
        elif atom.GetSymbol() not in _ALLOWED_ELEMENTS:
            raise Problem(
                "invalid_input",
                "Repeat elements are limited to C, N, O, S, F, Cl and Br",
                ["psmiles"],
            )
        else:
            heavy += 1
    if len(stars) != 2:
        raise Problem("invalid_input", "Expected exactly two terminal * atoms", ["psmiles"])

    for bond in mol.GetBonds():
        if (
            bond.HasQuery()
            or bond.GetBondType() not in _ALLOWED_BONDS
            or bond.GetStereo() != Chem.BondStereo.STEREONONE
            or bond.GetBondDir() != Chem.BondDir.NONE
        ):
            raise Problem("invalid_input", "Unsupported bond type or stereo", ["psmiles"])

    neighbors: list[int] = []
    for star in stars:
        if (
            star.GetDegree() != 1
            or star.GetFormalCharge()
            or star.GetIsotope()
            or star.GetAtomMapNum()
            or star.GetTotalNumHs()
        ):
            raise Problem(
                "invalid_input", "Expected plain terminal * attachment sites", ["psmiles"]
            )
        bond = star.GetBonds()[0]
        neighbor = star.GetNeighbors()[0]
        if bond.GetBondType() != Chem.BondType.SINGLE or neighbor.GetAtomicNum() <= 1:
            raise Problem(
                "invalid_input",
                "Use single bonds from each * to a supported heavy atom",
                ["psmiles"],
            )
        neighbors.append(neighbor.GetIdx())
    if heavy < 1:
        raise Problem("invalid_input", "Expected at least one repeat heavy atom", ["psmiles"])
    return neighbors, heavy


def _prepare_repeat(smiles: str) -> tuple[str, Chem.Mol, list[int], int]:
    original = _parse_repeat(smiles)
    _inspect_repeat(original)
    try:
        registration = identity.register(
            "linear_homo",
            [{"psmiles": smiles, "mole_fraction": 1}],
            "unknown",
        )
    except Problem as exc:
        raise Problem("invalid_input", exc.detail["message"], ["psmiles"]) from None
    normalized = registration["normalized_units"][0]
    mol = _parse_repeat(normalized)
    neighbors, heavy = _inspect_repeat(mol)
    return normalized, mol, neighbors, heavy


def _check_limits(heavy: int, degree: int) -> None:
    if not 1 <= heavy <= _MAX_REPEAT_HEAVY_ATOMS:
        raise Problem(
            "invalid_input", "At most 32 heavy atoms are supported per repeat", ["psmiles"]
        )
    if heavy * degree + 2 > _MAX_TOTAL_HEAVY_ATOMS:
        raise Problem(
            "invalid_input",
            "At most 256 heavy atoms including methyl caps are supported",
            ["degree"],
        )


def _copy_atom(atom: Chem.Atom) -> Chem.Atom:
    copied = Chem.Atom(atom.GetAtomicNum())
    copied.SetFormalCharge(atom.GetFormalCharge())
    copied.SetIsAromatic(atom.GetIsAromatic())
    copied.SetNumExplicitHs(atom.GetNumExplicitHs())
    copied.SetNoImplicit(atom.GetNoImplicit())
    copied.SetChiralTag(atom.GetChiralTag())
    return copied


def _expected_chain(mol: Chem.Mol, neighbors: list[int], degree: int) -> Chem.Mol:
    rw = Chem.RWMol()
    copies: list[tuple[int, int]] = []
    for _ in range(degree):
        mapping: dict[int, int] = {}
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                continue
            mapping[atom.GetIdx()] = rw.AddAtom(_copy_atom(atom))
        for bond in mol.GetBonds():
            begin = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            if begin in mapping and end in mapping:
                rw.AddBond(mapping[begin], mapping[end], bond.GetBondType())
                if bond.GetIsAromatic():
                    rw.GetBondBetweenAtoms(mapping[begin], mapping[end]).SetIsAromatic(True)
        copies.append((mapping[neighbors[0]], mapping[neighbors[1]]))
    for index in range(degree - 1):
        rw.AddBond(copies[index][1], copies[index + 1][0], Chem.BondType.SINGLE)
    for atom_index in (copies[0][0], copies[-1][1]):
        carbon = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(atom_index, carbon, Chem.BondType.SINGLE)
    chain = rw.GetMol()
    if Chem.SanitizeMol(chain, catchErrors=True):
        raise Problem("invalid_input", "Could not construct the expected chain", ["psmiles"])
    return chain


def _canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _validate_output(raw: object, expected: str) -> Chem.Mol:
    if type(raw) is not str:
        raise Problem("invalid_result", "RadonPy did not return a valid SMILES string")
    if not 1 <= len(raw) <= 1024 or not raw.isascii() or not raw.isprintable() or " " in raw:
        raise Problem("invalid_result", "RadonPy did not return a valid SMILES string")
    mol = Chem.MolFromSmiles(raw)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise Problem("invalid_result", "RadonPy returned an invalid or disconnected graph")
    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() <= 1
            or atom.GetSymbol() not in _ALLOWED_ELEMENTS
            or atom.GetFormalCharge()
            or atom.GetAtomMapNum()
            or atom.GetIsotope()
            or atom.GetNumRadicalElectrons()
            or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            or atom.HasQuery()
        ):
            raise Problem("invalid_result", "RadonPy output contains unsupported atom features")
    for bond in mol.GetBonds():
        if (
            bond.GetBondType() not in _ALLOWED_BONDS
            or bond.GetStereo() != Chem.BondStereo.STEREONONE
            or bond.GetBondDir() != Chem.BondDir.NONE
            or bond.HasQuery()
        ):
            raise Problem("invalid_result", "RadonPy output contains unsupported bond features")
    if _canonical(mol) != expected:
        raise Problem(
            "invalid_result",
            "RadonPy output topology does not match the requested repeat and degree",
        )
    return mol


def _distribution_version(name: str) -> str | None:
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        raise Problem(
            "unavailable",
            f"Could not read metadata for distribution {name}",
            ["engine"],
        ) from exc
    if type(version) is not str or not version.strip():
        raise Problem(
            "unavailable",
            f"Distribution {name} reported an invalid version",
            ["engine"],
        )
    return version


def _require_radonpy() -> str:
    conflict = _distribution_version(_CONFLICTING_DISTRIBUTION)
    if conflict is not None:
        raise Problem(
            "conflict",
            f"Conflicting distribution {_CONFLICTING_DISTRIBUTION}=={conflict} is present; "
            f"remove it before using {_RADONPY_DISTRIBUTION}=={_RADONPY_VERSION}",
            ["engine"],
        )
    installed = _distribution_version(_RADONPY_DISTRIBUTION)
    if installed is None:
        raise Problem(
            "unavailable",
            f"Required distribution {_RADONPY_DISTRIBUTION}=={_RADONPY_VERSION} is not available",
            ["engine"],
        )
    if type(installed) is not str or installed != _RADONPY_VERSION:
        raise Problem(
            "version_mismatch",
            f"Found {_RADONPY_DISTRIBUTION}=={installed}, "
            f"need {_RADONPY_DISTRIBUTION}=={_RADONPY_VERSION}",
            ["engine"],
        )
    return installed


def _load_poly():
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer), redirect_stderr(buffer):
            from radonpy.core import poly
    except Exception as exc:
        raise Problem("unavailable", "RadonPy 0.2.11 could not be imported") from exc
    return poly


def _generate(poly, smiles: str, degree: int) -> object:
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer), redirect_stderr(buffer):
            return poly.make_linearpolymer(smiles, n=degree, terminal="C")
    except Problem:
        raise
    except Exception as exc:
        raise Problem("unavailable", "RadonPy chain generation failed") from exc


def run(payload: dict) -> dict:
    """Generate one finite, head-to-tail, methyl-capped chain structure."""
    smiles, degree = _validate_payload(payload)
    source_repeat, repeat_mol, neighbors, heavy = _prepare_repeat(smiles)
    _check_limits(heavy, degree)
    expected_mol = _expected_chain(repeat_mol, neighbors, degree)
    expected = _canonical(expected_mol)
    radonpy_version = _require_radonpy()
    poly = _load_poly()
    raw = _generate(poly, source_repeat, degree)
    mol = _validate_output(raw, expected)
    return {
        "smiles": _canonical(mol),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "molar_mass_g_mol": float(Descriptors.MolWt(mol)),
        "degree": degree,
        "caps": _CAP,
        "source_repeat": source_repeat,
        "radonpy_version": radonpy_version,
        "rdkit_version": rdBase.rdkitVersion,
        "generated_structure_only": True,
    }
