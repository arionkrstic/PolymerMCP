"""Local, order-sensitive molecular and material identities; see docs/identity.md."""

import hashlib
import json
import math
import re

from rdkit import Chem, rdBase

from .domain import Problem

_POLICY = "linear-v2"
_BONDS = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)


def _provenance() -> dict:
    return {"policy": _POLICY, "rdkit_version": rdBase.rdkitVersion}


def _identifier(entity: str, *values: object) -> str:
    payload = json.dumps([_POLICY, entity, *values], separators=(",", ":"), allow_nan=False)
    return f"{entity}_" + hashlib.sha256(payload.encode()).hexdigest()


def _check_notation(smiles: str, field: str) -> None:
    if not isinstance(smiles, str) or not 1 <= len(smiles) <= 1024:
        raise Problem("invalid_smiles", "Expected 1–1024 SMILES characters", [field])
    if not smiles.isascii() or not smiles.isprintable() or " " in smiles or "." in smiles:
        raise Problem(
            "invalid_smiles", "Expected one connected SMILES without annotations", [field]
        )
    # RDKit can truncate large isotope, H-count and charge fields before sanitizing.
    for atom in re.findall(r"\[([^\]]*)\]", smiles):
        if re.search(r"^0|^\d{4}|#|H\d{2}|[+-]\d{3}|@(?:TH|AL|SP|TB|OH)", atom):
            raise Problem("unsupported_smiles", "Unsupported atom or stereo notation", [field])

    # RDKit can silently prefer the first bond in e.g. C=1CCCCC-1. Ignore
    # bracket contents (including maps) and allow ring numbers to be reused.
    backbone = re.sub(r"\[[^\]]*\]", "A", smiles)
    if any(token in backbone for token in ("~", "->", "<-")):
        raise Problem("unsupported_smiles", "Unsupported or ambiguous bond", [field])
    if "%(" in backbone:
        raise Problem("unsupported_smiles", "Use one- or two-digit ring labels", [field])
    opened = {}
    for bond, label in re.findall(r"([-:=#]?)(%\d\d|\d)", backbone):
        if label not in opened:
            opened[label] = bond
        else:
            first = opened.pop(label)
            if first and bond and first != bond:
                raise Problem("invalid_smiles", "Conflicting ring bond orders", [field])


def _parse(smiles: str, field: str) -> Chem.Mol:
    _check_notation(smiles, field)
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    params.removeHs = False  # capture source indices first; never strip mapped hydrogens
    params.sanitize = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise Problem("invalid_smiles", "Invalid or disconnected molecular graph", [field])
    # Sanitization can turn *:c into *-c. Check the input before that information is lost.
    for bond in mol.GetBonds():
        if bond.GetBondType() not in _BONDS or (
            bond.GetIsAromatic()
            and not (bond.GetBeginAtom().GetIsAromatic() and bond.GetEndAtom().GetIsAromatic())
        ):
            raise Problem("unsupported_smiles", "Unsupported or ambiguous bond", [field])
    if Chem.SanitizeMol(mol, catchErrors=True):
        raise Problem("invalid_smiles", "Molecular graph failed sanitization", [field])
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    maps = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.HasProp("molAtomMapNumber")]
    if 0 in maps or len(maps) != len(set(maps)):
        raise Problem(
            "invalid_map", "Atom maps must be positive and unique within a graph", [field]
        )
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise Problem("unsupported_smiles", "Radicals are not supported", [field])
    return mol


def _attachments(mol: Chem.Mol, field: str) -> list[dict]:
    ends = [a for a in mol.GetAtoms() if not a.GetAtomicNum()]
    if len(ends) != 2:
        raise Problem("invalid_attachments", "Expected two linear attachment sites", [field])
    if bool(ends[0].GetAtomMapNum()) != bool(ends[1].GetAtomMapNum()):
        raise Problem("invalid_attachments", "Map both attachment sites or neither", [field])
    result = []
    for atom in ends:
        if (
            atom.GetDegree() != 1
            or atom.GetFormalCharge()
            or atom.GetIsotope()
            or atom.GetTotalNumHs()
            or atom.GetNeighbors()[0].GetAtomicNum() <= 1
            or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE
        ):
            raise Problem("invalid_attachments", "Use terminal single-bonded * or [*:n]", [field])
        result.append(
            {
                "atom_index": atom.GetIdx(),
                "neighbor_index": atom.GetNeighbors()[0].GetIdx(),
                "atom_map": atom.GetAtomMapNum() or None,
                "bond_type": "SINGLE",
            }
        )
    return result


def _remove_hs(mol: Chem.Mol) -> Chem.Mol:
    params = Chem.RemoveHsParameters()
    params.removeMapped = False
    graph = Chem.RemoveHs(mol, params)
    if graph.GetNumAtoms() != mol.GetNumAtoms():
        # Two independently directed H bonds on a diene can collapse onto one
        # shared bond. Rebuild directions from the retained E/Z assignments,
        # without adding directions across intentionally unspecified alkenes.
        plain = [b for b in graph.GetBonds() if b.GetBondDir() == Chem.BondDir.NONE]
        Chem.SetDoubleBondNeighborDirections(graph)
        for bond in plain:
            bond.SetBondDir(Chem.BondDir.NONE)
        Chem.AssignStereochemistry(graph, cleanIt=True, force=True)
    return graph


def _assigned_double_bonds(mol: Chem.Mol) -> list[bool]:
    # H removal preserves the relative order of double bonds, not their indices.
    return [
        bond.GetStereo() != Chem.BondStereo.STEREONONE
        for bond in mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE
    ]


def _has_unassigned_stereo(graph: Chem.Mol) -> bool:
    # FindPotentialStereo alone misses some map-distinguished substituents
    # and alkenes with isotopic H. The bond probe marks its input in place.
    probe = Chem.Mol(graph)
    Chem.AssignStereochemistry(probe, force=True, flagPossibleStereoCenters=True)
    Chem.FindPotentialStereoBonds(probe)
    return (
        any(b.GetStereo() == Chem.BondStereo.STEREOANY for b in probe.GetBonds())
        or any(
            a.HasProp("_ChiralityPossible") and a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
            for a in probe.GetAtoms()
        )
        or any(
            item.specified != Chem.StereoSpecified.Specified
            for item in Chem.FindPotentialStereo(graph)
        )
    )


def _normalized(mol: Chem.Mol, smiles: str, field: str, stereo: str) -> tuple[Chem.Mol, str]:
    graph = _remove_hs(mol)
    canonical = Chem.MolToSmiles(graph, canonical=True, isomericSmiles=True)
    if len(canonical) > 1024:
        raise Problem("invalid_smiles", "Normalized SMILES exceeds 1024 characters", [field])

    # Sanitization can silently drop a tag at an achiral atom, or one-sided / and \.
    directions = [b for b in mol.GetBonds() if b.GetBondDir() != Chem.BondDir.NONE]
    if (
        len(re.findall("@@?", smiles)) != len(re.findall("@@?", canonical))
        or smiles.count("/") + smiles.count("\\") != len(directions)
        or _assigned_double_bonds(mol) != _assigned_double_bonds(graph)
        # RDKit can treat the explicit and implicit H in =C/[H] as distinct.
        or any(
            atom.GetAtomicNum() == 1
            and not (atom.GetIsotope() or atom.GetAtomMapNum() or atom.GetFormalCharge())
            and bond.GetOtherAtom(atom).GetTotalNumHs()
            for bond in directions
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
        )
        or any(
            not any(
                neighbor.GetStereo() != Chem.BondStereo.STEREONONE
                for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
                for neighbor in atom.GetBonds()
            )
            for bond in directions
        )
    ):
        raise Problem("invalid_stereo", "Invalid or incomplete stereo markers", [field])
    if stereo == "specified" and _has_unassigned_stereo(graph):
        raise Problem("invalid_stereo", "Unassigned stereo in a specified unit", [field])
    return graph, canonical


def _asymmetric(mol: Chem.Mol) -> bool:
    """Distinguish ends by marking one at a time, preserving all internal maps."""
    copy = Chem.Mol(mol)
    a, b = (atom for atom in copy.GetAtoms() if not atom.GetAtomicNum())
    a.SetAtomMapNum(0)
    b.SetAtomMapNum(0)
    a.SetIsotope(1)
    forward = Chem.MolToSmiles(copy)
    a.SetIsotope(0)
    b.SetIsotope(1)
    return forward != Chem.MolToSmiles(copy)


def _without_maps(mol: Chem.Mol) -> str:
    """Duplicate guard only: never use this graph to construct an identifier."""
    # Expand rather than remove H: map-only distinctions disappear, but
    # directions on separate H bonds never have to share a chain bond.
    copy = Chem.AddHs(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(copy, cleanIt=True, force=True)
    return Chem.MolToSmiles(copy)


def _check_pair(a: Chem.Mol, b: Chem.Mol) -> None:
    if _without_maps(a) == _without_maps(b):
        raise Problem("duplicate_unit", "Statistical units must differ beyond mapping", ["units"])
    if _asymmetric(a) and _asymmetric(b):
        labels = [{x.GetAtomMapNum() for x in m.GetAtoms() if not x.GetAtomicNum()} for m in (a, b)]
        if 0 in labels[0] or labels[0] != labels[1]:
            raise Problem(
                "ambiguous_orientation", "Use matching end maps for two asymmetric units", ["units"]
            )


def monomer(smiles: str) -> dict:
    """Identify one molecule, not a feed pair, connected repeat, or material."""
    mol = _parse(smiles, "smiles")
    if any(not a.GetAtomicNum() for a in mol.GetAtoms()):
        raise Problem("invalid_monomer", "Monomers cannot have attachment sites", ["smiles"])
    _, normalized = _normalized(mol, smiles, "smiles", "unknown")
    return {
        "monomer_id": _identifier("mon", normalized),
        "normalized_smiles": normalized,
        "original_smiles": smiles,
        "provenance": _provenance(),
    }


def register(architecture: str, units: list[dict], stereo: str) -> dict:
    """Register one linear declaration in caller order, retaining source evidence."""
    if architecture not in ("linear_homo", "linear_statistical"):
        raise Problem(
            "unsupported_architecture", "Expected a linear architecture", ["architecture"]
        )
    if stereo not in ("specified", "unknown", "atactic"):
        raise Problem("invalid_stereo", "Unknown stereo policy", ["stereo"])
    count = 1 if architecture == "linear_homo" else 2
    if not isinstance(units, list) or len(units) != count:
        raise Problem("invalid_units", f"Expected {count} unit(s) for {architecture}", ["units"])
    fractions = []
    for i, unit in enumerate(units):
        if not isinstance(unit, dict) or unit.keys() != {"psmiles", "mole_fraction"}:
            raise Problem("invalid_unit", "Expected psmiles and mole_fraction", [f"units[{i}]"])
        x = unit["mole_fraction"]
        if type(x) not in (int, float) or not 0 < x <= 1 or (count == 2 and x == 1):
            raise Problem(
                "invalid_fraction", "Invalid incorporated fraction", [f"units[{i}].mole_fraction"]
            )
        fractions.append(float(x))
    if (count == 1 and fractions[0] != 1) or abs(math.fsum(fractions) - 1) > 1e-12:
        raise Problem("invalid_fraction", "Incorporated fractions must sum to one", ["units"])

    graphs = []
    attachments = []
    normalized = []
    for i, unit in enumerate(units):
        field = f"units[{i}].psmiles"
        smiles = unit["psmiles"]
        mol = _parse(smiles, field)
        attachments.append(_attachments(mol, field))
        graph, canonical = _normalized(mol, smiles, field, stereo)
        normalized.append(canonical)
        graphs.append(graph)
    if count == 2:
        _check_pair(*graphs)
    unit_ids = [_identifier("unit", s) for s in normalized]
    return {
        "material_id": _identifier("mat", architecture, stereo, list(zip(unit_ids, fractions))),
        "normalized_units": normalized,
        "unit_ids": unit_ids,
        "original_units": [dict(u) for u in units],
        "attachments": attachments,
        "architecture": architecture,
        "stereo": stereo,
        "provenance": _provenance(),
    }
