"""Synthetic stereo declarations and hand-derived implicit-H equivalents."""

import pytest

from polymermcp.domain import Problem
from polymermcp.identity import monomer, register


def material(*smiles, stereo="unknown"):
    units = [{"psmiles": s, "mole_fraction": 1 / len(smiles)} for s in smiles]
    return register("linear_homo" if len(units) == 1 else "linear_statistical", units, stereo)


# The two inner H bonds can be drawn independently. Replacing the first H by
# the chain reverses its direction; the two outer ends distinguish ZE from EZ.
@pytest.mark.parametrize(
    "explicit,implicit",
    [
        ("*C/C=C(/[H])C(/[H])=C/O*", r"*C/C=C\C=C\O*"),  # ZE
        (r"*C/C=C(\[H])C(/[H])=C/O*", "*C/C=C/C=C/O*"),  # EE
        (r"*C/C=C(/[H])C(\[H])=C/O*", r"*C/C=C\C=C/O*"),  # ZZ
        (r"*C/C=C(\[H])C(\[H])=C/O*", r"*C/C=C/C=C\O*"),  # EZ
    ],
)
def test_independent_diene_directions_survive_h_removal(explicit, implicit):
    result = material(explicit, stereo="specified")
    expected = material(implicit, stereo="specified")
    for key in ("normalized_units", "unit_ids", "material_id"):
        assert result[key] == expected[key]
    assert result["attachments"][0][1]["atom_index"] == 9


def test_monomer_diene_directions_do_not_merge():
    ze = monomer("C/C=C(/[H])C(/[H])=C/O")
    assert ze["monomer_id"] != monomer("C/C=C/C=C/O")["monomer_id"]
    assert ze["monomer_id"] == monomer(r"C/C=C\C=C\O")["monomer_id"]


def test_mixed_diene_is_not_symmetric():
    mixed = "*C/C=C(/[H])C(/[H])=C/C*"
    ee = "*C/C=C/C=C/C*"
    with pytest.raises(Problem) as exc:
        material(mixed, "*CO*")
    assert exc.value.detail["code"] == "ambiguous_orientation"
    assert material(mixed)["material_id"] != material(ee)["material_id"]
    assert material(ee, "*CO*")["normalized_units"] == [ee, "*CO*"]


def test_map_stripping_preserves_diene_stereo():
    mixed = "*C/C=C(/[H:1])C(/[H:2])=C/C*"
    assert material(mixed, "*C/C=C/C=C/C*")["normalized_units"][0].count("[H:") == 2


def test_map_stripping_cannot_assign_the_middle_of_a_triene():
    partial = "[*:5]C/C=C(/[H:1])C=CC(/[H:2])=C/O[*:6]"
    full = r"[*:5]C\C=C/C=C\C=C\O[*:6]"
    assert len(set(material(partial, full)["unit_ids"])) == 2
    with pytest.raises(Problem) as exc:
        material(partial, "[*:5]C/C=C(/[H:3])C=C/C=C/O[*:6]")
    assert exc.value.detail["code"] == "duplicate_unit"


def test_map_stripping_drops_only_map_dependent_geometry():
    with pytest.raises(Problem) as exc:
        material("*C(C/C=C/[H:1])*", "*C(CC=C)*")
    assert exc.value.detail["code"] == "duplicate_unit"
    # Unlike a terminal CH2, an imine with N-H can carry geometry.
    imines = material("*C(C/C=N/[H])*", r"*C(C/C=N\[H])*")
    assert len(set(imines["unit_ids"])) == 2


@pytest.mark.parametrize(
    "smiles",
    [
        "*C(C/C=C/[H])*",  # implicit and explicit H are identical
        "*C(C/C=C(/C)C[H])*",  # equivalent methyl groups after H removal
        "*C/C=C(/[H])C=CC(/[H])=C/O*",  # shared directions would invent central E/Z
    ],
)
def test_no_spurious_or_lost_geometry(smiles):
    with pytest.raises(Problem) as exc:
        material(smiles)
    assert exc.value.detail["code"] == "invalid_stereo"
    assert exc.value.detail["fields"] == ["units[0].psmiles"]
    with pytest.raises(Problem, match="stereo"):
        monomer(smiles.strip("*"))


@pytest.mark.parametrize(
    "unassigned,left,right",
    [
        ("*C(C=C[2H])*", "*C(/C=C/[2H])*", r"*C(/C=C\[2H])*"),
        ("*C(C=C(C)[CH3:1])*", "*C(/C=C(/C)[CH3:1])*", r"*C(/C=C(\C)[CH3:1])*"),
        ("*C(C)([CH3:1])C*", "*[C@](C)([CH3:1])C*", "*[C@@](C)([CH3:1])C*"),
    ],
)
def test_specified_includes_isotope_and_map_distinctions(unassigned, left, right):
    assert len({material(s)["unit_ids"][0] for s in (unassigned, left, right)}) == 3
    for s in (left, right):
        assert material(s, stereo="specified")["unit_ids"] == material(s)["unit_ids"]
    with pytest.raises(Problem, match="stereo"):
        material(unassigned, stereo="specified")


@pytest.mark.parametrize("bad", ["*C-1CCCCC~1*", "*C-1CCCCC->1*", "*C/C=C/1CCCC~1*"])
def test_explicit_ring_opening_cannot_hide_unsupported_closing_bond(bad):
    with pytest.raises(Problem) as exc:
        material(bad)
    assert exc.value.detail["code"] == "unsupported_smiles"


def test_identity_revision():
    assert material("*CC*")["provenance"]["policy"] == "linear-v2"
