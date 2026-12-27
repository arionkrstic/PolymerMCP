# Linear identity (`linear-v2`)

Version 2 preserves independent diene directions when explicit hydrogen atoms are removed. The change intentionally separates all new IDs from development-era `linear-v1` IDs. Retain original records; review stereochemistry and register again before linking a new ID. No automatic migration or merge is performed.

Registration computes a local identifier for a **declaration**, not proof that two
samples are the same polymer. The functions are pure catalog inputs: they do not
persist anything, infer reactions, or query a chemical registry.

```python
from polymermcp.identity import monomer, register

feed = monomer("C=C")
material = register(
    architecture="linear_statistical",
    units=[
        {"psmiles": "*CC*", "mole_fraction": 0.75},
        {"psmiles": "*CC(C)*", "mole_fraction": 0.25},
    ],
    stereo="unknown",
)
# Only these two fields go into poly_register's closed `result` schema.
result = {k: material[k] for k in ("material_id", "normalized_units")}
```

## Which entity?

- `monomer(smiles: str) -> dict` identifies **one molecule** without attachment
  sites. Returns `monomer_id` (`mon_`), `original_smiles`, `normalized_smiles` and
  `provenance`. Use the IDs of two distinct monomers in feed order for `domain.Pair`.
  An individual molecule is neither that ordered pair nor a repeat. For example,
  `C=C` is not `*CC*`; polymerization is not inferred by removing stars.
- A **connected repeat unit** (`unit_`) is a graph including both attachment sites,
  their locations, atom maps and local stereochemistry. Its ID does not depend on
  fractions or the material's stereo declaration. The same unit can occur in many
  materials. A repeat is not a capped fragment or an isolated feed molecule.
- `register(architecture: str, units: list[dict], stereo: str) -> dict` identifies a
  **material specification** (`mat_`). It returns `material_id`, `normalized_units`
  (canonical isomeric SMILES strings), `unit_ids`, `original_units` (copied inputs),
  `attachments`, `architecture`, `stereo` and `provenance`. Lists stay in caller
  order. Keep the extra keys as evidence outside the MCP `result`; the service owns
  request/run IDs and warnings. Each attachment list follows source atom order:
  `atom_index` and `neighbor_index` are zero-based RDKit indices **before** H removal,
  not offsets in the string or indices into canonical SMILES. `atom_map` is the
  dummy's positive map number or null; `bond_type` is `SINGLE`.
- A **batch** is a separate physical lot. For example, a batch with a known 75:25
  initial feed but unknown incorporated composition should retain its own batch ID,
  ordered monomer IDs, feed, conditions and source record. Leave composition and
  material link unknown. Do not register the feed ratio, a 50:50 guess, zero or
  `stereo="unknown"` as a substitute for missing composition. Link a later supported
  composition with its evidence and revision; keep separate lots separate.

## Identity and rejection rules

`linear_homo` takes one unit at exactly 1. `linear_statistical` takes two distinct
units, each strictly between 0 and 1, with absolute sum error at most `1e-12`.
Each object has exactly `psmiles` and `mole_fraction`. Fractions are finite JSON
numbers (Python `int`/`float`, not booleans), **incorporated molar** shares, not
percentages, mass fractions or conversion. No rounding, renormalizing, sorting or
merging: changing a share or exchanging rows even with their shares changes the
material ID. This is an ordered representation, not an inferred sequence model.

- Supply exactly two neutral, non-isotopic terminal `*` or `[*]` sites, single-bonded
  to non-hydrogen atoms. Both sites may share one neighbor. Internal rings and side
  groups are allowed. Missing sites, partial end maps, extra sites, disconnected
  fragments, networks, blocks and other architectures are rejected.
- Use either two unlabeled sites or two distinct mapped sites (`[*:n]`). All maps
  must be positive and unique **within each graph**. Even internal and hydrogen maps
  are identity-bearing. Maps are not renumbered. Traversal reversal is harmless:
  `[*:1]CO[*:2]` equals `[*:2]OC[*:1]`, not `[*:2]CO[*:1]`. Symmetric ends may be
  exchanged by graph symmetry. With no labels, `*CO*` and `*OC*` describe the same
  unoriented graph. Changing the cut or repeating the graph is not normalized away.
- For two asymmetric units, use the same pair of end labels to declare corresponding
  ends; do not rely on SMILES text direction. Symmetry is tested by marking each
  end in turn while retaining internal maps. A symmetric partner needs no relative
  direction. A separate map-stripped comparison rejects duplicate components that
  differ only in mapping, including stereo distinctions lost without the maps.
  This conservative guard does not supply any identifier or overwrite the inputs.
- `specified` requires assignment at every potential stereo element RDKit detects
  in each isolated repeat. `unknown` and `atactic` are different material-level
  assertions; neither deletes explicit local stereo nor invents assignments. An
  equivalent traversal may flip `@` to `@@`. Enantiomers, E/Z alternatives and
  unassigned graphs remain distinct. Use ordinary tetrahedral `@`/`@@` and complete
  double-bond directions. Dropped chiral tags and stray directional markers are
  errors. For instance, `*[C@H](F)*` needs distinct mapped ends to retain its tag.
  This is not tacticity measurement or a model of stereochemistry across a junction.

Both functions expect one sanitizable plain ASCII SMILES graph, 1–1024 characters
before and after normalization. No names, whitespace, CXSMILES, salts as separate
fragments, radicals, query/dative bonds or extended stereo notation. Use ordinary
element symbols, at most three isotope digits, single-digit H counts, at most two
charge digits and standard one- or two-digit ring labels. RDKit determines valence,
aromaticity and stereo perception. Ordinary explicit H may be removed; mapped and
isotopic H are retained. No tautomer, protonation, cyclic-shift, minimal-period or
end-group equivalence is attempted. Molecular weight, processing history, sequence
distribution and physical properties are not captured. Validation failures raise
`domain.Problem` with a code, message, field paths and `retryable=False`.

## Provenance and replay

`provenance` records `policy` and `rdkit_version`. Keep it with originals, normalized
graphs, attachment metadata and the run's source/revision evidence. IDs are the entity
prefix plus SHA-256 hex of compact UTF-8 JSON arrays: `[policy,"mon",canonical]`,
`[policy,"unit",canonical]` or `[policy,"mat",architecture,stereo,[[unit_id,fraction],…]]`.
Fractions serialize as Python floats (`1` and `1.0` agree). Raw traversal, source
indices, batch IDs and library version are not digest inputs. Replay with the same
locked RDKit and Python versions: canonicalization can change on upgrade. Compare
old and new results before migration; never silently replace historical IDs.

`tests/test_identity.py` contains hand-specified synthetic pairs and rejections, not
experimental validation. Pair expectations distinguish re-traversal from changed
connectivity, labels, isotopes, charge, cuts and stereo; no expected identity is
computed by an external registry.
