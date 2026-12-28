# A local library of hypothetical vinyl repeats

With PolymerMCP and the optional `smipoly==1.1.2` distribution (including its
runtime dependencies) in the same Python 3.12 environment:

```python
from polymermcp.engine_smipoly import example, run

result = run(example())
assert result["evidence"] == "hypothetical"
assert len(result["products"]) == 2
assert [row["id"] for row in result["declined"]] == ["saturated"]
for product in result["products"]:
    print(product["psmiles"], [p["id"] for p in product["precursors"]])
```

The synthetic input has ethylene, two spellings of propene and one saturated
molecule. The propene repeat retains both source IDs. `example()` creates a
fresh request without loading SMiPoly. `run()` needs no project or network.

## Input and bounds

The only request field is `monomers`, a list of 1–16 objects with exactly
`id` and `smiles`. IDs are unique, case-sensitive ASCII strings matching
`[A-Za-z0-9][A-Za-z0-9_-]{0,31}`. Each SMILES is 1–128 ASCII characters and
at most 32 heavy atoms. Use one connected neutral molecule with ordinary
C, N, O, S, F, Cl or Br atoms. Use implicit hydrogens; limited bracket H
counts and local tetrahedral `@`/`@@` are supported. No names, mixtures,
charges, radicals, isotope or atom-map labels, attachment sites, directional
bond markers, query syntax or extended SMILES. The adapter rejects unsupported
notation rather than silently dropping labels or directions. There is no rule,
file, serialized input or procedure parameter.

Malformed or out-of-bounds requests raise `domain.Problem` (`invalid_input`)
before any optional import or generation. Within the accepted notation,
`terminal-vinyl-v1` requires exactly one nonaromatic C=C with a terminal CH₂
and two non-ring, three-connected alkene carbons (counting hydrogens).
Aromatic rings, carbonyls and nitriles may be present; other multiple bonds
are out of scope. Valid molecules outside the rule appear under `declined`
with a reason. A decline is **not** evidence that polymerization fails.

## Interpretation and checks

Each eligible row goes independently to SMiPoly's `smipoly.smip.funclib.ole_cru_gen`
with a fixed pattern. No pairing, combinations or arbitrary rules are evaluated.
The single-site guard bounds the upstream iteration: after one application
there is no eligible double bond left. RDKit checks the returned molecule and
all returned SMILES against an independent graph edit: retain all atoms and
side groups, change only the selected double bond to single and add one
single-bonded terminal `*` to each of its two carbons. Equivalent symmetric
matches yield one product. A missing or broken engine (`unavailable`), wrong
version (`version_mismatch`) or inconsistent output (`invalid_result`) fails
the request; the check graph is never a substitute generator.

Products are sorted by canonical isomeric `psmiles`. Only exact normalized
repeat graphs merge; no cutting, reversing labels, tautomer matching or
stereo erasure. Each carries a [local unit ID](identity.md) and every
precursor's original ID, original SMILES, monomer ID and rule. Links and
declines are sorted by source ID. A single-unit mole fraction of 1
(dimensionless) is used solely for repeat registration. Unlabeled ethylene
ends are symmetric; for substituted repeats orientation remains unassigned.
SMILES traversal does not assign chain direction. `stereo: unknown` retains
local stereo without predicting tacticity.

Keep the reported SMiPoly and RDKit versions and limits for replay. Counts
are numbers of molecules, atoms, characters or distinct repeats, not yields.
At most 16 distinct products are returned. These are structural hypotheses,
not measurements, synthesis recommendations, chain sequences or evidence of
feasibility, composition or material properties.
