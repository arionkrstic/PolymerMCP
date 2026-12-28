# Convert a binary composition

`polymermcp.composition_basis.convert` changes the **basis**, not the **role**, of one
measurement. It runs offline and returns a new record. It does not estimate incorporation
from a recipe, identify chemicals, edit CSVs or register materials.

```python
from polymermcp.composition_basis import convert

sample = {
    "version": "composition_basis_v1",
    "source_id": "demo_1",
    "evidence": "synthetic",
    "pair": {"m1_id": "A", "m2_id": "B"},
    "role": "feed",
    "basis": "mass",
    "fractions": [0.5, 0.5],
    "mass_kind": "monomer",
    "molar_mass_unit": "g/mol",
    "molar_masses": [50, 150],
}
result = convert(sample)
assert result["mole_fractions"] == [0.75, 0.25]
assert result["role"] == "feed"
```

For a synthetic 300 g batch, 150 g of each monomer gives 3 mol A and 1 mol B.
This arithmetic checks the calculation, not the accuracy of a measurement.

## JSON contract: `composition_basis_v1`

All fields in the example are required. Only `standard_uncertainties` and `balance`
are optional; omit them when unknown. No extra keys, nulls, paths, numeric strings,
booleans or nonfinite numbers. Every array contains two numbers in `m1_id`, `m2_id`
order. The IDs must differ. IDs and `source_id` are case-sensitive labels of 1–96
ASCII letters, digits, `_` or `-`. `evidence` is the caller's `synthetic` or `measured`
declaration; use a source ID that links the readings and mass data to your records.

- `basis`: `mass` or `mole`. Supply `fractions` in [0, 1], not percentages, amounts
  or ratios. The sum must be within 1e-12 of one. Small rounding errors are closed
  by division by the sum, never by subtracting the larger fraction from one.
- `role`: `feed` means initial monomers and `residual` means remaining monomers.
  Both require `mass_kind: "monomer"`. `incorporated` means cumulative incorporated
  units, not instantaneous uptake, and requires `mass_kind: "repeat_unit"`. Use
  the mass actually retained per unit, excluding end groups, solvent and additives.
- `molar_masses` are required on either basis. Use `molar_mass_unit: "g/mol"` and
  values in [1e-6, 1e9] g/mol (numerical guardrails, not chemical validation).
  The converter cannot detect mislabeled values or verify the ID-to-mass mapping.

The response repeats `version`, `pair` and `role`, preserves a separate `original`
input object and reports `basis: "mole"` for the primary `mole_fractions`. It also
returns `mass_fractions` for review or the inverse conversion. `provenance` records
`method`, `input_basis`, `source_id` and `evidence`. `uncertainty` and `balance`
are null unless requested. Invalid input raises `polymermcp.domain.Problem` with
code `invalid_input` and a field in `detail["fields"]`. Nonzero results too small
for floating-point output are rejected rather than silently dropped.

## Uncertainty

Optionally supply `standard_uncertainties`, e.g. `[0.03, 0.04]`, in absolute
fraction units [0, 1] on the input basis. Treat the two readings as uncorrelated
**before** normalization, with exact molar masses. Do not use this model for a
single reading and its computed complement or for correlated assay errors.

For readings `a, b`, set `p, q` to the reciprocal molar masses for mass → mole,
the molar masses for mole → mass, or `1, 1` to close the original basis. With
`S = p*a + q*b`, the fractions are `[p*a/S, q*b/S]`. The first Jacobian row is
`p*q/S² * [b, -a]`; the second is its negative. First-order propagation gives
equal standard uncertainties for both components, perfectly anticorrelated when
nonzero. `uncertainty` contains `mole_standard`, `mass_standard` and `assumption`.
For the example with the optional errors above, the mole standard uncertainty is
0.01875 per component. These are local approximations, not confidence intervals;
large uncertainties or near-boundary readings need separate interpretation.

## Optional inventory check

For an `incorporated` or `residual` measurement, supply `balance` only for a
closed batch at the same sampling point with one incorporated unit per consumed
monomer and no other sinks. Example object for a measured pool of the same pair:

```json
{
  "pair": {"m1_id": "A", "m2_id": "B"},
  "basis": "mole",
  "conversion": 0.25,
  "feed_fractions": [0.25, 0.75]
}
```

All four keys are required. The pair must match in order. `basis: "mole"` asserts
that **both** the initial feed fractions and total conversion `X` are molar.
Use normalized feed fractions as above and `0 < X < 1`. Mass conversion, component
conversion and feed-only checks are unsupported. A mass-based *measurement* is
first converted to mole fractions.

Per initial mole, each component must supply `X` times its measured incorporated
fraction or `(1-X)` times its measured residual fraction. Neither amount may exceed
its initial inventory (relative tolerance 1e-12, no allowance for absent species).
Failure raises `Problem` with code `impossible_inventory` on `balance.feed_fractions`.
Success returns `balance` with `basis: "mole"`, `compatible: true` and
`component_moles_per_feed_mole` for the measured pool only. This checks feasibility
at central values, not two-pool equality, uncertainty compatibility or kinetics.
