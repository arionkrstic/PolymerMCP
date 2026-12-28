# Read-only engine tools over stdio

**Migration:** Reconnect and refresh `tools/list` to discover `poly_engines` and
`poly_engine`. These are additions to the [stdio registry](server.md), not replacements
for existing tools. The server handles these two calls directly; other calls still use
`service.call`. No stored data or request IDs need migration.

Launch the server with the operator-selected project as usual. Neither engine tool
reads or writes that project. Both return `{run_id, warnings, result}` in structured
content and as JSON text. The run ID identifies the response, not a saved analysis.
Neither tool accepts paths, chooses another project, installs packages or loads an
optional engine.

## Discover and compare

Call `poly_engines` with `{}`. `result.engines.iupac` describes the only engine
exposed here. `ready` means the built-in adapter was found, not that a calculation
passed. `adapter_missing` means it was not found. Discovery does not inspect optional
distributions or run a calculation. `project_required: false` describes the calculation,
not the server launch command.

Call `poly_engine` with inline arguments, for example this synthetic observation:

```json
{
  "name": "iupac",
  "payload": {
    "r1": 2.0,
    "r2": 0.5,
    "weighting": "uniform",
    "rows": [{"f0": 0.5, "X": 0.2, "F": 0.5}]
  }
}
```

Assume a closed binary batch, consistent monomer order and fixed terminal-model
reactivity ratios `r1` and `r2` in [0.01, 100]. Use finite numbers and mole fractions,
not percentages. The payload is limited to 1 MiB of compact UTF-8 JSON and 1–40 rows:

- `f0`: initial M1 feed fraction, strictly between 0 and 1.
- `X`: total molar conversion, 0.001 through 0.95 in exact increments of 0.001.
- `F`: cumulative M1 fraction in polymer, 0 through 1, consistent with molar balance.
- `dF`: positive standard uncertainty of `F` in fraction units. Required on every row
  for `inverse_variance`; optional or null for `uniform`.

The result preserves both V15 integration steps (`comparisons["0.001"]` and
`comparisons["0.00001"]`), row order, solver and reference details. Check
`agrees_fraction` and `agrees_sse` separately. The absolute fraction tolerance is
0.0001; the sum-of-squared-errors tolerance is the larger of 1e-8 and 0.1% of the
reference sum. A failed tolerance is a comparison result, not a tool error.
`numerical_comparison` is not a fit or experimental validation.

Schema errors return `isError` with JSON text `error` containing `code`, `message`,
`fields` and `retryable`. `validation` identifies tool argument paths; the engine's
`invalid_input` fields are relative to the payload (for example `rows[0].X` for an
off-grid conversion). `unavailable` does not trigger a fallback.

## Reproduce the synthetic demo in Python

```python
from polymermcp import engines

payload = engines.example("iupac")
result = engines.run("iupac", payload)
print(result["comparisons"]["0.00001"]["agrees_fraction"])
```

Use this `payload` with `poly_engine` and compare the response's `result` with the
Python dictionary or the `result` from `polymermcp engines iupac --demo --json`.
The [engine guide](engines.md) explains why the two step sizes can disagree.
