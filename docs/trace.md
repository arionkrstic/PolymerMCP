# Screen a supplied density trace

`parse_trace` normalizes one **declared production** series. It reads bytes, not a
path, an engine log or an input deck. It neither runs a simulation nor finds the
end of equilibration. Keep the original bytes and the returned metadata together.

## Synthetic example

```python
from polymermcp.density_analysis import assess_density
from polymermcp.density_trace import parse_trace

protocol = {
    "preset": "density_v1", "material_id": "synthetic", "protocol_id": "npt",
    "seed": 1, "cores": 1, "ram_mib": 512, "wall_minutes": 10,
}
raw = (
    b"density_trace_v1,phase=production,energy_basis=box,chains=4,"
    b"first_step=100,stride=10,samples=20\n"
    b"step,density[kg/m3],energy[kcal/mol]\n"
    + b"".join(f"{step},1250,-8\n".encode() for step in range(100, 300, 10))
)
trace = parse_trace(raw, protocol, chain_count=4, energy_basis="box")
run = trace["run"] | {"packing_id": "p1", "temperature_k": 300, "pressure_bar": 1}
report = assess_density([run])
print(run["density_g_cm3"][0], run["energy_kj_mol"][0])  # 1.25 -8.368
print(report["status"])  # inconclusive
```

Both constant series pass the four-block stationarity screens. A single packing
at one size still lacks independent replicates and a larger-system comparison.
`assess_density` recomputes diagnostics; give it the enriched `run`, not the
metadata envelope. For a comparison, supply at least three independently prepared
packings per size at two or more sizes, with unique seeds and packing IDs. Match
state and protocol except for seed. Use the same model, preparation, energy
definition, time step and sampling interval; verify these before pooling runs.

## Exact input contract

Use the two header lines above in that order, then one `step,density,energy` row
per sample. ASCII only, LF or CRLF, optional final newline. No spaces, quoting,
comments, extra columns, blank lines or repeated headers. Limit the input to
8 MiB and each line to 192 bytes including its terminator. Lines are read one at
a time; the normalized paired arrays and stationarity calculations use memory
proportional to the sample count.

- `phase=production` and `energy_basis=box` are mandatory. `chains` must equal
  `chain_count` (1–1,000,000); the caller must also confirm `energy_basis="box"`.
  Do not supply per-atom, per-chain or unspecified energy, or change conventions
  within the trace. The parser cannot detect mislabeled numbers.
- Metadata numbers and steps are unsigned decimal integers. Declare 20–100,000
  samples and a positive stride. Each step must equal `first_step + i * stride`
  for zero-based `i`, up to 9,007,199,254,740,991. Steps are indices, not times.
  Missing, duplicate, reordered or extra samples raise `Problem`; none are filled
  or dropped.
- Observations are signed or unsigned decimals with 1–32 digits before the
  optional decimal point, 1–32 digits after it if present, and an optional `e`
  or `E` exponent with optional sign and 1–2 digits. Use `g/cm3` or `kg/m3` and
  `kJ/mol` or `kcal/mol`, exactly as bracketed in the example. Units apply to
  every row. Density in kg/m³ is divided by 1,000. Whole-box energy per mole of
  boxes is multiplied by 4.184 for thermochemical kcal, then divided by the
  chain count. Normalized bounds: [10⁻⁶, 100] g/cm³ and ±10¹² kJ/mol of chains.

The example uses 1,250 / 1,000 = 1.25 g/cm³ and −8 × 4.184 / 4 = −8.368 kJ/mol
of chains (conversion test relative tolerance 10⁻¹⁴). `sha256` identifies the
exact input bytes, including line endings, not their producer. `sampling` records
first and last steps, stride and count; `source_units` and `units` distinguish
input from normalized values. `stationarity` retains failures for both series.
The checks screen for block variation and drift, not proof of equilibration,
independence or agreement with experiment. Evidence is simulated;
`quantitative_validation` is always false.
