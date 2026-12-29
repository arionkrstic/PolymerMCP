# Compare calculations and plan a measurement

Source preview for the CLI and Python. The 0.1.0 release does not include the `engines` command. Use a [synced checkout](../README.md#try-a-complete-analysis), not the managed installation. No project is required. These commands do not change a campaign or record results in your project.

## Choose a calculation

| Question | Name | What to look for |
| --- | --- | --- |
| Do my ratios give similar cumulative compositions under a second integration method? | `iupac` | Compare the predictions and weighted errors at two step sizes against PolymerMCP. |
| Does PolyKin predict the same composition drift? | `polykin` | Compare residual feed, instantaneous incorporation and cumulative incorporation separately. |
| Which untested candidate should I consider for a measured objective? | `baybe` | Review one suggestion from your approved grid. It excludes measured and pending candidates. |
| What connected molecule does this repeat unit produce? | `radonpy` | Inspect a short, methyl-capped chain checked against an independently constructed RDKit graph. |
| Where do the solvers disagree? | `consensus` | Compare both IUPAC steps with the native solver. Optionally include PolyKin and rank approved measurements. |
| Which repeat units could these monomers form? | `smipoly` | Review hypothetical vinyl repeats, their precursors and declined inputs with SMiPoly 1.1.2. |
| What does my local simulation subset cover? | `polyomics` | Check record provenance, temperature range and independent groups without training a model. |

Start with the built-in comparisons:

```sh
uv run --no-sync polymermcp engines --human
uv run --no-sync polymermcp engines iupac --demo --human
uv run --no-sync polymermcp engines consensus --demo --human
uv run --no-sync polymermcp engines polyomics --demo --human
```

The catalog checks package versions. A demo runs the actual calculation on synthetic inputs. For your own analysis, print an example, save just the JSON object as a UTF-8 file, edit the values, then pass the file to the same engine:

```sh
uv run --no-sync polymermcp engines iupac --example
uv run --no-sync polymermcp engines iupac --input comparison.json
```

Use a UTF-8 JSON object up to 1 MiB with at most 64 nesting levels including the root. The engine result limit is 8 MiB.

The `iupac`, `polykin` and `consensus` comparisons assume a closed binary batch and fixed terminal-model reactivity ratios. Enter fractions, not percentages. Keep the monomer order consistent. Compare at the same conversion and inspect disagreements before interpreting a fit. The `iupac` adapter uses the [V15 numerical routine](../THIRD_PARTY.md#calculation-adapters) at supplied ratios, not the upstream optimizer or a fitted confidence region. Agreement tests numerical consistency, not experimental accuracy.

### Read the comparison

In the synthetic example, the original V15 step of 0.001 misses both tolerances. The largest absolute composition difference is about 0.000709, and the weighted sum of squared errors differs by about 1.12%. Refining the step to 0.00001 reduces those differences to 0.00000709 and 0.0294%. Only the refined comparison passes. The original result stays visible.

For your own rows, supply `f0` (initial M1 fraction), `X` (total molar conversion), `F` (cumulative M1 fraction in polymer) and, for inverse-variance weighting, `dF` (positive standard uncertainty of `F`). Use 1–40 rows with `X` from 0.001 through 0.95 in steps of 0.001. The comparison checks absolute composition differences against 0.0001 and the objective difference against the larger of 0.00000001 and 0.1% of the reference objective.

## Try optional packages

`uv run --with` makes each package available for that invocation. Repeat the same `--with` options when switching from `--demo` to `--input`. Initial downloads require internet. The optional packages and their dependencies are separate from the core lock. For reproducibility, retain your input, output and resolved environment versions.

```sh
uv run --no-sync --with polykin==0.8.0 polymermcp engines polykin --demo
uv run --no-sync --with radonpy-pypi==0.2.11 polymermcp engines radonpy --demo
```

Use `radonpy-pypi` for polymer work. The similarly named `radonpy` package is unrelated. Chain construction does not establish synthetic feasibility or predict density.

BayBE needs a larger download. This example uses CPU PyTorch on Windows x86-64:

```sh
uv run --no-sync --with baybe==0.16.0 --with torch==2.16.0+cpu --index https://download.pytorch.org/whl/cpu polymermcp engines baybe --demo
```

Supply at least two measured responses in the objective's units. BayBE proposes a candidate for human review. It does not reserve a run, predict a measured value or control equipment. To reduce uncertainty in **reactivity ratios** instead, use [information gain](design.md).

## Follow up in Python or MCP

- [Compare the native solver with IUPAC and optional PolyKin](consensus.md), then review candidate measurements. The [read-only MCP tools](protocol.md) expose only the built-in IUPAC comparison.
- [Convert binary mass and mole fractions](fractions.md) before comparing observations. Keep [measurement uncertainty at fixed ratios](precision.md) separate from [pointwise bands across paired ratio draws](curves.md).
- [Generate hypothetical vinyl repeats with SMiPoly](library.md) or [inspect a local PolyOmics subset](subset.md). Simulations are not measured properties.
- [Review approved feeds for a target composition](recipe.md) using paired ratio draws. A close match can still leave too little evidence to pick a feed.
- [Audit a glass transition screen](calibration.md) against the training median. Check held-out errors, coverage and abstentions together.
- [Trace a saved run to its inputs](audit.md) or [compare imported SEC and DSC measurements](portfolio.md) under matching protocols.
- [Audit a campaign journal](monitor.md) to see what was known at each decision and which reservations remain open.
- [Check a supplied density trace](trace.md) for sampling gaps and drift before comparing independent simulations.

## Integration roadmap

These are proposed next steps, in priority order. The catalog above lists what runs today.

1. **Check a saved fit.** Reuse its ordered monomers, conversion basis, observations and weights for both comparisons. Show discrepancies by row and flag unsupported inputs instead of rounding them or changing the model.
2. **Keep a reproducible record.** Link the original analysis, evidence class, exact engine versions, settings and outputs in the project. Expose the same bounded operations through MCP only after checking local capabilities and replay against the CLI. Keep software installation outside MCP.
3. **Screen local candidates.** Benchmark [PolyMetriX](https://github.com/lamalab-org/PolyMetriX/blob/main/LICENSE) descriptors against simple baselines on held-out families and sources. Report coverage and abstentions. Keep simulated PolyOmics records separate from measured results.
4. **Generate candidate structures.** Compare [PySoftK](https://github.com/alejandrosantanabonilla/pysoftk/blob/main/LICENSE.md) and RadonPy chains only when orientation and end groups match. A generated structure is a hypothesis.
5. **Run heavier calculations separately.** Extend the Linux engine check to bounded [LAMMPS](https://github.com/lammps/lammps/blob/develop/LICENSE) jobs and evaluate [Psi4](https://github.com/psi4/psi4/blob/master/COPYING) separately. Leave binaries out of the core. Require convergence, independent packings, size checks and matched experimental references before claiming density accuracy.
6. **Keep external lookups optional.** Evaluate ChemMCP and AiZynthFinder for monomer metadata and precursor routes. Require explicit permission before sharing structures. A precursor route cannot establish polymerization success.

Review each release's code, binaries, data and model rights separately. Keep [polyBERT](https://github.com/Ramprasad-Group/polyBERT/blob/main/LICENSE) out of the distribution. The [TransPolymer code license](https://github.com/ChangwenXu98/TransPolymer/blob/master/LICENSE.md) alone does not clear a checkpoint. Property estimates would also need a validated endpoint model.
