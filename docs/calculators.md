# Lab calculators

Use mole fractions, not percentages. In a source checkout after the [quickstart](../README.md), run these synthetic examples as written. Replace `--human` with `--json` for full precision and all outputs. Each command calls the same function as the corresponding [MCP tool](server.md) and does not save a project record. Keep your inputs with the results.

## Which initial feed gives my target copolymer composition?

```sh
uv run --no-sync polymermcp target --target 0.4 --X 0.6 --r1 2 --r2 0.5 --human
```

`polymermcp.target.target_feed` solves for the initial M1 mole fraction that would give **40 mol% M1 in all polymer formed** at 60% total molar conversion. It checks the result by predicting forward. The instantaneous composition describes newly formed polymer, and the remaining feed describes unreacted monomers. Neither is the target. Use strictly positive ratios and interior fractions. The answer assumes a closed binary batch, the terminal model and constant ratios; it does not account for uncertainty in fitted ratios.

## Do these observations agree on the amount of M1?

```sh
uv run --no-sync polymermcp balance --f0 0.52 --X 0.5 --f1 0.3 --F 0.7 --tolerance 0.005 --human
```

`polymermcp.balance.check_balance` compares the initial feed `f0` with `(1 − X) f1 + X F`, where `f1` is the remaining feed and `F` the cumulative polymer composition. In this example, the mismatch is 0.02 and at least 0.008 remains after allowing ±0.005 **on each input**. This is a bounded consistency check, not a significance test. A flag is a reason to check units, rounding, sampling and the [source of the initial feed](feed-basis.md). The calculator never changes or discards observations.

## How long are uninterrupted runs of each monomer?

```sh
uv run --no-sync polymermcp sequences --f1 0.5 --r1 0 --r2 0 --json
```

`polymermcp.sequences.sequence_stats` uses a stationary terminal model at one fixed, mixed feed. A transition row gives probabilities of adding M1 and M2 given the current end unit. Multiply the stationary fraction of the starting unit by each successive transition probability to obtain ordered pair and triple fractions. Here the chain alternates: only 121 and 212 occur, each with probability 0.5. Mean run lengths are in repeat units, in M1 then M2 order. These are local predictions, not batch averages, tacticity assignments or NMR peak assignments.

## What are the molar mass averages?

```sh
uv run --no-sync polymermcp moments --molar-mass 100 200 --mass 1 1 --human
```

`polymermcp.distribution_moments.mass_moments` takes matching arrays of representative molar masses `M` in g/mol and integrated mass per bin `w` in any one mass unit. Use mass, not molecule counts, peak heights or an uncalibrated detector trace. For equal masses here, Mn ≈ 133.33, Mw = 150, Mz ≈ 166.67 g/mol and dispersity = 1.125. Mn is the mass-weighted harmonic mean, Mw the mass-weighted arithmetic mean, and Mz is `sum(w M²) / sum(w M)`. Calibration and baseline correction remain the analyst's responsibility.

## When did a measured run reach a chosen conversion?

```sh
uv run --no-sync polymermcp timecourse --minutes 1 3 --conversion 0.1 0.3 --target 0.2 --human
```

`polymermcp.timecourse.time_at_conversion` linearly interpolates between adjacent samples: 2 minutes here. The output records both sample times and whether the target exactly matched a sample. Times and conversions must increase strictly. Do not sort away reversals or silently remove plateaus. This is not a rate model; it cannot extrapolate beyond your measurements.
