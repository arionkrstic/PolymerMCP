# Compare cumulative composition and review one more measurement

Use `engine_consensus` to check **numerical agreement at supplied ratios**, not to fit ratios or average predictions. The model assumes an ordered, closed binary batch with fixed terminal-model reactivity ratios. Use M1 consistently throughout.

```python
from polymermcp.engine_consensus import example, run

report = run(example())
assert not report["comparisons"]["iupac_0.001"]["agrees_sse"]
assert report["comparisons"]["iupac_0.00001"]["agrees_sse"]
assert report["recommendations"][0]["rank_after"] == 2
```

This synthetic example starts with `r1=2`, `r2=0.5`. The remaining inventories are `f0*z²` and `(1-f0)*z`, where their sum is `1-X`. Thus cumulative M1 is `f0*(1-z²)/X`. The example adds small deterministic offsets to this analytic prediction. The original IUPAC V15 step misses both the composition and objective tolerances; the refined step passes both. **`all_agree` remains false.** Inspect each result rather than treating the finest step as experimental confirmation.

## Input

Supply a dictionary with exactly these fields (only `grid` may be omitted). Use finite numbers and mole fractions, not percentages.

- `r1`, `r2`: dimensionless, each from 0.01 to 100 inclusive.
- `rows`: 1–40 observations across at most **8 distinct feeds**. Each has `f0` (initial M1 fraction strictly between 0 and 1), `X` (total molar conversion, exact multiples of 0.001 from 0.001 to 0.95), `F` (cumulative M1 fraction in polymer, 0 to 1) and optionally `dF` (positive standard uncertainty in the same units as `F`). Consumption must respect both starting inventories. No rounding. The feed cap bounds refined integration to 760,000 steps and optional PolyKin calls to eight.
- `weighting`: `uniform` for sum of squared residuals, or `inverse_variance` for the sum of `(residual/dF)²`. The latter requires `dF` on every row. Supply a standard deviation, **not a variance**.
- `include_polykin`: required boolean. `False` leaves PolyKin unrequested. `True` requires `polykin==0.8.0` via the local engine registry. A missing package, wrong version, import error or failed calculation raises `domain.Problem` rather than returning a partial consensus or substituting a solver.
- `grid`: 1–24 approved candidates, each exactly `f0`, `X`, `dF` as in [information design](design.md). Candidates allow `0 <= f0 <= 1` and `0 < X < 1` without V15 step restrictions; they are ranked, not run through V15. Positive standard `dF` is mandatory on **all candidates and observations**, even for uniform SSE. Omit the grid to skip ranking.

## Read the report

- `rows` preserves input order and zero-based indices. Repeated `(f0, X)` points share predictions, not measurements: each observation contributes its own residual and weight. `native` and optional `polykin` give remaining feed `f1`, instantaneous polymer `F1` and cumulative polymer `F1_cumulative` separately.
- **Measurement residuals** are `predictions` minus supplied `F`, in fraction units. `largest_abs_residual` identifies the worst row for each solver. A large residual can coexist with close solver agreement. No experimental provenance is inferred from supplied values.
- **Numerical differences** are `native_minus_reference` for cumulative composition. `numerical_spread` is the range across all requested predictions, including both V15 steps. `largest_numerical_spread` and each comparison's `worst_fraction_index` locate discrepancies; ties use the first input row.
- `comparisons` checks native against each reference separately. Absolute fraction tolerances are `1e-4` for V15 and `1e-6` for PolyKin. For each reference, `abs(native_sse - reference_sse)` must not exceed `max(1e-8, 0.001 * reference_sse)`. This workflow applies the same SSE rule to PolyKin. `polykin_abs_error` also checks feed and instantaneous incorporation; `all_agree` requires every requested test to pass. None is a goodness-of-fit test.
- `recommendations` is the unmodified `design.information` ranking of **one additional observation at a time** at the supplied ratios. It assumes independent errors, known standard deviations and exact feed and conversion. Correlated replicates can overstate information. `uncertainty` describes the mean prediction, not a new measurement. Singular baselines report null uncertainty and log determinant gain; rank recovery takes priority. Review numerical failures and assumptions before using the ranking. Nothing is selected, reserved or run automatically.
