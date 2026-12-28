# Propagate paired reactivity ratios along a conversion grid

Use `bands` to ask how much the **model composition** changes across accepted
bootstrap pairs. This synthetic example uses two equally weighted outcomes to
illustrate the calculation, not to estimate experimental uncertainty.

```python
from polymermcp.prediction_bands import bands

draws = [[2.0, 0.5], [0.5, 2.0]] * 100
result = bands(0.5, [0.52, 0.2, 0.52], draws)
median = result["points"][0]["F1_cumulative"]["median"]
assert abs(median - 0.5) < 1e-12
print(result["points"][0])
```

For an analysis, pass `result_of_fit["draws"]` from [fit](inference.md) unchanged.
Each `[r1, r2]` is one ordered, dimensionless pair. Keep its multiplicity and the
same monomer order, conditions and conversion basis as the fit. Do not combine
marginal percentiles or resample the two columns independently. Check fit status,
warnings, independent group count and accepted versus requested draws first:
`bands` receives only the accepted pairs and cannot assess selection bias.

## Inputs and limits

Assume a closed binary batch with constant terminal ratios, fixed initial M1
mole fraction `0 <= f0 <= 1` and known total molar conversion `0 < X < 1`.
Supply only the approved `conversions` list; no points are added, sorted or
removed. All numbers must be finite, not booleans. Ratios must be nonnegative.

- At most 1,000 conversions, 5,000 pairs and 500,000 draw-point evaluations.
  Both lists must be nonempty. Invalid inputs raise `Problem` (`invalid_input`).
- The keyword-only `level` defaults to 0.95 and must lie strictly between 0 and 1.
  Require at least 100 accepted pairs and `n * (1 - level) / 2 >= 5` expected
  draws per tail, otherwise `Problem` (`insufficient_draws`). At 95% this means
  200 pairs; the default 20 fit resamples are insufficient. Request more
  resamples at fit time, never pad the sample. This minimum is a resolution
  check, not a guarantee of accuracy or independence.
- Each pair is evaluated over the entire grid by [drift](kinetics.md). A solver
  failure (including `exhausted`, `singular` or `numerical_failure`) propagates
  as `Problem`. There is no partial result or filtering of difficult draws.

## Reading `points`

Each input `X` has one row, including repeats. The three quantities are M1 mole
fractions: `F1` in polymer forming now, `F1_cumulative` in all polymer formed so
far, and `f1` in the remaining monomer feed. For each separately, `lower`, `median`
and `upper` are the empirical quantiles at `(1-level)/2`, `0.5` and `(1+level)/2`,
linearly interpolated at zero-based ranks `(n-1) * probability`. If the endpoint
difference is at most `1e-12`, `abstention` is `negligible_spread` and both
endpoints are null. The median remains available. Invariance or repeated draws
do not demonstrate exact knowledge. Otherwise `abstention` is null.

These are **pointwise parameter-only** summaries, not simultaneous bands for a
whole trajectory or prediction intervals for future measurements. Quantiles
across channels need not describe a single mass-balanced batch. The calculation
adds no measurement noise, feed or conversion error, or model discrepancy.

The synthetic checks in `tests/test_r2_curves.py` use an independent balance:
for `(2, 0.5)` and equal initial amounts, the normalized inventories are `z²/2`
and `z/2`. At `z = 0.6`, `X = 0.52`, so the instantaneous, cumulative and
residual fractions are `6/11`, `8/13` and `3/8`. The tests use `1e-12` absolute
tolerance and check that exchanging monomers reverses percentile order. These
are numerical checks only, not evidence for experimental coverage.
