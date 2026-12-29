# Uncertainty of a cumulative-composition residual

Use `propagate` to ask how much of a residual could come from uncertainty in the initial feed, conversion and measured composition **at fixed reactivity ratios**. This is a local numerical calculation for a closed binary batch under the terminal model. It does not estimate fit confidence, change fitting defaults or produce weights.

## Synthetic example

```python
from polymermcp.propagation import propagate

row = {"f0": 0.4, "X": 0.3, "F": 0.41, "dF": 0.003, "df0": 0.004, "dX": 0.002}
point = propagate([row], 1, 1)["rows"][0]
print(point["warnings"])  # []
print(round(point["standard_uncertainty"], 6))  # 0.005
print(round(point["standardized_residual"], 6))  # 2.0
```

Here the ideal model predicts `f0` at every conversion. The residual is `0.41 - 0.40 = 0.01`. Conversion contributes zero, so the combined standard uncertainty is `sqrt(0.003² + 0.004²) = 0.005`. The residual is two standard uncertainties above the prediction, not a significance test.

## Inputs and interpretation

Supply 1–128 rows in observation order and dimensionless `r1`, `r2` in [0, 1000]. Each row needs exactly six finite numbers. Use fractions, not percentages:

| Value | Standard uncertainty | Meaning |
| --- | --- | --- |
| `f0` | `df0` | Initial M1 mole fraction |
| `X` | `dX` | Fractional total molar conversion, strictly between 0 and 1 |
| `F` | `dF` | Measured **cumulative** M1 mole fraction in polymer |

All other inputs in a row lie in [0, 1]. Zero uncertainty means the input is treated as fixed, not that its uncertainty is unknown. Nominal consumption must respect both initial inventories (balance tolerance `1e-12`). Invalid inputs, unsupported fields including correlations or weights, and unreachable nominal states raise `Problem`. No value is clipped.

The three errors must be independent **within a row**. Do not use this calculation if, for example, the same measurement supplies correlated `X` and `F`. It makes no independence assumption between aliquots. Shared feeds, calibration errors, model discrepancy and uncertainty in the ratios are not estimated. Do not pool the standardized residuals as independent observations.

For prediction `P`, residual `e = F - P` and prediction derivatives `a = ∂P/∂f0`, `b = ∂P/∂X`, the residual derivatives are `-a`, `-b`, `1`. Each output row gives the prediction derivatives and nonnegative `contributions` in mole fraction: `|a| df0`, `|b| dX`, `dF`. Their root sum of squares is `standard_uncertainty` (`u`). Only a row without warnings reports `standardized_residual = e/u`; otherwise it is `None`. A reported `u` on a flagged row is diagnostic only.

## Numerical checks and warnings

- `derivative_stability` compares second-order differences at `step = 0.0001` and half that step in the input's units. The smaller-step slope is reported. Use central differences in the interior and inward three-point differences near either endpoint. No extrapolation is used, including at tiny positive conversion. `change` is the absolute slope difference. Agreement requires absolute difference ≤ `1e-7` or relative difference ≤ `1e-5`. An unavailable probe or disagreement gives `unstable_derivative_f0` or `unstable_derivative_X`. If the affected input has nonzero uncertainty, its contribution and `u` are unavailable.
- `boundary`: the box spanning plus/minus one standard uncertainty touches or crosses a fraction, conversion or inventory boundary. Check both endpoints for `f0`, `F` and `X`, and the minimum remaining inventory `(feed - df0) - (X + dX) * (composition + dF)` for each component, using `(f0, F)` and `(1 - f0, 1 - F)`. Treat any margin ≤ `4 * ulp(1.0)` (about `8.9e-16` absolute) as contact so decimal equality survives floating-point arithmetic. This decision guard is neither the nominal balance tolerance nor a measure of scientific accuracy. No out-of-domain uncertainty perturbation is attempted.
- `unreliable_linearization`: for an otherwise stable interior row, a feed/conversion perturbation at one standard uncertainty is inaccessible or disagrees with the linear prediction. The check uses both axes and all corners. For offsets `p, q`, the allowed absolute discrepancy is `1e-12 + 0.1 hypot(a p, b q)`. These thresholds screen for curvature, not statistical coverage.
  - Even with positive observed inventory margins, a perturbation within `4 * ulp(1.0)` in conversion of [model exhaustion](kinetics.md#adaptive-inversion) counts as inaccessible. This covers strict alternation and one zero ratio: for example, with limiting feed 0.15 the cutoffs are 0.30 at `(0, 0)` and 0.2775 at `(2, 0)`. This conservative roundoff screen suppresses standardization without changing the nominal solve, derivative diagnostics or computed uncertainty. It does not test every point in the box.
- `zero_variance` means `u = 0`; `below_resolution` means `0 < u ≤ 1e-12`. Neither is a usable denominator.

The synthetic tests also use a separate analytic solution at `(r1, r2) = (2, 0.5)`: when the fraction of initial M2 remaining is `y`, the corresponding M1 fraction remaining is `y²`. Solving `X = (1-y)(1+f0 y)` gives a cumulative prediction independent of the numerical solver. Finite perturbations of `1e-5` check both slopes to absolute tolerance `2e-7`. As `X` tends to zero, the conversion slope tends to `-f0(1-f0)/(1+f0)³`. Swapping component labels reverses the residual but preserves its uncertainty. These are numerical checks, not experimental validation.
