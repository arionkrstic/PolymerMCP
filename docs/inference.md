# Fitting cumulative binary copolymer observations

```python
from polymermcp.inference import fit

result = fit(rows, weighting="uniform", bootstrap=20, seed=1, cancelled=None)
```

`rows: list[dict]` must be nonempty. Supply just the `domain.Observation` fields:
`run_id`, `group`, `f0`, `X`, `F`, optional `dF`. Use one ordered monomer pair and
one matched condition. Convert CSV numbers to floats and remove other columns first.
See [kinetics](kinetics.md) for the closed-batch assumptions. `F` is cumulative,
not instantaneous. `group` identifies an independent experimental unit, even when
several run IDs share it. `f0` and `X` are treated as known, not fitted.

`weighting` is `"uniform"` or `"inverse_variance"`. The latter requires positive
standard uncertainties `dF` for **all** rows. With `e = F - predicted`, the reported
objective is `sum(e**2)` or `sum((e/dF)**2)` respectively, without a factor of 1/2.
All aliquots contribute, so larger groups have more influence. Correlations within
groups are not part of the least-squares weights.

`bootstrap` and `seed` are nonnegative integers; zero resamples disables uncertainty
estimation. An optional zero-argument `cancelled` callback returning true interrupts
the fit with `domain.Problem` code `cancelled`, not a partial result. Invalid arguments
raise `Problem` code `invalid_input`.

## Reading the JSON result

- `r1`, `r2`: nonnegative estimates in feed order. `status` is `ok`, `inconclusive`
  (estimates are exploratory only), or `nonconverged` (null ratios, empty `points`
  and `draws`, warning `nonconvergence`). `warnings` is a list of codes below.
- `points`: input order, validated fields plus `predicted` and signed `residual`.
- `diagnostics`: `n`, `n_groups`, `weighting`, `objective`, unweighted `rmse`,
  scaled Jacobian `rank` and `condition` (null if deficient), `seed`,
  `bootstrap_requested`, `bootstrap_accepted`, and `sensitivity`.
- `sensitivity.f0` and `sensitivity.X` inside diagnostics are `[dr1, dr2]` per unit
  common additive offset of one input, holding the observations fixed. Multiply by
  0.001 for a shift of 0.001 in that fraction. These are local Gauss–Newton estimates:
  solve `J dr ≈ -d(predicted)/d(input)` with the same row scaling on both sides.
  Differences use steps of 1e-5, one-sided if necessary. Null means deficient rank or
  unavailable derivative. These are not constrained refits (especially near zero),
  propagation of measurement errors, or an errors-in-variables analysis.
- `draws`: accepted joint `[r1, r2]` pairs. Sample as many groups as observed with
  replacement using NumPy `default_rng(seed)` and first-seen group order. Each pick
  includes **every** aliquot, preserving multiplicity. A draw starts at the fitted
  pair, retrying the multistart search on failure. Failed or rank-deficient draws are
  omitted, never replaced by the original estimate.
- `joint_uncertainty`: `method="group_bootstrap"`, sample `covariance` in ratio order
  and `percentiles_95` as `[[lo1, hi1], [lo2, hi2]]`; both summaries are null with
  fewer than two draws. Use the paired draws for joint uncertainty: the marginal
  2.5–97.5 percentiles are **not** a simultaneous confidence region. Twenty draws are
  for exploration. Few groups, omitted replicates, or boundary estimates can distort
  coverage. Resampling exact synthetic groups can give zero spread even with nonzero
  `dF`: no extra noise is injected.

## Solver and warning rules

SciPy bounded least squares uses `kinetics.cumulative_many` and retains the lowest
finite successful objective. Trust-region reflective starts at `(1,1)`, `(0.25,3)`,
`(3,0.25)` complement dogbox starts on both axes and at the origin. Infeasible
exhaustion/singularity and numerical failures discard a start, not observations.
There is no guarantee of a global optimum.

- `weak_identification`: fewer than three independent mixed-feed groups, mixed-feed span below 0.05, rank below
  two, condition above 100, or smallest singular value below `0.001*sqrt(n)`.
  Here n counts only mixed-feed observations. An unresolved boundary or a scaled
  singular value below the smallest known mixed-feed standard uncertainty (when all
  are supplied) also triggers this warning. Pure-feed controls have zero sensitivity:
  they cannot establish replication, set the fit scale or mask mixed-feed mismatch.
  Jacobian rows for mixtures are scaled by `min(dF)/dF` for weighted fits (one otherwise), columns
  by `max(1, rj)`. Singular values must exceed `max(1e-8, 1e-7*s_max)` for rank.
- `model_mismatch`: RMS standardized error above two on rows with `dF`, or raw RMSE
  above 0.03 when some or all uncertainties are missing. This can reflect understated
  measurement errors, not just failure of terminal kinetics.
- `boundary`: a ratio at or below 1e-8. `bootstrap_incomplete`: fewer accepted than
  requested, including when fewer than two groups or deficient rank prevent sampling.

Weak identification, mismatch, or accepting less than half the requested replicates
makes a converged result `inconclusive`. These thresholds are screening heuristics,
not hypothesis tests. No actual experimental data were used for calibration.

## Synthetic numerical checks

Run from the checkout with `src` on `PYTHONPATH` and one BLAS thread:

```text
python -m pytest -q -s tests/test_inference.py
python benchmarks/inference.py
```

Python 3.12, NumPy 2.5.5, SciPy 1.18.1: the analytic CSV recovered `(2, 0.5)` to
better than 0.1% each. The benchmark uses 30 synthetic observations in 10 groups,
with shared and individual noise, and reports time and acceptance for 200 draws.

The tests independently evaluate the numerical conventions in the following public
sources. No upstream code was installed, copied or run. These are not end-to-end
comparisons of the upstream optimizers or their uncertainty estimates. Targets are
absolute error ≤1e-4 for ratios and cumulative fractions, and weighted SSE difference
≤`max(1e-8, 0.001*abs(reference))`.

- Independent DOP853 integration of residual feed versus conversion and a separate
  bounded fit on the `noisy` fixture gave `(2.05344696, 0.51539589)`, SSE
  `4.08564701293`; this fitter gave `(2.05344701, 0.51539590)`, SSE `4.08564701261`.
- [IUPAC V15](https://github.com/IUPAC-Polymer-Division/Reactivity-Ratios/blob/03f7e02c372c4e5c57ceb4b43d429eff7c813586/IUPAC%20f0XF%20method%20in%20PythonV15.py):
  at the fitted pair, an independent lagged mole-balance calculation with inverse
  variance weights gave max cumulative difference `7.13e-6`, SSE `4.085742896`
  (0.00235% relative difference) at conversion step `1e-5`. The source's `0.001`
  step **missed** both targets (`7.13e-4`, SSE `4.18271812`, 2.38% difference).
- [PolyKin binary drift](https://github.com/HugoMVale/polykin/blob/1c23553a6e8723c73d1c6f800749087f6f71007c/src/polykin/copolymerization/binary.py)
  and [weighted fitting](https://github.com/HugoMVale/polykin/blob/1c23553a6e8723c73d1c6f800749087f6f71007c/src/polykin/copolymerization/fitting.py):
  independently integrated the factored drift equation for the public `(0.16, 0.70)`
  synthetic examples, converting residual feed to cumulative composition by balance.
  LSODA with both tolerances `1e-11` agreed within `2.06e-10`; the default `1e-4`
  tolerances **missed** the cumulative target (max `6.39e-4`, also seen using the
  published rounded feed outputs). Solver tolerances are not bounds on cumulative error.
