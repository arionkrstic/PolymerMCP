# Validation evidence

These are software checks, analytical references and synthetic benchmarks only. No prospective or measured batch, device, equilibrium density or polymer property has been validated. Replicate these checks from the locked [development environment](../CONTRIBUTING.md). Use one thread for BLAS, OpenMP and MKL when comparing timings. Times are individual observations, not throughput guarantees.

### Independent component balance

Run `python benchmarks/ratio_oracle.py` with this checkout's `src` on `PYTHONPATH`. This synthetic comparison integrates both component inventories with DOP853 and refits with Nelder–Mead. It exercises both label orders and uniform and inverse-variance objectives, including a near-boundary ratio. On Windows with Python 3.12, NumPy 2.5.5 and SciPy 1.18.1, 114 forward points and 12 fits gave maximum absolute cumulative error 3.14e-13 and maximum absolute objective difference 1.71e-10 (rounded up). No failed comparisons. This is a separate numerical check, not a replacement for the IUPAC comparison.

For data from multiple feeds, `polymermcp.validation_batches.evaluate_batches` holds out entire feed levels and reports model and feed-only errors on paired predictions. Inspect failed folds and denominators before comparing means. Mean interval inclusion is distinct from prediction coverage; the latter requires an explicit Gaussian measurement-error assumption, declared standard uncertainties and at least 100 usable draws.

### Composition and inference

`holdout` excludes whole groups. For interval coverage, a bootstrap draw must predict every held-out point. Coverage is withheld when any draw fails, fewer than two are available, or any interval is no wider than 1e-12 mole fraction. Estimates with fewer than 100 accepted draws or fewer than half the requested count carry a warning. These are pointwise intervals for the mean composition, not prediction intervals for a future observation.

- The [demo](../src/polymermcp/demo.py) fits five initial feeds with three conversion levels each. Its noiseless reference uses an analytic balance rather than the numerical solver. The fit recovered (2, 0.5) to within 0.1% in both components. At held-out initial feed 0.2 and conversion 0.2 the fit predicted cumulative 0.313708499, instantaneous 0.292893219 and remaining feed 0.171572875. The independent cumulative result was 0.313708499. These are distinct fractions.
- `uv run --locked python benchmarks/inference.py`: synthetic noise seed 17, ten independent groups, 30 observations, 200/200 grouped resamples accepted with seed 1. Estimated ratios 2.00198 and 0.50577; marginal percentile intervals (95%) [1.89288, 2.10998] and [0.47889, 0.53173]. Training RMSE 0.00438 mole fraction; weighted SSE 35.96052. Elapsed 0.963 s on a Windows x86-64 Ryzen 5 5600X. Percentiles describe synthetic group resampling, not joint coverage, model error or uncertainty on an experimental outcome.
- [Independent numerical comparison](inference.md): the IUPAC-style lagged calculation missed both targets at step 0.001. At step 0.00001 it differed by 0.00000713 maximum cumulative fraction and 0.00235% in weighted objective. This is a separate balance computation, not certification by IUPAC. The comparison with PolyKin-style integration also depended on tolerances. Keep the failing default-step comparisons visible.
- `uv run --locked python benchmarks/information.py`: 100 synthetic observations, 57 candidates, no resampled draws. At assumed standard uncertainty 0.01 the top point was f0=0.15 and X=0.1, log-determinant increase 0.06185, 0.00244 s on the same CPU. This is a local design criterion, not evidence that the run will succeed.

### Endpoint and descriptor benchmarks

`uv run --locked python benchmarks/campaigns.py` compares 30 paired seeds, 20 observations each, on a complete synthetic two-peak grid. Lower final regret is better. Each trial checks distinct IDs, coordinates and unit costs. No trial failed or violated these constraints. The intervals describe uncertainty across seeds, not new surfaces.

| Method | Mean final regret | 95% Student t interval |
| --- | ---: | ---: |
| Random | 0.22266 | 0.16080 to 0.28452 |
| Maximin | 0.19990 | 0.15822 to 0.24158 |
| Built-in Gaussian process | 0.01172 | −0.01225 to 0.03569 |

The untruncated t approximation extends below zero even though actual regret cannot be negative. The optimizer did not always find the maximum. For the separate [BayBE comparison](design.md#optional-baybe-comparison), all three strategies share the first two observations. Compare results within each benchmark only. `uv run --locked python benchmarks/screen.py` produced 1,000 nine-feature vectors in 0.351 s on the Windows CPU. This does not validate a Tg predictor. No external measurements, databases or checkpoints are distributed.

### Independent analytic checks

`uv run --locked python benchmarks/analytic.py` compares reciprocal-ratio cases against a Decimal calculation. On Windows all 1,218 supported drift points passed. Maximum relative errors were 1.87e-12 for remaining feed and instantaneous composition, 1.04e-14 for cumulative composition. The script reports unsupported cases separately, including exchange when the complementary feed rounds to one and a single trace feed that cannot identify both ratios. These are numerical checks only.

### Platform evidence

[Native run for efd5b2c](https://github.com/arionkrstic/PolymerMCP/actions/runs/52170174577) tested the installed distribution outside the repository, the offline demo and stdio. Windows ran 512 tests. macOS arm64 ran 504, skipping eight Windows-only cases. `uv run --locked python benchmarks/native.py` samples combined resident memory; short peaks may be missed and shared pages counted more than once. The macOS runner identified itself as Apple M1 (Virtual), 7,516,192,768 bytes RAM. The demo sampled 84,885,504 bytes peak in 0.879 s. This is **not** an M5 MacBook Air measurement. The local Windows machine reported 34,281,189,376 bytes RAM; one demo sampled 92,123,136 bytes peak in 7.157 s. Timings include environment-specific startup costs.

For a full offline upgrade trial, prepare a new wheel directory outside the checkout first:

```sh
uv run --locked python benchmarks/wheelhouse.py ../pm-wheels
uv run --locked python benchmarks/upgrade.py --wheels ../pm-wheels
```

On Windows x86-64, two local fixture builds went from 0.0.1 to 0.0.2 and back to 0.0.1 with the same launcher and three successful replays. These are different builds of the same source with a test transport and a stand-in verifier. They exercise installation, activation and rollback, not a scientific method change or publisher identity.

The installed-distribution check and offline fixture upgrades do not demonstrate GitHub attestations or a live two-release upgrade. See [release requirements](updater.md).
